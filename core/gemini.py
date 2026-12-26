"""Gemini 공통 호출 — 동시 요청 수 제한 · 재시도 · 모델 전환.

일반 함수에서는 generate(...)를, async 함수에서 정해진 형식(JSON)의 답을 받을 때는
`await generate_parsed(..., schema=모델)`을 부른다.
"""

import asyncio
import itertools
import logging
import os
import random
import threading
import time
from functools import lru_cache
from typing import TypeVar

import httpx
import httpx2
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from core.metrics import GEMINI_CALL_SECONDS, GEMINI_CALLS, GEMINI_GENERATE, GEMINI_IN_FLIGHT

load_dotenv()

logger = logging.getLogger(__name__)

Parsed = TypeVar("Parsed", bound=BaseModel)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = "gemini-3.5-flash,gemini-3.1-flash-lite"

# 잠시 뒤 다시 시도하면 해결될 수 있는 오류 (한도 초과, 서버 오류 · 혼잡 · 시간 초과)
RETRYABLE_CODES = {429, 500, 503, 504}
CONNECTION_ERRORS = (httpx.TransportError, httpx2.TransportError)

ATTEMPTS_PER_MODEL = 3
MAX_CONCURRENT_CALLS = 3  # 서버 전체에서 동시에 보내는 Gemini 요청 수 (많으면 한도 초과 429에 쉽게 걸린다)
TOTAL_TIMEOUT = 90  # 대기와 재시도를 합친 최대 시간(초). Spring의 응답 대기 120초보다 짧아야 한다.
MAX_RATE_LIMIT_WAIT = 20  # 한도 초과(429) 때 같은 모델을 기다려 주는 최대 시간(초). 넘으면 다음 모델로 간다.
CALL_TIMEOUT = 40  # 요청 한 번의 최대 시간(초)
MIN_CALL_TIMEOUT = 10  # Gemini가 허용하는 가장 짧은 제한 시간(초)

_slots = threading.BoundedSemaphore(MAX_CONCURRENT_CALLS)

# API 키 여러 개를 요청마다 번갈아 쓴다. 키마다 요청 한도(429)가 따로라서 한도에 덜 걸린다.
KEY_ENV_NAMES = ("GEMINI_API_KEY", "GEMINI_API_KEY_2")
_turns = itertools.count()
_turns_lock = threading.Lock()


class GeminiError(Exception):
    """재시도와 모델 전환을 모두 했지만 답을 받지 못한 경우."""


class GeminiBusy(GeminiError):
    """동시 요청이 많아 제한 시간 안에 차례가 오지 않은 경우."""


# .env의 GEMINI_API_KEY, GEMINI_API_KEY_2 중 값이 있는 키마다 클라이언트를 하나씩 만든다.
@lru_cache
def get_clients() -> tuple[genai.Client, ...]:
    keys = [os.getenv(name, "").strip() for name in KEY_ENV_NAMES]
    keys = list(dict.fromkeys(key for key in keys if key))
    if not keys:
        raise GeminiError("GEMINI_API_KEY가 비어 있어요. 프로젝트 루트의 .env를 확인해 주세요.")
    return tuple(genai.Client(api_key=key) for key in keys)


def get_client() -> genai.Client:
    return get_clients()[0]


# 요청마다 시작 키를 하나씩 돌려서 키들에 요청을 고르게 나눈다.
def _next_turn() -> int:
    with _turns_lock:
        return next(_turns)


# .env의 GEMINI_MODEL을 먼저 쓰고, 막히면 GEMINI_FALLBACK_MODELS(쉼표로 구분)를 차례로 쓴다.
def get_models() -> list[str]:
    fallback = os.getenv("GEMINI_FALLBACK_MODELS") or DEFAULT_FALLBACK_MODELS
    names = [os.getenv("GEMINI_MODEL") or DEFAULT_MODEL, *fallback.split(",")]
    return list(dict.fromkeys(name.strip() for name in names if name.strip()))


# 429 응답에 들어 있는 '몇 초 뒤 다시 시도' 값(retryDelay). 없으면 None.
def _retry_delay(error: errors.APIError) -> float | None:
    try:
        for detail in (error.details or {}).get("error", {}).get("details", []):
            if detail.get("@type", "").endswith("RetryInfo"):
                return float(str(detail.get("retryDelay", "")).rstrip("s"))
    except (AttributeError, TypeError, ValueError):
        pass
    return None


def generate(
    contents,
    config: types.GenerateContentConfig | None = None,
    *,
    models: list[str] | None = None,
    attempts: int = ATTEMPTS_PER_MODEL,
    timeout: float = TOTAL_TIMEOUT,
) -> types.GenerateContentResponse:
    """Gemini 답을 돌려준다. 일시 오류는 다시 시도하고, 계속 실패하면 다음 모델로 넘어간다.

    음성처럼 전용 모델이 필요하면 models에 쓸 순서대로 넣는다. 없으면 .env에 정한 모델을 쓴다.

    API 키가 여러 개면 요청마다 시작 키를 번갈아 고르고, 다시 시도할 때마다 다음 키를 쓴다.
    한도 초과(429)는 키마다 따로이므로 다른 키가 남아 있으면 기다리지 않고 바로 그 키로 보낸다.
    """
    try:
        response = _generate(contents, config, models=models or get_models(), attempts=attempts, timeout=timeout)
    except Exception:
        GEMINI_GENERATE.labels("failed").inc()
        raise
    GEMINI_GENERATE.labels("ok").inc()
    return response


def _generate(contents, config, *, models: list[str], attempts: int, timeout: float) -> types.GenerateContentResponse:
    clients = get_clients()
    turn = _next_turn()
    config = config or types.GenerateContentConfig()
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None

    for model in models:
        waited = 0.0
        for attempt in range(1, attempts + 1):
            key_index = (turn + attempt - 1) % len(clients)
            try:
                return _call(clients[key_index], model, contents, config, deadline)
            except errors.APIError as error:
                if error.code not in RETRYABLE_CODES:
                    raise GeminiError(f"Gemini 호출 실패 ({error.code}, {model})") from error
                last_error = error
                logger.warning(
                    "Gemini %s 일시 오류 %s (키 %d, %d/%d)", model, error.code, key_index + 1, attempt, attempts
                )
                if error.code == 429 and attempt % len(clients) != 0:
                    continue  # 아직 안 써 본 키가 있으면 기다리지 않고 바로 다음 키로
            except CONNECTION_ERRORS as error:
                # 응답이 없는 모델을 계속 기다리면 시간이 모자라므로 바로 다음 모델로 넘어간다.
                last_error = error
                logger.warning("Gemini %s 응답 없음 (%s)", model, type(error).__name__)
                break

            if attempt < attempts:
                # 동시에 실패한 요청이 한꺼번에 다시 몰리지 않게 대기 시간을 조금씩 다르게 한다.
                wait = 2**attempt + random.uniform(0, 1)
                # 한도 초과면 Gemini가 알려 준 시간만큼 기다렸다가 같은 모델로 다시 보낸다
                if isinstance(last_error, errors.APIError) and last_error.code == 429:
                    wait = max(wait, (_retry_delay(last_error) or 0) + random.uniform(0, 1))
                    if waited + wait > MAX_RATE_LIMIT_WAIT + 1:
                        break
                    waited += wait
                if time.monotonic() + wait + MIN_CALL_TIMEOUT > deadline:
                    break
                time.sleep(wait)

        logger.warning("Gemini %s 실패 → 다음 모델로 전환", model)
        if deadline - time.monotonic() < MIN_CALL_TIMEOUT:
            break

    raise GeminiError("Gemini가 응답하지 않아요. 잠시 뒤 다시 시도해 주세요.") from last_error


async def generate_parsed(
    contents,
    *,
    schema: type[Parsed],
    temperature: float = 0,
    system_instruction: str | None = None,
    attempts: int = ATTEMPTS_PER_MODEL,
    timeout: float = TOTAL_TIMEOUT,
) -> Parsed:
    """답을 schema 형식으로 돌려준다. 기다리는 동안 다른 요청을 막지 않게 별도 스레드에서 부른다."""
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        response_mime_type="application/json",
        response_schema=schema,
    )
    response = await asyncio.to_thread(generate, contents, config, attempts=attempts, timeout=timeout)

    if isinstance(response.parsed, schema):
        return response.parsed
    if not response.text:
        raise GeminiError("Gemini 응답이 비어 있어요. (안전 필터 차단 가능성)")
    try:
        return schema.model_validate_json(response.text)
    except ValueError as error:
        raise GeminiError("Gemini 응답 형식이 올바르지 않아요.") from error


# 요청을 보내는 동안만 자리를 차지한다. 재시도를 기다리는 동안에는 다른 요청이 쓸 수 있다.
def _call(client, model, contents, config, deadline) -> types.GenerateContentResponse:
    remaining = deadline - time.monotonic() - MIN_CALL_TIMEOUT
    if not _slots.acquire(timeout=max(remaining, 0)):
        GEMINI_CALLS.labels(model, "busy").inc()
        raise GeminiBusy("AI 요청이 많아요. 잠시 뒤 다시 시도해 주세요.")
    GEMINI_IN_FLIGHT.inc()
    start = time.perf_counter()
    result = "error"
    try:
        seconds = max(min(CALL_TIMEOUT, deadline - time.monotonic()), MIN_CALL_TIMEOUT)
        options = (config.http_options or types.HttpOptions()).model_copy(update={"timeout": int(seconds * 1000)})
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config.model_copy(update={"http_options": options}),
        )
        result = "ok"
        return response
    except errors.APIError as error:
        result = f"http_{error.code}"
        raise
    except CONNECTION_ERRORS:
        result = "no_response"
        raise
    finally:
        # 지표: 모델별 결과 · 걸린 시간 · 동시에 기다리는 수 (Grafana '서버 상태')
        GEMINI_CALLS.labels(model, result).inc()
        GEMINI_CALL_SECONDS.labels(model).observe(time.perf_counter() - start)
        GEMINI_IN_FLIGHT.dec()
        _slots.release()
