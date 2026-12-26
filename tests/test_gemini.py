"""Gemini 공통 호출 — 가짜 응답으로 재시도 · 모델 전환 · 동시 요청 수 제한을 확인한다."""

import asyncio
import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors
from pydantic import BaseModel

from core import gemini

MODELS = ["first", "second"]


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "test", "status": "TEST"}})


@pytest.fixture
def fake(monkeypatch):
    """answer(model, 호출 순번)이 돌려주거나 던지는 값으로 답한다. 부른 모델은 calls에 쌓인다."""
    state = SimpleNamespace(calls=[], configs=[], answer=lambda model, number: "ok")

    def generate_content(model, contents, config):
        state.calls.append(model)
        state.configs.append(config)
        result = state.answer(model, len(state.calls))
        if isinstance(result, Exception):
            raise result
        return result

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    monkeypatch.setattr(gemini, "get_clients", lambda: (client,))
    monkeypatch.setattr(gemini, "get_models", lambda: MODELS)
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    return state


def test_retries_after_503(fake):
    fake.answer = lambda model, number: api_error(503) if number < 3 else "ok"
    assert gemini.generate("질문") == "ok"
    assert fake.calls == ["first"] * 3


def test_switches_model_after_repeated_failures(fake):
    fake.answer = lambda model, number: api_error(503) if model == "first" else "ok"
    assert gemini.generate("질문") == "ok"
    assert fake.calls == ["first"] * 3 + ["second"]


def test_switches_model_immediately_when_no_response(fake):
    fake.answer = lambda model, number: httpx.ReadTimeout("test") if model == "first" else "ok"
    assert gemini.generate("질문") == "ok"
    assert fake.calls == ["first", "second"]


def test_fails_when_every_model_fails(fake):
    fake.answer = lambda model, number: api_error(429)
    with pytest.raises(gemini.GeminiError):
        gemini.generate("질문")
    assert fake.calls == ["first"] * 3 + ["second"] * 3


def test_does_not_retry_bad_request(fake):
    fake.answer = lambda model, number: api_error(400)
    with pytest.raises(gemini.GeminiError):
        gemini.generate("질문")
    assert fake.calls == ["first"]


def test_stops_when_time_runs_out(fake):
    fake.answer = lambda model, number: api_error(503)
    with pytest.raises(gemini.GeminiError):
        gemini.generate("질문", timeout=5)
    assert fake.calls == ["first"]


def test_limits_each_call_time_and_keeps_config(fake):
    config = gemini.types.GenerateContentConfig(temperature=0)
    gemini.generate("질문", config)
    assert fake.configs[0].temperature == 0
    assert fake.configs[0].http_options.timeout == gemini.CALL_TIMEOUT * 1000
    assert config.http_options is None


def test_uses_given_models_and_keeps_api_version(fake):
    fake.answer = lambda model, number: api_error(503) if model == "voice" else "ok"
    options = gemini.types.HttpOptions(api_version="v1beta")
    config = gemini.types.GenerateContentConfig(http_options=options)
    assert gemini.generate("질문", config, models=["voice", "backup"]) == "ok"
    assert fake.calls == ["voice"] * 3 + ["backup"]
    assert fake.configs[0].http_options.api_version == "v1beta"
    assert fake.configs[0].http_options.timeout == gemini.CALL_TIMEOUT * 1000


def test_limits_concurrent_calls(fake):
    lock = threading.Lock()
    running = peak = 0

    def answer(model, number):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        threading.Event().wait(0.05)
        with lock:
            running -= 1
        return "ok"

    fake.answer = answer
    with ThreadPoolExecutor(max_workers=20) as pool:
        assert list(pool.map(gemini.generate, range(20))) == ["ok"] * 20
    assert peak == gemini.MAX_CONCURRENT_CALLS


def test_busy_when_no_slot_and_slots_are_returned(fake, monkeypatch):
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(gemini, "_slots", slots)

    slots.acquire()
    started = time.monotonic()
    with pytest.raises(gemini.GeminiBusy):
        gemini.generate("질문", timeout=gemini.MIN_CALL_TIMEOUT + 0.1)
    assert time.monotonic() - started < 2
    slots.release()

    fake.answer = lambda model, number: api_error(400)
    with pytest.raises(gemini.GeminiError):
        gemini.generate("질문")
    assert slots.acquire(blocking=False)  # 실패해도 자리를 돌려준다


def test_models_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "a")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "b, a ,c,")
    assert gemini.get_models() == ["a", "b", "c"]
    monkeypatch.setenv("GEMINI_MODEL", "")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "")
    assert gemini.get_models()[0] == gemini.DEFAULT_MODEL


class Answer(BaseModel):
    value: int


def parse(fake, text, parsed=None, **options):
    fake.answer = lambda model, number: SimpleNamespace(text=text, parsed=parsed)
    return asyncio.run(gemini.generate_parsed("질문", schema=Answer, **options))


def test_generate_parsed_returns_schema(fake):
    assert parse(fake, "", Answer(value=1)).value == 1
    assert parse(fake, '{"value": 2}', temperature=0.2, system_instruction="지시").value == 2
    assert (fake.configs[-1].temperature, fake.configs[-1].system_instruction) == (0.2, "지시")


@pytest.mark.parametrize("text", ["", "형식이 다른 답"])
def test_generate_parsed_rejects_empty_or_wrong_format(fake, text):
    with pytest.raises(gemini.GeminiError):
        parse(fake, text)


def test_generate_parsed_does_not_block_other_requests(fake):
    def answer(model, number):
        threading.Event().wait(0.3)
        return SimpleNamespace(text="", parsed=Answer(value=1))

    async def run():
        call = asyncio.create_task(gemini.generate_parsed("질문", schema=Answer))
        await asyncio.sleep(0.05)
        waiting = not call.done()  # 답을 기다리는 동안에도 다른 작업이 실행된다
        await call
        return waiting

    fake.answer = answer
    assert asyncio.run(run())


# ---- API 키 두 개 ----

@pytest.fixture
def two_keys(monkeypatch):
    """키 두 개짜리 가짜 클라이언트. 부른 키 이름은 keys에 쌓인다."""
    state = SimpleNamespace(keys=[], answer=lambda key, number: "ok")

    def client(name):
        def generate_content(model, contents, config):
            state.keys.append(name)
            result = state.answer(name, len(state.keys))
            if isinstance(result, Exception):
                raise result
            return result

        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    monkeypatch.setattr(gemini, "get_clients", lambda: (client("A"), client("B")))
    monkeypatch.setattr(gemini, "get_models", lambda: MODELS)
    monkeypatch.setattr(gemini, "_turns", itertools.count())
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: pytest.fail("키가 남아 있으면 기다리지 않아야 함"))
    return state


def test_requests_alternate_between_keys(two_keys):
    for _ in range(4):
        gemini.generate("질문")
    assert two_keys.keys == ["A", "B", "A", "B"]


def test_rate_limited_key_switches_to_other_key_without_waiting(two_keys):
    two_keys.answer = lambda key, number: api_error(429) if key == "A" else "ok"
    assert gemini.generate("질문") == "ok"
    assert two_keys.keys == ["A", "B"]


def test_keys_from_env(monkeypatch):
    gemini.get_clients.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY", "first")
    monkeypatch.setenv("GEMINI_API_KEY_2", " first ")
    assert len(gemini.get_clients()) == 1  # 같은 키는 한 번만

    gemini.get_clients.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY_2", "second")
    assert len(gemini.get_clients()) == 2

    gemini.get_clients.cache_clear()
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY_2", "")
    with pytest.raises(gemini.GeminiError):
        gemini.get_clients()
    gemini.get_clients.cache_clear()
