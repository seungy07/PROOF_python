"""챗봇 — PROOF 이용 안내 (개인·기업 회원).

guide.md 에서 '## 공통' + 회원 종류에 맞는 섹션만 골라 프롬프트에 넣고, Gemini 를 한 번 호출합니다.
DB 조회·도구 호출 없이 안내만 합니다.
"""

from __future__ import annotations

import asyncio
import logging
import re
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from google.genai import errors, types
from pydantic import BaseModel, Field

# Gemini 클라이언트·모델 목록·재시도 설정은 첨삭과 같은 것을 씁니다 (.env 공유)
from feedback.Service import (
    MAX_ATTEMPTS_PER_MODEL,
    RETRYABLE_CODES,
    FeedbackServiceError,
    get_client,
    get_model_candidates,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
GUIDE_PATH = BASE_DIR / "guide.md"
PROMPT_PATH = BASE_DIR / "prompts" / "system.txt"

MAX_HISTORY = 10  # 프론트가 더 보내도 최근 10개만 씀
MAX_SUGGESTIONS = 3
MAX_MENUS = 2


# ---------------------------------------------------------------------------
# 회원 종류 · 메뉴
# ---------------------------------------------------------------------------
class UserRole(str, Enum):
    """DB users.role 과 같은 값. 관리자(ADMIN)는 챗봇 대상이 아니에요."""

    PERSONAL = "PERSONAL"
    COMPANY = "COMPANY"


class Menu(str, Enum):
    """답변 아래 '바로가기' 버튼. 실제 경로는 프론트가 이 값으로 정해요."""

    RECOMMEND = "RECOMMEND"  # 공고 추천
    EXPERIENCE = "EXPERIENCE"  # 경험 공간
    COVER_LETTER = "COVER_LETTER"  # 자소서 첨삭
    MY_DOCUMENTS = "MY_DOCUMENTS"  # 내 자료
    APPLICATIONS = "APPLICATIONS"  # 지원 내역
    COMPANY_HOME = "COMPANY_HOME"  # 채용 홈
    POSTING_NEW = "POSTING_NEW"  # 공고 등록
    APPLICANTS = "APPLICANTS"  # 지원자


MENUS: dict[UserRole, dict[Menu, str]] = {
    UserRole.PERSONAL: {
        Menu.RECOMMEND: "공고 추천",
        Menu.EXPERIENCE: "경험 공간",
        Menu.COVER_LETTER: "자소서 첨삭",
        Menu.MY_DOCUMENTS: "내 자료",
        Menu.APPLICATIONS: "지원 내역",
    },
    UserRole.COMPANY: {
        Menu.COMPANY_HOME: "채용 홈",
        Menu.POSTING_NEW: "공고 등록",
        Menu.APPLICANTS: "지원자",
    },
}

ROLE_LABEL = {UserRole.PERSONAL: "개인 회원", UserRole.COMPANY: "기업 회원"}  # guide.md 의 '## ' 제목과 같아야 함
COMMON_SECTION = "공통"


# ---------------------------------------------------------------------------
# 요청 · 응답 스키마 (Spring -> AI 서버)
# ---------------------------------------------------------------------------
class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    role: UserRole = Field(description="로그인 정보로 Spring 이 넣는 값")
    message: str = Field(min_length=1, max_length=500)
    history: list[ChatTurn] = Field(default=[], description="이전 대화, 오래된 것부터. 최근 10개만 씀")
    page: str | None = Field(default=None, description="지금 보고 있는 화면 경로 (예: /cover-letters)")


class MenuLink(BaseModel):
    menu: Menu
    label: str


class ChatResponse(BaseModel):
    answer: str
    suggestions: list[str]
    menus: list[MenuLink]


class ChatServiceError(Exception):
    """Gemini 호출 실패 등 → Controller 에서 502."""


# Gemini 출력 형식 (메뉴는 문자열로 받고 아래에서 걸러요)
class _LLMChat(BaseModel):
    answer: str
    suggestions: list[str]
    menus: list[str]


# ---------------------------------------------------------------------------
# 프롬프트
# ---------------------------------------------------------------------------
@lru_cache
def load_guide_sections() -> dict[str, str]:
    """guide.md 를 '## 제목' 단위로 나눕니다. <!-- 주석 --> 은 버려요."""
    text = re.sub(r"<!--.*?-->", "", GUIDE_PATH.read_text(encoding="utf-8"), flags=re.S)
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


@lru_cache
def build_system_prompt(role: UserRole) -> str:
    sections = load_guide_sections()
    label = ROLE_LABEL[role]
    if COMMON_SECTION not in sections or label not in sections:
        raise ChatServiceError(f"guide.md 에 '## {COMMON_SECTION}' 또는 '## {label}' 섹션이 없습니다.")
    guide = f"## {COMMON_SECTION}\n{sections[COMMON_SECTION]}\n\n## {label}\n{sections[label]}"
    menu_list = "\n".join(f"  - {m.value}: {name}" for m, name in MENUS[role].items())
    template = PROMPT_PATH.read_text(encoding="utf-8")
    # format() 대신 replace: 안내 문서에 { } 가 있어도 깨지지 않게
    return template.replace("{role_label}", label).replace("{menu_list}", menu_list).replace("{guide}", guide)


def build_contents(req: ChatRequest) -> list[types.Content]:
    history = req.history[-MAX_HISTORY:]
    # Gemini 대화는 user 로 시작해야 해서, 앞쪽의 챗봇 인사말은 뺍니다
    while history and history[0].role == "assistant":
        history = history[1:]
    contents = [
        types.Content(role="user" if t.role == "user" else "model", parts=[types.Part(text=t.text)]) for t in history
    ]
    message = f"[지금 보는 화면: {req.page}]\n{req.message}" if req.page else req.message
    contents.append(types.Content(role="user", parts=[types.Part(text=message)]))
    return contents


# ---------------------------------------------------------------------------
# Gemini 호출 (재시도 + 모델 전환 — 첨삭과 같은 방식)
# ---------------------------------------------------------------------------
async def _call_gemini(system_prompt: str, contents: list[types.Content]) -> _LLMChat:
    try:
        client = get_client()
    except FeedbackServiceError as e:
        raise ChatServiceError(str(e)) from e
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=_LLMChat,
    )

    response = None
    last_error: errors.APIError | None = None
    for model in get_model_candidates():
        for attempt in range(1, MAX_ATTEMPTS_PER_MODEL + 1):
            try:
                response = await client.aio.models.generate_content(model=model, contents=contents, config=config)
                break
            except errors.APIError as e:
                last_error = e
                if e.code not in RETRYABLE_CODES:
                    raise ChatServiceError(f"Gemini API 호출 실패 ({e.code}, {model}): {e.message}") from e
                logger.warning("Gemini %s 일시 오류 %s (%d/%d)", model, e.code, attempt, MAX_ATTEMPTS_PER_MODEL)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    await asyncio.sleep(2**attempt)
        if response is not None:
            break
        logger.warning("Gemini %s 계속 실패 → 다음 모델로 전환", model)

    if response is None:
        code = last_error.code if last_error else "?"
        raise ChatServiceError(f"모든 Gemini 모델이 응답하지 않습니다 ({code}).") from last_error
    if isinstance(response.parsed, _LLMChat):
        return response.parsed
    if not response.text:
        raise ChatServiceError("Gemini 응답이 비어 있습니다. (안전 필터 차단 가능성)")
    try:
        return _LLMChat.model_validate_json(response.text)
    except ValueError as e:
        raise ChatServiceError("Gemini 응답 형식이 올바르지 않습니다.") from e


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------
def to_response(role: UserRole, result: _LLMChat) -> ChatResponse:
    answer = result.answer.strip()
    if not answer:
        raise ChatServiceError("Gemini 가 빈 답변을 보냈습니다.")

    suggestions: list[str] = []
    for s in result.suggestions:
        s = s.strip()
        if s and s not in suggestions:
            suggestions.append(s[:40])

    allowed = MENUS[role]  # 다른 회원 종류의 메뉴는 버려요
    menus: list[MenuLink] = []
    for value in result.menus:
        try:
            menu = Menu(value.strip().upper())
        except ValueError:
            continue
        if menu in allowed and all(m.menu != menu for m in menus):
            menus.append(MenuLink(menu=menu, label=allowed[menu]))

    return ChatResponse(answer=answer, suggestions=suggestions[:MAX_SUGGESTIONS], menus=menus[:MAX_MENUS])


async def answer_chat(req: ChatRequest) -> ChatResponse:
    result = await _call_gemini(build_system_prompt(req.role), build_contents(req))
    return to_response(req.role, result)