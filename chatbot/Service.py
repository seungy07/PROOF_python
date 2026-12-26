"""챗봇 — PROOF 이용 안내 (개인·기업 회원) + 할 작업 고르기.

guide.md 에서 '## 공통' + 회원 종류에 맞는 섹션만 골라 프롬프트에 넣고, Gemini 를 한 번 호출합니다.
공고 검색처럼 실행이 필요한 말이면 Gemini 는 '할 작업(action)'만 고르고, 실행은 Spring 이 합니다.
여기서는 DB 나 Spring API 를 부르지 않습니다.
"""

from __future__ import annotations

import re
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from google.genai import types
from pydantic import BaseModel, Field

from core import gemini

BASE_DIR = Path(__file__).resolve().parent
GUIDE_PATH = BASE_DIR / "guide.md"
PROMPT_PATH = BASE_DIR / "prompts" / "system.txt"

CHAT_TIMEOUT = 50  # 전체 제한 시간(초). Spring 의 챗봇 응답 대기 60초보다 짧아야 함
MAX_HISTORY = 10  # 프론트가 더 보내도 최근 10개만 씀
MAX_SUGGESTIONS = 3
MAX_MENUS = 2
MAX_KEYWORD = 50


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

class Action(str, Enum):
    """Spring 이 대신 실행할 작업. 실제 실행은 Spring ChatActionService 가 해요."""

    SEARCH_POSTINGS = "SEARCH_POSTINGS"  # 공고 검색
    MY_APPLICATIONS = "MY_APPLICATIONS"  # 내 지원 내역
    MY_BOOKMARKS = "MY_BOOKMARKS"  # 관심 공고 목록
    BOOKMARK_ADD = "BOOKMARK_ADD"  # 관심 공고 저장 (Spring 이 확인 버튼을 먼저 띄움)
    BOOKMARK_DELETE = "BOOKMARK_DELETE"  # 관심 공고에서 빼기 (위와 같음)
    CLOSING_POSTINGS = "CLOSING_POSTINGS"  # 마감이 가까운 공고
    CLOSING_BOOKMARKS = "CLOSING_BOOKMARKS"  # 관심 공고 중 마감이 가까운 공고
    MY_POSTINGS = "MY_POSTINGS"  # (기업) 우리 회사 공고 목록
    POSTING_APPLICANTS = "POSTING_APPLICANTS"  # (기업) 우리 회사 공고의 지원자 목록
    NEW_APPLICANTS = "NEW_APPLICANTS"  # (기업) 새 지원자가 있는 공고


# 회원 종류별로 고를 수 있는 작업 (값은 프롬프트에 넣는 설명)
ACTIONS: dict[UserRole, dict[Action, str]] = {
    UserRole.PERSONAL: {
        Action.SEARCH_POSTINGS: "게시 중인 공고 찾기. 예: \"백엔드 신입 공고 찾아 줘\", \"넥스트소프트 공고 있어?\"",
        Action.MY_APPLICATIONS: "내가 지원한 공고와 상태 보기. 예: \"내가 지원한 공고 상태 알려 줘\"",
        Action.MY_BOOKMARKS: "내가 저장한 관심 공고 보기. 예: \"관심 공고 보여 줘\"",
        Action.BOOKMARK_ADD: "공고를 관심 공고로 저장하기. 예: \"넥스트소프트 결제 서버 공고 관심 등록해 줘\", \"이 공고 저장해 줘\"",
        Action.BOOKMARK_DELETE: "관심 공고에서 빼기. 예: \"지오매틱스 공고 관심에서 빼 줘\", \"관심 해제해 줘\"",
        Action.CLOSING_POSTINGS: "게시 중인 공고를 마감이 가까운 순으로 보기. 예: \"마감 임박 공고 알려 줘\", \"곧 마감되는 백엔드 공고 있어?\"",
        Action.CLOSING_BOOKMARKS: "내 관심 공고를 마감이 가까운 순으로 보기. 예: \"관심 공고 중에 곧 마감되는 거 있어?\"",
    },
    UserRole.COMPANY: {
        Action.MY_POSTINGS: "우리 회사가 올린 공고 보기. 예: \"우리 회사 공고 보여 줘\", \"마감된 공고 보여 줘\"",
        Action.POSTING_APPLICANTS: "우리 회사 공고의 지원자 보기. 예: \"백엔드 공고 지원자 보여 줘\", \"이 공고 지원자 몇 명이야?\"",
        Action.NEW_APPLICANTS: "아직 검토하지 않은 새 지원자가 있는 공고 보기. 예: \"새 지원자 있어?\", \"새로 지원한 사람 보여 줘\"",
    },
}

# 공고를 찾는 조건(keyword 등)을 쓰는 작업
POSTING_ACTIONS = {
    Action.SEARCH_POSTINGS,
    Action.BOOKMARK_ADD,
    Action.BOOKMARK_DELETE,
    Action.CLOSING_POSTINGS,
    Action.CLOSING_BOOKMARKS,
    Action.MY_POSTINGS,
    Action.POSTING_APPLICANTS,
    Action.NEW_APPLICANTS,
}
# 검색어에 섞이면 공고를 못 찾게 하는 말
KEYWORD_FILLERS = {"공고", "채용", "채용공고"}
# 작업 이름과 같은 말이라 그 작업에서만 빼는 말 (기업은 "마감"으로 공고를 찾으므로 공통으로 빼지 않음)
ACTION_FILLERS = {
    Action.CLOSING_POSTINGS: {"마감", "임박"},
    Action.CLOSING_BOOKMARKS: {"마감", "임박", "관심"},
    Action.NEW_APPLICANTS: {"새", "신규", "지원자"},
}

# DB postings.job_category 값과 같아야 함
JOB_CATEGORIES = ("백엔드", "프론트엔드", "데이터", "AI")
CAREER_LEVELS = ("신입", "경력")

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


class ActionArgs(BaseModel):
    """공고를 찾는 조건. 공고 번호(id)는 받지 않아요 (지어낼 수 있어서)."""

    keyword: str = ""
    job_category: str = ""
    career_level: str = ""


class ChatAction(BaseModel):
    name: Action
    args: ActionArgs


class ChatResponse(BaseModel):
    answer: str
    suggestions: list[str]
    menus: list[MenuLink]
    action: ChatAction | None = Field(default=None, description="Spring 이 실행할 작업. 이용 안내면 null")


class ChatServiceError(Exception):
    """Gemini 호출 실패 등 → Controller 에서 502."""


# Gemini 출력 형식 (메뉴·작업은 문자열로 받고 아래에서 걸러요)
class _LLMChat(BaseModel):
    answer: str
    suggestions: list[str]
    menus: list[str]
    action: str  # 할 작업이 없으면 빈 문자열
    keyword: str
    job_category: str
    career_level: str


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
    action_list = "\n".join(f"  - {a.value}: {desc}" for a, desc in ACTIONS[role].items())
    action_list = action_list or "  - (이 회원이 쓸 수 있는 작업은 없어. 항상 빈 문자열로 둬.)"
    template = PROMPT_PATH.read_text(encoding="utf-8")
    # format() 대신 replace: 안내 문서에 { } 가 있어도 깨지지 않게
    return (
        template.replace("{role_label}", label)
        .replace("{menu_list}", menu_list)
        .replace("{action_list}", action_list)
        .replace("{job_categories}", ", ".join(JOB_CATEGORIES))
        .replace("{guide}", guide)
    )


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
# Gemini 호출 (재시도 · 모델 전환 · 동시 요청 제한은 core/gemini.py)
# ---------------------------------------------------------------------------
async def _call_gemini(system_prompt: str, contents: list[types.Content]) -> _LLMChat:
    try:
        return await gemini.generate_parsed(
            contents,
            schema=_LLMChat,
            temperature=0.3,
            system_instruction=system_prompt,
            timeout=CHAT_TIMEOUT,
        )
    except gemini.GeminiError as e:
        raise ChatServiceError(str(e)) from e


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------
def pick_action(role: UserRole, result: _LLMChat) -> ChatAction | None:
    """회원 종류에 허용된 작업만 남깁니다. 모르는 값이나 다른 회원의 작업은 버려요."""
    try:
        action = Action(result.action.strip().upper())
    except ValueError:
        return None
    if action not in ACTIONS[role]:
        return None
    if action not in POSTING_ACTIONS:
        return ChatAction(name=action, args=ActionArgs())  # 공고를 찾지 않는 작업은 조건을 쓰지 않음

    fillers = KEYWORD_FILLERS | ACTION_FILLERS.get(action, set())
    keyword = " ".join(w for w in result.keyword.split() if w not in fillers)[:MAX_KEYWORD]
    job_category = result.job_category.strip()
    career_level = result.career_level.strip()
    if job_category not in JOB_CATEGORIES:
        # 분류에 없는 직무(예: 안드로이드)는 검색어로 찾아요
        keyword = keyword or job_category[:MAX_KEYWORD]
        job_category = ""
    if career_level not in CAREER_LEVELS:
        career_level = ""
    return ChatAction(
        name=action,
        args=ActionArgs(keyword=keyword, job_category=job_category, career_level=career_level),
    )


def to_response(role: UserRole, result: _LLMChat) -> ChatResponse:
    answer = result.answer.strip()
    if not answer:
        raise ChatServiceError("Gemini 가 빈 답변을 보냈습니다.")

    suggestions: list[str] = []
    for s in result.suggestions:
        s = s.strip()
        if s.endswith("줘?"):  # 부탁하는 말에 물음표가 붙어 오는 경우
            s = s[:-1]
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

    return ChatResponse(
        answer=answer,
        suggestions=suggestions[:MAX_SUGGESTIONS],
        menus=menus[:MAX_MENUS],
        action=pick_action(role, result),
    )


async def answer_chat(req: ChatRequest) -> ChatResponse:
    result = await _call_gemini(build_system_prompt(req.role), build_contents(req))
    return to_response(req.role, result)