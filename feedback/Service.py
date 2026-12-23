"""자기소개서 첨삭 서비스 — 요건 판정 + 문장 단위 짧은 첨삭 + 자소서 전체 종합.

화면: 문항 탭 / 첨삭 보기(빨간 삭제·초록 추가) / 왜 이렇게 고쳤나요(짧은 카드) / 이 문항의 요건 반영
DB  : analyses / requirement_results(verdict·feedback) / evidences(quote) / revision_suggestions

설계 원칙
- Gemini 는 답변 전체를 다시 쓰지 않고, '바꿀 문장'만 최대 MAX_EDITS 개 고릅니다. (짧은 결과)
- Gemini 가 인용한 문장(quote, before, insert_after)은 서버가 원문에 실제로 있는지 검증합니다.
- 키워드 확인은 두 가지 기준을 씁니다.
  · 기술 스택(Python, Docker, Git …): 단어(동의어 포함)만 있어도 언급으로 인정
  · 역량·업무(리눅스 서버 운영, 성능 개선 …): 같은 문장에 '대상 + 행동'이 함께 있어야 인정
    예) "리눅스 보드 제어" 는 대상(서버)·행동(운영)이 없어 '리눅스 서버 운영' 으로 보지 않음
- 원문·경험 공간에 없는 사실은 쓰지 않고, 다듬을 때도 기술명·수치는 지우지 않습니다.
실행은 프로젝트 루트의 AppStart.py 에서 합니다. (POST /feedback)
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
import time
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

from core import gemini
from core.metrics import FEEDBACK_DROPPED, FEEDBACK_EDITS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "feedback.txt"

MAX_CONCURRENT_QUESTIONS = 3

MAX_EXPRESSION_EDITS = 1  # 말만 다듬는 첨삭(EXPRESSION)은 이 개수까지만
MAX_EDITS = 6  # 문항당 첨삭 문장 수 (자기소개 전체를 한 문항으로 받을 때도 문항마다 고르게 나오도록 여유 있게)
MAX_MISSING_CARDS_PER_QUESTION = 1  # 문항당 누락 카드 수 (같은 요건을 여러 문항에 반복하지 않음)
TITLE_MAX = 40  # 카드 제목 최대 글자
FEEDBACK_MAX = 60  # 요건별 수정 방향 최대 글자
CARD_KEYWORD_MAX = 15  # 누락 카드 제목에 넣을 키워드 최대 글자
MIN_WRAP_WIDTH = 40  # 가장 긴 줄이 이보다 짧으면 PDF 줄바꿈으로 보지 않음
WRAPPED_LINE_RATIO = 0.8  # 가장 긴 줄의 이 비율 이상 찬 줄은 문장이 이어지는 줄로 봄
SENTENCE_MATCH_RATIO = 0.85  # 인용 문장이 원문 문장과 이 이상 비슷해야 인정
RETRY_EDITS_REQUEST = (
    "[이번 요청] checks 는 빈 배열로 두고 edits 만 만드세요. "
    "고르는 순서 ②~④ 에 해당하는 문장을 1~3개 찾아, 원문에 있는 사실만으로 고치세요."
)
RETRY_MIN_EDITS = 2  # 검증을 통과한 첨삭이 이보다 적고 버린 첨삭이 있으면, 버린 이유를 알려 주고 한 번 더 요청
REJECT_REASONS = {  # 다시 요청할 때 Gemini 에게 알려 주는 버린 이유
    "invented_fact": "원문·기록에 없는 기술명이나 수치를 넣음",
    "sentence_not_found": "before 가 원문 문장과 달라 찾을 수 없음 (원문 문장 전체를 그대로 복사해야 함)",
    "no_change": "띄어쓰기만 바꿈",
    "lost_fact": "원문의 기술명이나 숫자를 지움",
    "unnamed_project": "'처음·초기·첫' 경험에 프로젝트명을 붙임",
    "lost_meaning": "원문 내용(정도 표현·배운 점·핵심 단어)을 빠뜨리거나, 원문에 없는 배운 점을 지어냄",
    "wrong_project": "그 프로젝트 기록에 없는 기술을 그 프로젝트에 붙임",
    "repeats_neighbor": "바로 앞뒤 문장에 있는 내용을 되풀이함",
}
ANSWER_EVIDENCE_ID = "answer"
MISSING_CARD_NOTE = "없는 경험은 쓰지 않아요. 관련 자료가 있으면 경험 공간에 추가해 주세요."
MISSING_FEEDBACK = "관련 경험이 있다면 경험 공간에 추가하세요"
DEFAULT_NEEDS_FEEDBACK = "관련 경험의 상황·행동·결과를 구체적으로 쓰세요"

# ---------------------------------------------------------------------------
# 키워드 사전
# ---------------------------------------------------------------------------
# ① 기술 스택: 이 중 하나라도 원문에 있으면 '언급' (단어 기준)
TECH_SYNONYMS: dict[str, list[str]] = {
    "SQL": ["SQL", "MySQL", "MS-SQL", "MSSQL", "Oracle", "PostgreSQL", "쿼리"],
    "PostgreSQL": ["PostgreSQL", "Postgres", "포스트그레"],
    "DB": ["DB", "데이터베이스", "MySQL", "Oracle", "PostgreSQL", "MS-SQL"],
    "Git": ["Git", "GitHub", "GitLab", "깃허브", "깃랩"],
    "Python": ["Python", "파이썬"],
    "Django": ["Django", "장고", "DRF"],
    "Docker": ["Docker", "도커"],
    "Linux": ["Linux", "리눅스", "Ubuntu", "우분투"],
    "Redis": ["Redis", "레디스"],
    "Celery": ["Celery"],
    "API": ["API", "REST", "ajax"],
    "AWS": ["AWS", "EC2", "S3", "RDS"],
    "AI 코딩 도구": ["Claude", "Cursor", "Copilot", "ChatGPT", "AI 도구", "AI 코딩"],
    "테스트 코드": ["테스트 코드", "JUnit", "pytest", "단위 테스트"],
}

# ② 역량·업무 키워드를 이루는 낱말: 대상(무엇을)과 행동(어떻게 했다)
TARGET_SYNONYMS: dict[str, list[str]] = {
    "서버": ["서버", "EC2", "인스턴스", "컨테이너", "Docker", "도커"],
    "데이터": ["데이터"],
    "정합성": ["정합성", "중복", "누락", "불일치", "무결성"],
    "이슈": ["이슈", "장애", "오류", "에러", "버그", "문제"],
    "운영": ["운영", "서비스"],
    "성능": ["성능", "속도", "응답 시간", "지연"],
    "조회": ["조회", "검색", "쿼리"],
    "마케팅": ["마케팅", "광고", "캠페인"],
    "광고": ["광고", "마케팅", "캠페인"],
}
ACTION_SYNONYMS: dict[str, list[str]] = {
    "운영": ["운영", "배포", "관리", "모니터링", "구축", "올려", "띄워"],
    "배포": ["배포", "EC2", "서버에 올", "deploy", "CI/CD"],
    "대응": ["대응", "해결", "처리", "복구", "조치"],
    "개선": ["개선", "단축", "줄였", "줄이", "향상", "최적화", "빨라"],
    "연동": ["연동", "연결", "호출", "통신", "붙였"],
    "검증": ["검증", "확인", "테스트", "체크"],
    "협업": ["협업", "팀원", "함께", "리뷰", "PR", "브랜치", "공동"],
    "설계": ["설계", "모델링", "ERD", "테이블", "스키마"],
    "튜닝": ["튜닝", "인덱스", "최적화", "개선"],
}
# 키워드에 붙어도 의미가 없는 낱말 (예: 'AI 코딩 도구 활용', '외부 API 연동', '광고·마케팅 도메인')
FILLER_WORDS = {"활용", "사용", "경험", "능력", "역량", "외부", "관련", "도메인", "실무", "기반", "및"}

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 설정 (.env) — 추후 core/config.py 로 옮길 예정
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    internal_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()


# ---------------------------------------------------------------------------
# 요청 스키마 (Spring -> AI 서버)
# ---------------------------------------------------------------------------
class RequirementKind(str, Enum):
    """DB requirements.kind 와 같은 값."""

    REQUIRED = "REQUIRED"  # 필수
    PREFERRED = "PREFERRED"  # 우대
    DUTY = "DUTY"  # 담당 업무
    TALENT = "TALENT"  # 인재상


KIND_LABEL = {
    RequirementKind.REQUIRED: "필수 요건",
    RequirementKind.PREFERRED: "우대 사항",
    RequirementKind.DUTY: "담당 업무",
    RequirementKind.TALENT: "인재상",
}


class JobPosting(BaseModel):
    company: str | None = Field(default=None, description="지원 회사명")
    job_title: str | None = Field(default=None, description="지원 직무")
    required: list[str] = Field(default_factory=list, description="필수 요건 키워드 (REQUIRED)")
    preferred: list[str] = Field(default_factory=list, description="우대사항 키워드 (PREFERRED)")
    duties: list[str] = Field(default_factory=list, description="담당 업무 키워드 (DUTY)")
    talent_keywords: list[str] = Field(default_factory=list, description="인재상 키워드 (TALENT)")

    def requirements(self) -> list[tuple[RequirementKind, str]]:
        groups = [
            (RequirementKind.REQUIRED, self.required),
            (RequirementKind.PREFERRED, self.preferred),
            (RequirementKind.DUTY, self.duties),
            (RequirementKind.TALENT, self.talent_keywords),
        ]
        return [(kind, k.strip()) for kind, items in groups for k in items if k.strip()]


class Experience(BaseModel):
    """경험 공간 기록 1건. 첨삭은 여기와 원문에 있는 사실만 근거로 씁니다."""

    id: str = Field(..., description="기록 id (예: exp-12)")
    source: str = Field(..., description="화면 출처 (예: GitHub › q-flow › 문제 해결 · PR #41)")
    content: str = Field(..., description="기록 내용")


class QuestionInput(BaseModel):
    id: str = Field(..., description="문항 id (예: q1)")
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1, max_length=5000)
    char_limit: int | None = Field(default=None, gt=0, description="글자 수 제한 (공백 포함)")


class FeedbackRequest(BaseModel):
    posting: JobPosting
    questions: list[QuestionInput] = Field(..., min_length=1, max_length=10)
    experiences: list[Experience] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 응답 스키마 (AI 서버 -> Spring -> 화면)
# ---------------------------------------------------------------------------
class Verdict(str, Enum):
    """DB requirement_results.verdict 와 같은 값."""

    MET = "MET"  # 충족
    NEEDS_WORK = "NEEDS_WORK"  # 보완 필요 (언급은 있으나 어디서·어떻게·결과 중 빠짐)
    MISSING = "MISSING"  # 누락


class ReasonType(str, Enum):
    """DB revision_suggestions.reason_type 과 같은 값."""

    SUPPLEMENT = "SUPPLEMENT"  # 보완
    TALENT = "TALENT"  # 인재상
    MISSING = "MISSING"  # 누락
    EXPRESSION = "EXPRESSION"  # 표현 다듬기


class MissingPart(str, Enum):
    WHERE = "WHERE"  # 어디서 (상황·프로젝트)
    HOW = "HOW"  # 어떻게 (본인 행동)
    RESULT = "RESULT"  # 결과 (수치·변화)


class RequirementResult(BaseModel):
    """문항 1개 기준 요건 판정."""

    kind: RequirementKind
    keyword: str
    verdict: Verdict
    quote: str | None = None  # 원문에서 검증된 관련 문장
    missing_parts: list[MissingPart] = []
    feedback: str = ""  # 짧은 수정 방향


class Segment(BaseModel):
    type: Literal["keep", "delete", "add"]
    text: str  # keep 은 원문 줄바꿈을 그대로 포함


class Suggestion(BaseModel):
    """문장 단위 첨삭 1건 → revision_suggestions."""

    change_type: Literal["REPLACE", "DELETE", "ADD"]
    before_text: str | None
    after_text: str | None
    reason_type: ReasonType
    title: str
    keyword: str | None = None
    evidence_id: str | None = None
    evidence_source: str | None = None


class ReasonCard(BaseModel):
    type: ReasonType
    title: str
    note: str  # 카드 둘째 줄: '근거: …' 또는 누락 안내


# Spring 은 reasons[{type: 소문자, title, description}] 를 읽어요. EXPRESSION 은 Spring 에 없는 값이라 supplement 로 보냅니다.
LEGACY_TYPE = {
    ReasonType.MISSING: "missing",
    ReasonType.SUPPLEMENT: "supplement",
    ReasonType.TALENT: "talent",
    ReasonType.EXPRESSION: "supplement",
}


class LegacyReason(BaseModel):
    type: str
    title: str
    description: str


class Coverage(BaseModel):
    total: int
    mentioned: int  # 충족 + 보완 필요


class QuestionFeedback(BaseModel):
    id: str
    question: str
    original_answer: str
    revised_answer: str
    segments: list[Segment]
    suggestions: list[Suggestion]
    cards: list[ReasonCard]
    requirements: list[RequirementResult]  # 정렬: 필수 누락 → 필수 보완 → 담당 업무 → 우대 → 인재상 → 충족
    coverage: dict[str, Coverage]
    original_char_count: int
    char_count: int
    char_limit: int | None
    over_limit: bool

    @computed_field  # Spring(CoverLetterFeedbackService.PythonResult) 호환용 — cards 를 그대로 옮긴 값
    @property
    def reasons(self) -> list[LegacyReason]:
        return [LegacyReason(type=LEGACY_TYPE[c.type], title=c.title, description=c.note) for c in self.cards]


class OverallRequirement(BaseModel):
    """요건 1개의 자소서 전체 판정 → DB requirement_results (분석 1건 × 요건 1개)."""

    kind: RequirementKind
    keyword: str
    verdict: Verdict  # 모든 문항 중 가장 좋은 판정
    question_id: str | None = None  # 그 판정이 나온 문항
    quote: str | None = None  # → evidences.quote
    missing_parts: list[MissingPart] = []
    feedback: str = ""  # → requirement_results.feedback
    mentioned_in: list[str] = []  # 언급된(충족·보완) 문항 id 전부


class OverallResult(BaseModel):
    """자소서 전체 종합 → DB analyses(matched_count·evaluated_count·match_rate) + requirement_results."""

    requirements: list[OverallRequirement]
    coverage: dict[str, Coverage]
    matched_count: int  # 충족 요건 수
    mentioned_count: int  # 충족 + 보완 필요
    evaluated_count: int  # 평가한 요건 수
    match_rate: float  # 충족률 % (matched / evaluated)


class FeedbackResponse(BaseModel):
    results: list[QuestionFeedback]  # 문항별 (첨삭 화면)
    overall: OverallResult  # 자소서 전체 (요건 분석 화면·DB 저장)


class FeedbackServiceError(Exception):
    """LLM 호출 또는 응답 처리 실패."""


# ---------------------------------------------------------------------------
# LLM 출력 스키마 (Gemini response_schema 용 — 내부 전용)
# ---------------------------------------------------------------------------
class _LLMCheck(BaseModel):
    keyword: str = Field(description="주어진 요건 키워드를 그대로 복사")
    verdict: Verdict
    quote: str = Field(description="판단 근거가 된 원문 문장을 한 글자도 바꾸지 말고 복사. 없으면 빈 문자열")
    missing_parts: list[MissingPart]
    feedback: str = Field(description="수정 방향 한 문장, 40자 이내. 충족·누락이면 빈 문자열")


class _LLMEdit(BaseModel):
    before: str = Field(description="바꾸거나 지울 원문 문장 전체를 그대로 복사. 추가(ADD)면 빈 문자열")
    after: str = Field(description="새 문장 한 개, 120자 이내. 삭제면 빈 문자열")
    insert_after: str = Field(description="추가(ADD)일 때 이 원문 문장 뒤에 넣음. 그 외에는 빈 문자열")
    reason_type: ReasonType
    keyword: str = Field(description="관련 요건 키워드. 없으면 빈 문자열")
    title: str = Field(description="카드 제목 한 줄, 30자 이내")
    evidence_id: str = Field(description="근거 기록 id. 원문이면 'answer', 없으면 빈 문자열")


class _LLMResult(BaseModel):
    checks: list[_LLMCheck]
    edits: list[_LLMEdit]


# ---------------------------------------------------------------------------
# Gemini 호출 (재시도 · 모델 전환 · 동시 요청 제한은 core/gemini.py)
# ---------------------------------------------------------------------------
@lru_cache
def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


async def _call_gemini(contents: str, timeout: float = gemini.TOTAL_TIMEOUT) -> _LLMResult:
    try:
        return await gemini.generate_parsed(
            contents,
            schema=_LLMResult,
            temperature=0.2,
            system_instruction=load_system_prompt(),
            timeout=timeout,
        )
    except gemini.GeminiError as e:
        raise FeedbackServiceError(str(e)) from e


# ---------------------------------------------------------------------------
# 문장 나누기 (원문 위치를 기억해서 줄바꿈을 보존)
# ---------------------------------------------------------------------------
# 마침표·물음표·느낌표 뒤에 공백이나 줄 끝이 와야 문장 끝 ('readme.md', '3.5' 는 안 자름)
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’)]*(?=\s|$)")


# PDF 줄바꿈은 단어 중간에서도 생깁니다. 쉼표·조사로 끝난 줄만 띄어서 이어 붙입니다.
_LINE_SENTENCE_END = re.compile(r"[.!?][\"'”’)]*$")
# 이 글자로 끝난 줄은 낱말이 끝난 것으로 보고 다음 줄과 띄어 씁니다 (조사·연결 어미)
_LINE_WORD_END = re.compile(r"(?:[,을를의은는이가에도와과로고며서해면게든데]|면서|하고|하며|에서|으로)$")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """원문에서 문장마다 (시작, 끝) 위치. 줄바꿈도 문장 경계로 봅니다."""
    spans: list[tuple[int, int]] = []

    def add(start: int, end: int) -> None:
        chunk = text[start:end]
        if chunk.strip():
            lead = len(chunk) - len(chunk.lstrip())
            trail = len(chunk) - len(chunk.rstrip())
            spans.append((start + lead, end - trail))

    for line in re.finditer(r"[^\n]+", text):
        cursor = line.start()
        for end in _SENTENCE_END.finditer(line.group()):
            if line.group()[: end.end()].strip(" .").isdigit():  # '2. 협업 경험'의 번호는 문장이 아님
                continue
            add(cursor, line.start() + end.end())
            cursor = line.start() + end.end()
        add(cursor, line.end())
    return spans


def join_wrapped_lines(text: str) -> str:
    """PDF 에서 뽑은 글은 한 문장이 여러 줄로 끊겨 있습니다. 줄 끝까지 찬 줄은 다음 줄과 이어 붙입니다."""
    lines = [line.strip() for line in text.splitlines()]
    width = max((len(line) for line in lines), default=0)
    if width < MIN_WRAP_WIDTH:
        return text

    joined = ""
    wrapped = False  # 앞줄이 문장 중간에서 끊겼는지
    for line in lines:
        if not line:
            if not wrapped:
                joined += "\n"
            continue
        joined += line
        wrapped = len(line) >= width * WRAPPED_LINE_RATIO and not _LINE_SENTENCE_END.search(line)
        if not wrapped:
            joined += "\n"
        elif _LINE_WORD_END.search(line):
            joined += " "
    return joined.strip()


def split_sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text)]


def _norm(s: str) -> str:
    return re.sub(r"[\s\"'“”‘’.,!?·/()\-_]", "", s).lower()


def find_sentence(target: str, sentences: list[str]) -> int | None:
    """Gemini 가 인용한 문장이 원문 몇 번째 문장인지 찾습니다. 없으면 None (= 지어낸 인용)."""
    t = _norm(target)
    if not t:
        return None
    best_i, best_ratio = None, 0.0
    for i, s in enumerate(sentences):
        n = _norm(s)
        if t == n:
            return i
        ratio = difflib.SequenceMatcher(a=t, b=n, autojunk=False).ratio()
        if ratio > best_ratio:
            best_i, best_ratio = i, ratio
    return best_i if best_ratio >= SENTENCE_MATCH_RATIO else None


CLAUSE_MIN = 10  # 문장 일부 인용으로 인정할 최소 글자 수 (_norm 기준)


def find_containing_sentence(target: str, sentences: list[str]) -> int | None:
    """Gemini 가 문장의 일부(쉼표 뒤 절 등)만 인용했을 때, 그 부분이 들어 있는 원문 문장을 찾습니다."""
    t = _norm(target)
    if len(t) < CLAUSE_MIN:
        return None
    for i, s in enumerate(sentences):
        if t in _norm(s):
            return i
    return None


def find_tail_clause(target: str, sentences: list[str]) -> tuple[int | None, str]:
    """인용이 원문 문장의 뒷부분이면 (문장 번호, 인용 앞에 있던 부분)을 돌려줍니다.

    예) 원문 "A 했고, B 했습니다." / 인용 "B 했습니다." → 추천 문장 앞에 "A 했고, " 를 붙여 문장 전체를 바꿉니다.
    """
    frag = target.strip().rstrip(".")
    if len(_norm(frag)) < CLAUSE_MIN:
        return None, ""
    for i, s in enumerate(sentences):
        body = s.strip().rstrip(".")
        if body.endswith(frag) and len(body) > len(frag):
            return i, body[: len(body) - len(frag)]
    return None, ""


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# 키워드 확인: 기술 스택(단어) / 역량·업무(대상 + 행동)
# ---------------------------------------------------------------------------
def _term_in(term: str, text: str) -> bool:
    """영어 용어는 단어 단위로(예: 'PR' 이 'Spring' 에 걸리지 않게), 한글 용어는 포함 여부로 찾습니다."""
    if re.fullmatch(r"[A-Za-z0-9 .+#/\-]+", term):
        return re.search(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", text, re.IGNORECASE) is not None
    return _norm(term) in _norm(text)


def _tech_terms(word: str) -> list[str] | None:
    """기술 스택이면 동의어 목록, 아니면 None."""
    for key, syns in TECH_SYNONYMS.items():
        if _norm(key) == _norm(word) or _norm(word) in {_norm(s) for s in syns}:
            return [key, *syns]
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9 .+#\-]*", word.strip()):  # 사전에 없는 영어 기술명 (예: Kafka)
        return [word.strip()]
    return None


class KeywordRule(BaseModel):
    """키워드 한 조각을 확인하는 규칙."""

    kind: Literal["TECH", "COMPETENCY"]
    terms: list[str] = []  # TECH: 이 중 하나만 있으면 됨
    targets: list[list[str]] = []  # COMPETENCY: 각 그룹에서 하나씩 모두 필요 (대상)
    actions: list[str] = []  # COMPETENCY: 이 중 하나 필요 (행동). 비어 있으면 대상만 확인


def keyword_rules(keyword: str) -> list[KeywordRule]:
    """'Docker·Linux 서버 운영' → [TECH(Docker), COMPETENCY(대상 Linux·서버 + 행동 운영)]. 조각 중 하나만 맞으면 언급."""
    rules: list[KeywordRule] = []
    for part in (p.strip() for p in re.split(r"[·/,]|\(|\)| 및 ", keyword)):
        words = [w for w in part.split() if w and w not in FILLER_WORDS]
        if not words:
            continue
        whole = _tech_terms(" ".join(words))
        if whole is not None:
            rules.append(KeywordRule(kind="TECH", terms=whole))
            continue
        actions: list[str] = []
        if words[-1] in ACTION_SYNONYMS and (len(words) > 1 or words[-1] not in TARGET_SYNONYMS):
            actions = ACTION_SYNONYMS[words[-1]]
            words = words[:-1]
        targets = [_tech_terms(w) or TARGET_SYNONYMS.get(w, [w]) for w in words]
        rules.append(KeywordRule(kind="COMPETENCY", targets=targets, actions=actions))
    return rules


def _rule_in_sentence(rule: KeywordRule, sentence: str) -> bool:
    if rule.kind == "TECH":
        return any(_term_in(t, sentence) for t in rule.terms)
    has_targets = all(any(_term_in(t, sentence) for t in group) for group in rule.targets)
    has_action = not rule.actions or any(_term_in(a, sentence) for a in rule.actions)
    return has_targets and has_action


def find_keyword_sentence(keyword: str, sentences: list[str]) -> str | None:
    """키워드 규칙에 맞는 첫 원문 문장. 역량·업무는 대상과 행동이 '같은 문장'에 있어야 합니다."""
    rules = keyword_rules(keyword)
    return next((s for s in sentences if any(_rule_in_sentence(r, s) for r in rules)), None)


def find_head_word_sentence(keyword: str, sentences: list[str]) -> str | None:
    """'REST API'처럼 영어 단어 여러 개로 된 요건에서 마지막 단어(API)가 있는 첫 원문 문장.

    요건 전체는 안 보여도 핵심 단어가 있으면 '누락'이 아니라 '보완 필요'로 본다 (판정이 실행마다 흔들리지 않게).
    """
    words = keyword.split()
    if len(words) < 2 or not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9.+#-]*", w) for w in words):
        return None
    head = re.compile(rf"(?<![A-Za-z]){re.escape(words[-1])}(?![A-Za-z])", re.IGNORECASE)
    return next((s for s in sentences if head.search(s)), None)


def keyword_in_text(keyword: str, text: str) -> bool:
    return find_keyword_sentence(keyword, split_sentences(text)) is not None


# ---------------------------------------------------------------------------
# 프롬프트 구성
# ---------------------------------------------------------------------------
def build_user_prompt(q: QuestionInput, posting: JobPosting, experiences: list[Experience]) -> str:
    reqs = posting.requirements()
    req_text = "\n".join(f"- [{KIND_LABEL[k]}] {kw}" for k, kw in reqs) or "- (없음)"
    exp_text = (
        "\n\n".join(f"[{e.id}] ({e.source})\n{e.content}" for e in experiences)
        if experiences
        else "(등록된 경험 기록 없음 — 원문에 있는 사실만 사용하세요)"
    )
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(split_sentences(q.answer)))
    return "\n\n".join(
        [
            f"[지원 회사] {posting.company or '미기재'}   [지원 직무] {posting.job_title or '미기재'}",
            f"[요건 목록]\n{req_text}",
            f"[경험 공간 기록]\n{exp_text}",
            f"[자기소개서 문항]\n{q.question}",
            f"[지원자 답변 — 문장별 번호] ({len(q.answer)}자, 제한 {q.char_limit or '없음'})\n{numbered}",
        ]
    )


# ---------------------------------------------------------------------------
# 후처리: 판정 검증
# ---------------------------------------------------------------------------
_KIND_ORDER = {RequirementKind.REQUIRED: 0, RequirementKind.DUTY: 1, RequirementKind.PREFERRED: 2, RequirementKind.TALENT: 3}
_VERDICT_ORDER = {Verdict.MISSING: 0, Verdict.NEEDS_WORK: 1, Verdict.MET: 2}


def _priority(r: RequirementResult | OverallRequirement) -> tuple[bool, int, int]:
    """정렬 순서: 미충족 먼저 → 종류(필수·담당 업무·우대·인재상) → 누락이 보완보다 먼저 → 충족은 맨 뒤."""
    return (r.verdict == Verdict.MET, _KIND_ORDER[r.kind], _VERDICT_ORDER[r.verdict])


def build_requirement_results(
    posting: JobPosting, checks: list[_LLMCheck], answer: str, sentences: list[str]
) -> list[RequirementResult]:
    by_kw = {_norm(c.keyword): c for c in checks}
    results: list[RequirementResult] = []
    for kind, kw in posting.requirements():
        c = by_kw.get(_norm(kw))
        verdict = c.verdict if c else Verdict.MISSING
        quote = None
        if c and c.quote.strip():
            idx = find_sentence(c.quote, sentences)
            if idx is None:
                idx = find_containing_sentence(c.quote, sentences)
            if idx is not None:
                quote = sentences[idx]  # 원문 그대로 돌려줌
            else:
                logger.warning("원문에 없는 인용 무시 (%s): %s", kw, c.quote[:40])
        keyword_sentence = find_keyword_sentence(kw, sentences) or find_head_word_sentence(kw, sentences)

        # 서버 검증
        # - 근거 문장도 규칙에 맞는 문장도 없는데 충족·보완 → 누락 (지어낸 판정)
        # - Gemini 는 누락이라 했지만 규칙(기술 단어 / 대상+행동)에 맞는 문장이 있으면 → 보완 필요
        # - 충족인데 근거 문장이 없으면 → 보완 필요
        if verdict != Verdict.MISSING and quote is None and keyword_sentence is None:
            verdict = Verdict.MISSING
        elif verdict == Verdict.MISSING and keyword_sentence is not None:
            verdict = Verdict.NEEDS_WORK
        if verdict == Verdict.MET and quote is None:
            verdict = Verdict.NEEDS_WORK
        if verdict == Verdict.NEEDS_WORK and quote is None:
            quote = keyword_sentence

        parts = list(dict.fromkeys(c.missing_parts)) if c else []
        if verdict == Verdict.MET:
            parts, feedback = [], ""
        elif verdict == Verdict.MISSING:
            parts, feedback = [MissingPart.WHERE, MissingPart.HOW, MissingPart.RESULT], MISSING_FEEDBACK
        else:
            parts = parts or [MissingPart.HOW, MissingPart.RESULT]
            llm_feedback = c.feedback.strip() if c and c.verdict == Verdict.NEEDS_WORK else ""
            feedback = _clip(llm_feedback, FEEDBACK_MAX) if llm_feedback else DEFAULT_NEEDS_FEEDBACK
        results.append(
            RequirementResult(
                kind=kind,
                keyword=kw,
                verdict=verdict,
                quote=quote if verdict != Verdict.MISSING else None,
                missing_parts=parts,
                feedback=feedback,
            )
        )
    results.sort(key=_priority)
    return results


# ---------------------------------------------------------------------------
# 후처리: 첨삭 검증 · 적용
# ---------------------------------------------------------------------------
_FACT_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*|\d+(?:\.\d+)?")


def _lost_facts(before: str, after: str) -> list[str]:
    """바꾸기 전 문장에 있던 기술명·숫자 중 바꾼 뒤에 사라진 것."""
    after_norm = after.lower()
    return [t for t in dict.fromkeys(_FACT_TOKEN.findall(before)) if (t[0].isdigit() or len(t) >= 2) and t.lower() not in after_norm]


def _invented_facts(after: str, facts: str) -> list[str]:
    """추천 문장에 있는 기술명·숫자 중 지원자 원문과 경험 기록에 없는 것."""
    known = {t.strip(".-").lower() for t in _FACT_TOKEN.findall(facts)}
    tokens = dict.fromkeys(t.strip(".-") for t in _FACT_TOKEN.findall(after))
    return [t for t in tokens if (t[0].isdigit() or len(t) >= 2) and t.lower() not in known]


PROJECT_NAME_MIN = 3  # 프로젝트 이름으로 볼 최소 글자 수 (_norm 기준)
# 어느 프로젝트에나 나올 수 있는 일반 단어는 '다른 프로젝트의 기술'로 보지 않는다
GENERIC_TECH_WORDS = {
    "api", "apis", "rest", "restful", "db", "sql", "ui", "ux", "ai", "it", "pr", "qa", "ci", "cd",
    "url", "http", "https", "json", "crud", "mvp", "sw", "os", "app", "web", "server", "backend", "frontend",
}


def _project_names(e: Experience) -> list[str]:
    """경험 기록에서 프로젝트 이름 후보: 출처의 마지막 항목(예: '포트폴리오 › Q-Flow' → 'Q-Flow')과 내용 첫 줄."""
    names = [e.source.split("›")[-1].strip(), e.content.strip().splitlines()[0].strip() if e.content.strip() else ""]
    return [n for n in dict.fromkeys(names) if len(_norm(n)) >= PROJECT_NAME_MIN]


def _wrong_project(before: str, after: str, experiences: list[Experience]) -> str | None:
    """추천 문장에 경험 기록의 프로젝트 이름을 새로 붙였는데, 원래 문장의 기술이 그 기록에 없으면 그 이름을 돌려줍니다.

    예) 원문 "Redis 분산 락으로 해결했습니다" → 추천 "Q-Flow에서 Redis 분산 락으로 해결했습니다"
        Q-Flow 기록에 Redis 가 없으면 다른 프로젝트 일을 Q-Flow 에 붙인 것이므로 버립니다.
    """
    a, b = _norm(after), _norm(before)
    # 'API'처럼 어느 기록에도 없는 일반 단어는 빼고, 다른 기록에는 있는 기술만 본다 (= 다른 프로젝트의 기술)
    all_records = "\n".join(f"{e.source}\n{e.content}" for e in experiences).lower()
    techs = [
        t for t in dict.fromkeys(_FACT_TOKEN.findall(before))
        if not t[0].isdigit() and len(t) >= 2 and t.lower() not in GENERIC_TECH_WORDS and t.lower() in all_records
    ]
    for e in experiences:
        record = f"{e.source}\n{e.content}".lower()
        for name in _project_names(e):
            n = _norm(name)
            if n in a and n not in b:
                missing = [t for t in techs if t.lower() not in record]
                if missing:
                    return f"{name} 기록에 없음: {', '.join(missing)}"
    return None


REPEAT_MIN = 6  # 앞뒤 문장과 겹친다고 볼 최소 글자 수 (_norm 기준)


def _repeats_neighbor(sentences: list[str], idx: int, after: str) -> str | None:
    """추천 문장에 새로 들어간 말이 바로 앞뒤 문장에 이미 있으면 그 말을 돌려줍니다 (= 중복 첨삭)."""
    a, before = _norm(after), _norm(sentences[idx])
    for j in (idx - 1, idx + 1):
        if not 0 <= j < len(sentences):
            continue
        n = _norm(sentences[j])
        for m in difflib.SequenceMatcher(a=a, b=n, autojunk=False).get_matching_blocks():
            piece = a[m.a : m.a + m.size]
            if m.size >= REPEAT_MIN and piece not in before:
                return piece
    return None


# '처음 팀 프로젝트'처럼 원문이 이름을 밝히지 않은 경험에는 Gemini 가 짐작한 프로젝트 이름을 붙이지 못하게 한다
UNNAMED_EXPERIENCE = re.compile(r"처음|초기|첫")


def _names_unnamed(before: str, after: str, experiences: list[Experience]) -> str | None:
    """이름 없는 경험('처음·초기·첫') 문장에 프로젝트 이름을 새로 붙였으면 그 이름을 돌려줍니다."""
    if not UNNAMED_EXPERIENCE.search(before):
        return None
    a, b = _norm(after), _norm(before)
    for e in experiences:
        for name in _project_names(e):
            n = _norm(name)
            if n in a and n not in b:
                return name
    return None


HEDGE_WORDS = ("거의", "조금", "약간", "대부분", "일부", "종종", "가끔")  # 빠지면 사실이 과장됨
LESSON_WORDS = ("배웠", "느꼈", "깨달")  # 빠지면 '무엇을 배웠는지'가 사라짐
KEEP_MIN = 0.5  # 원문 단어 중 추천 문장에 남아야 하는 비율
_STEM_STOP = {"있습", "했습", "합니", "됩니", "니다", "그리", "또한", "이처", "통해", "위해", "하고", "하며", "에서", "으로", "경험", "프로"}


def _stems(text: str) -> set[str]:
    """한글 단어의 앞 두 글자 (조사·어미가 달라져도 같은 단어로 보기 위해)."""
    return {w[:2] for w in re.findall(r"[가-힣]{2,}", text)} - _STEM_STOP


def _lost_meaning(before: str, after: str, from_record: bool = False) -> str | None:
    """추천 문장이 원문 내용을 빠뜨리거나 배운 점을 지어냈으면 그 내용을 돌려줍니다. (정도 표현 · 배운 점 · 원문 단어 절반 이상)"""
    lost = [w for w in (*HEDGE_WORDS, *LESSON_WORDS) if w in before and w not in after]
    if lost:
        return ", ".join(lost)
    added = [w for w in LESSON_WORDS if w in after and w not in before]
    if added:  # 원문에 없는 '배운 점'을 지어내 덧붙임
        return "원문에 없는 배운 점: " + ", ".join(added)
    b, a = _stems(before), _stems(after)
    # 경험 기록의 사실로 구체화한 문장은 단어가 많이 바뀌므로, 원문 단어가 하나라도 남아 있으면 통과시킨다
    if from_record and b & a:
        return None
    if b and len(b & a) / len(b) < KEEP_MIN:
        return f"원문 단어 {len(b - a)}/{len(b)}개 빠짐"
    return None


def _reject(rejected: list[tuple[_LLMEdit, str]] | None, e: _LLMEdit, reason: str) -> None:
    """버린 첨삭을 지표에 남기고, 다시 요청할 때 알려 줄 수 있게 모아 둡니다."""
    FEEDBACK_DROPPED.labels(reason).inc()
    if rejected is not None:
        rejected.append((e, reason))


def build_suggestions(
    edits: list[_LLMEdit],
    sentences: list[str],
    experiences: list[Experience],
    rejected: list[tuple[_LLMEdit, str]] | None = None,
    base: tuple[list[Suggestion], dict[int, Suggestion], dict[int, list[Suggestion]]] | None = None,
) -> tuple[list[Suggestion], dict[int, Suggestion], dict[int, list[Suggestion]]]:
    """첨삭을 원문 문장에 맞춰 검증합니다. 원문에 없는 문장, 사실을 지우거나 지어낸 첨삭은 버립니다.

    rejected 를 주면 버린 첨삭과 이유를 담아 줍니다. base 를 주면 이미 통과한 첨삭 뒤에 이어 붙입니다 (다시 요청한 첨삭).
    """
    sources = {e.id: e.source for e in experiences}
    facts = "\n".join([*sentences, *(e.content for e in experiences)])
    suggestions: list[Suggestion] = list(base[0]) if base else []
    replace_at: dict[int, Suggestion] = dict(base[1]) if base else {}  # 문장 번호 → 바꾸기/삭제
    insert_after: dict[int, list[Suggestion]] = {k: list(v) for k, v in base[2].items()} if base else {}  # 문장 번호 → 그 뒤에 추가

    # 요건 보완·인재상 첨삭을 먼저 받고, 표현 다듬기는 뒤로 미뤄 MAX_EDITS 안에서 밀려나게 한다.
    order = {ReasonType.SUPPLEMENT: 0, ReasonType.TALENT: 1}
    expression_count = sum(1 for x in suggestions if x.reason_type == ReasonType.EXPRESSION)
    FEEDBACK_EDITS.labels("candidate").inc(len(edits))
    for e in sorted(edits, key=lambda x: order.get(x.reason_type, 2)):
        if len(suggestions) >= MAX_EDITS:
            break
        if e.reason_type == ReasonType.EXPRESSION:
            if expression_count >= MAX_EXPRESSION_EDITS:
                logger.info("표현 다듬기 첨삭은 %d개까지만: %s", MAX_EXPRESSION_EDITS, e.before[:40])
                _reject(rejected, e, "expression_limit")
                continue
        evidence_id = e.evidence_id.strip() or None
        evidence_source = None
        if evidence_id == ANSWER_EVIDENCE_ID:
            evidence_source = "지원자 원문"
        elif evidence_id in sources:
            evidence_source = sources[evidence_id]
        elif evidence_id is not None:
            logger.warning("존재하지 않는 근거 id 무시: %s", evidence_id)
            evidence_id = None

        after = e.after.strip() or None
        # 문항별로 나눠 보낼 때 Gemini 가 '1. ' 같은 문항 번호를 추천 문장 앞에 붙이는 경우가 있어 뗀다
        # (Gemini 가 인용한 before 에도 번호가 붙어 올 수 있어 before 로 판단하지 않고 항상 뗀다)
        if after:
            after = re.sub(r"^\s*\d{1,2}[.)]\s*(?=\D)", "", after) or None
        invented = _invented_facts(after or "", facts)
        if invented:
            logger.warning("원문에 없는 기술명·수치를 넣은 첨삭 무시: %s", invented)
            _reject(rejected, e, "invented_fact")
            continue
        common = dict(
            reason_type=e.reason_type,
            title=_clip(e.title, TITLE_MAX),
            keyword=e.keyword.strip() or None,
            evidence_id=evidence_id,
            evidence_source=evidence_source,
        )
        if e.before.strip():
            idx = find_sentence(e.before, sentences)
            if idx is None and after:
                # 긴 문장의 뒤쪽 절만 인용한 경우: 앞부분을 붙여 문장 전체를 바꾸는 첨삭으로 만든다.
                idx, head = find_tail_clause(e.before, sentences)
                if idx is not None:
                    after = head + after
            if idx is None or idx in replace_at:
                logger.warning("원문에 없는 문장 첨삭 무시: %s", e.before[:40])
                _reject(rejected, e, "sentence_not_found")
                continue
            if _norm(after or "") == _norm(sentences[idx]):  # 띄어쓰기만 바꾼 첨삭
                _reject(rejected, e, "no_change")
                continue
            lost = _lost_facts(sentences[idx], after or "")
            if lost:  # 다듬다가 기술명·수치를 지우면 버림 (삭제도 마찬가지)
                logger.warning("기술명·수치를 지우는 첨삭 무시 %s: %s", lost, sentences[idx][:40])
                _reject(rejected, e, "lost_fact")
                continue
            unnamed = _names_unnamed(sentences[idx], after, experiences) if after else None
            if unnamed:  # '처음 팀 프로젝트'를 특정 프로젝트로 바꾸면 사실이 달라지므로 버림
                logger.warning("이름 없는 경험에 프로젝트 이름을 붙인 첨삭 무시 (%s): %s", unnamed, sentences[idx][:40])
                _reject(rejected, e, "unnamed_project")
                continue
            # 지어낸 사실은 위에서 이미 버렸으므로, 원문 전체에 없는 기술명·수치는 경험 기록에서 온 것이다
            from_record = bool(_invented_facts(after or "", " ".join(sentences)))
            meaning = _lost_meaning(sentences[idx], after, from_record) if after else None
            if meaning:  # 다듬다가 원문 내용을 빠뜨리면 버림
                logger.warning("원문 내용을 빠뜨린 첨삭 무시 (%s): %s", meaning, sentences[idx][:40])
                _reject(rejected, e, "lost_meaning")
                continue
            wrong = _wrong_project(sentences[idx], after or "", experiences) if after else None
            if wrong:  # 다른 프로젝트에서 한 일을 이 프로젝트에 붙이면 사실이 달라지므로 버림
                logger.warning("근거 기록과 맞지 않는 프로젝트를 붙인 첨삭 무시 (%s): %s", wrong, sentences[idx][:40])
                _reject(rejected, e, "wrong_project")
                continue
            repeated = _repeats_neighbor(sentences, idx, after or "") if after else None
            if repeated:  # 바로 앞뒤 문장에 있는 말을 다시 넣으면 중복이 되므로 버림
                logger.warning("앞뒤 문장을 되풀이하는 첨삭 무시 (%s): %s", repeated, sentences[idx][:40])
                _reject(rejected, e, "repeats_neighbor")
                continue
            # 글자가 같으면 줄을 이으며 어긋난 띄어쓰기를 바로잡은 Gemini 쪽 문장을 보여 줍니다.
            before = e.before.strip() if _norm(e.before) == _norm(sentences[idx]) else sentences[idx]
            s = Suggestion(change_type="REPLACE" if after else "DELETE", before_text=before, after_text=after, **common)
            replace_at[idx] = s
        elif after:
            idx = find_sentence(e.insert_after, sentences) if e.insert_after.strip() else None
            if idx is None:
                idx = len(sentences) - 1
            s = Suggestion(change_type="ADD", before_text=None, after_text=after, **common)
            insert_after.setdefault(idx, []).append(s)
        else:
            continue
        suggestions.append(s)
        FEEDBACK_EDITS.labels("kept").inc()
        if e.reason_type == ReasonType.EXPRESSION:
            expression_count += 1  # 검증을 통과해 실제로 들어간 것만 센다
    return suggestions, replace_at, insert_after


def apply_suggestions(
    text: str, replace_at: dict[int, Suggestion], insert_after: dict[int, list[Suggestion]]
) -> tuple[str, list[Segment]]:
    """원문에 첨삭을 적용합니다. 문장 사이의 줄바꿈·공백은 원문 그대로 둡니다."""
    spans = sentence_spans(text)
    segments: list[Segment] = []
    out: list[str] = []
    keep_start: int | None = None  # 이어지는 '그대로' 문장 묶음의 시작 위치
    keep_end = 0
    prev_end = 0

    def flush_keep() -> None:
        nonlocal keep_start
        if keep_start is not None:
            segments.append(Segment(type="keep", text=text[keep_start:keep_end]))
            keep_start = None

    for i, (start, end) in enumerate(spans):
        out.append(text[prev_end:start])  # 문장 사이 공백·줄바꿈
        prev_end = end
        sentence = text[start:end]
        if i in replace_at:
            flush_keep()
            segments.append(Segment(type="delete", text=sentence))
            if replace_at[i].after_text:
                segments.append(Segment(type="add", text=replace_at[i].after_text))
                out.append(replace_at[i].after_text)
        else:
            if keep_start is None:
                keep_start = start
            keep_end = end
            out.append(sentence)
        for add in insert_after.get(i, []):
            flush_keep()
            segments.append(Segment(type="add", text=add.after_text or ""))
            out.append(" " + (add.after_text or ""))
    flush_keep()
    out.append(text[prev_end:])
    revised = re.sub(r"[ \t]{2,}", " ", "".join(out))
    revised = re.sub(r"\n[ \t]+", "\n", revised).strip()
    return revised, segments


# ---------------------------------------------------------------------------
# 후처리: 카드 · 요건 반영 · 종합
# ---------------------------------------------------------------------------
def build_cards(suggestions: list[Suggestion], missing: list[tuple[RequirementKind, str]] = ()) -> list[ReasonCard]:
    """'왜 이렇게 고쳤나요' 카드: 첨삭 카드 + 이 문항에 배정된 누락 카드."""
    cards = [
        ReasonCard(
            type=s.reason_type,
            title=s.title,
            note=f"근거: {s.evidence_source}" if s.evidence_source else "근거: 지원자 원문",
        )
        for s in suggestions
    ]
    for _, kw in missing:
        cards.append(
            ReasonCard(
                type=ReasonType.MISSING,
                title=f"'{_clip(kw, CARD_KEYWORD_MAX)}' 요건은 자료에서 찾지 못했어요",
                note=MISSING_CARD_NOTE,
            )
        )
    return cards


def build_coverage(results: list[RequirementResult] | list[OverallRequirement]) -> dict[str, Coverage]:
    coverage: dict[str, Coverage] = {}
    for kind in RequirementKind:
        items = [r for r in results if r.kind == kind]
        if items:
            coverage[kind.value] = Coverage(total=len(items), mentioned=sum(r.verdict != Verdict.MISSING for r in items))
    return coverage


def aggregate_results(posting: JobPosting, questions: list[QuestionFeedback]) -> OverallResult:
    """요건 전체 × 문항 전체: 요건마다 모든 문항 중 가장 좋은 판정을 고릅니다. (Gemini 재호출 없음)

    - 판정 우선순위: 충족 > 보완 필요 > 누락
    - 같은 판정이면 근거 문장이 있는 문항, 그다음 앞 문항을 고릅니다.
    """
    overall: list[OverallRequirement] = []
    for kind, kw in posting.requirements():
        candidates = [
            (q.id, r) for q in questions for r in q.requirements if r.kind == kind and _norm(r.keyword) == _norm(kw)
        ]
        mentioned_in = [qid for qid, r in candidates if r.verdict != Verdict.MISSING]
        if not candidates:
            overall.append(OverallRequirement(kind=kind, keyword=kw, verdict=Verdict.MISSING, feedback=MISSING_FEEDBACK))
            continue
        qid, best = max(
            enumerate(candidates),
            key=lambda item: (_VERDICT_ORDER[item[1][1].verdict], item[1][1].quote is not None, -item[0]),
        )[1]
        overall.append(
            OverallRequirement(
                kind=kind,
                keyword=kw,
                verdict=best.verdict,
                question_id=qid if best.verdict != Verdict.MISSING else None,
                quote=best.quote,
                missing_parts=best.missing_parts,
                feedback=best.feedback,
                mentioned_in=mentioned_in,
            )
        )
    overall.sort(key=_priority)

    evaluated = len(overall)
    matched = sum(r.verdict == Verdict.MET for r in overall)
    return OverallResult(
        requirements=overall,
        coverage=build_coverage(overall),
        matched_count=matched,
        mentioned_count=sum(r.verdict != Verdict.MISSING for r in overall),
        evaluated_count=evaluated,
        match_rate=round(matched / evaluated * 100, 2) if evaluated else 0.0,
    )


def assign_missing_cards(questions: list[QuestionFeedback], overall: OverallResult) -> None:
    """자소서 전체에서 누락인 필수·담당 업무 요건만, 문항마다 MAX_MISSING_CARDS_PER_QUESTION 장씩 나눠 붙입니다.

    다른 문항에 언급된 요건은 누락 카드를 만들지 않고, 같은 요건을 여러 문항에 반복하지 않습니다.
    """
    missing = [
        (r.kind, r.keyword)
        for r in overall.requirements
        if r.verdict == Verdict.MISSING and r.kind in (RequirementKind.REQUIRED, RequirementKind.DUTY)
    ]
    for i, q in enumerate(questions):
        start = i * MAX_MISSING_CARDS_PER_QUESTION
        q.cards = build_cards(q.suggestions, missing[start : start + MAX_MISSING_CARDS_PER_QUESTION])


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------
async def _retry_edits(
    prompt: str,
    timeout: float,
    rejected: list[tuple[_LLMEdit, str]] = (),
    fixed: list[str] = (),
) -> list[_LLMEdit]:
    """첨삭만 다시 요청합니다. 버린 첨삭의 이유와 이미 고친 문장을 함께 알려 줍니다.

    실패해도 이미 받은 요건 판정·첨삭은 보여 줄 수 있게 빈 목록을 돌려줍니다.
    """
    if timeout < gemini.MIN_CALL_TIMEOUT:
        return []
    request = RETRY_EDITS_REQUEST
    reasons = [(e, REJECT_REASONS[r]) for e, r in rejected if r in REJECT_REASONS]
    if reasons:
        request += "\n아래 첨삭은 서버 검증에서 버려졌습니다. 같은 이유로 버려지지 않게 다시 고치세요.\n" + "\n".join(
            f'- "{_clip(e.before or e.after, 60)}" → {why}' for e, why in reasons
        )
    if fixed:
        request += "\n이미 고친 문장이니 다시 고르지 마세요.\n" + "\n".join(f'- "{_clip(t, 60)}"' for t in fixed)
    try:
        return (await _call_gemini(f"{prompt}\n\n{request}", timeout)).edits
    except FeedbackServiceError as e:
        logger.warning("첨삭 재요청 실패: %s", e)
        return []


@dataclass
class _Part:
    """문항(또는 문항 안의 한 부분) 첨삭 결과와, 나중에 첨삭을 덜어 내고 다시 적용할 때 쓰는 위치 정보."""

    feedback: QuestionFeedback
    replace_at: dict[int, Suggestion]
    insert_after: dict[int, list[Suggestion]]


async def review_question(q: QuestionInput, posting: JobPosting, experiences: list[Experience]) -> QuestionFeedback:
    """문항 1개를 판정·첨삭합니다."""
    return (await _review_part(q, posting, experiences)).feedback


async def _review_part(q: QuestionInput, posting: JobPosting, experiences: list[Experience]) -> _Part:
    q = q.model_copy(update={"answer": join_wrapped_lines(q.answer)})
    sentences = split_sentences(q.answer)
    prompt = build_user_prompt(q, posting, experiences)
    # 다시 요청하는 시간까지 합쳐 Spring 의 응답 대기 시간 안에 끝냅니다.
    deadline = time.monotonic() + gemini.TOTAL_TIMEOUT
    llm = await _call_gemini(prompt)

    results = build_requirement_results(posting, llm.checks, q.answer, sentences)
    rejected: list[tuple[_LLMEdit, str]] = []
    suggestions, replace_at, insert_after = build_suggestions(llm.edits, sentences, experiences, rejected)
    if not suggestions or (len(suggestions) < RETRY_MIN_EDITS and any(r in REJECT_REASONS for _, r in rejected)):
        # 첨삭을 빠뜨렸거나 검증에서 많이 버려졌으면, 버린 이유를 알려 주고 첨삭만 한 번 더 요청합니다.
        FEEDBACK_EDITS.labels("retry").inc()
        fixed = [x.before_text for x in suggestions if x.before_text]
        edits = await _retry_edits(prompt, deadline - time.monotonic(), rejected, fixed)
        suggestions, replace_at, insert_after = build_suggestions(
            edits, sentences, experiences, base=(suggestions, replace_at, insert_after)
        )
    revised, segments = apply_suggestions(q.answer, replace_at, insert_after)

    feedback = QuestionFeedback(
        id=q.id,
        question=q.question,
        original_answer=q.answer,
        revised_answer=revised,
        segments=segments,
        suggestions=suggestions,
        cards=build_cards(suggestions),  # 누락 카드는 전체 종합 후 assign_missing_cards 에서 붙임
        requirements=results,
        coverage=build_coverage(results),
        original_char_count=len(q.answer),
        char_count=len(revised),
        char_limit=q.char_limit,
        over_limit=bool(q.char_limit and len(revised) > q.char_limit),
    )
    return _Part(feedback, replace_at, insert_after)


# ---------------------------------------------------------------------------
# 문항별 첨삭: Spring 이 자기소개 전체를 한 문항으로 보내도, 문항 제목으로 나눠 따로 첨삭한 뒤 하나로 합칩니다.
# ---------------------------------------------------------------------------
SECTION_HEADING = re.compile(r"^\s*\d{1,2}[.)]\s*\S")  # '1. 지원 동기', '2) 협업 경험'
SECTION_NAMES = {"성장과정", "지원동기", "직무역량", "입사후포부", "성격의장단점", "장단점", "협업경험", "문제해결경험"}
SECTION_HEADING_MAX = 40  # 제목 줄은 짧다
# 서명·날짜 줄 ('2026년 12월 21일 작성자: 김지원', '위 기재 사항은 사실과 다름없습니다') 은 첨삭하지 않는다
SIGNATURE_LINE = re.compile(r"작성자\s*[:：]|^\s*\d{4}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일|^\s*위의?\s*(?:모든\s*)?기재\s*사항")
SECTION_MAX_EDITS = 3  # 문항 하나에서 보여 줄 첨삭 수
TOTAL_MAX_EDITS = 8  # 자기소개 전체에서 보여 줄 첨삭 수


def _is_section_heading(line: str) -> bool:
    t = line.strip()
    if not t or len(t) > SECTION_HEADING_MAX or re.search(r"[.!?…。][\"'”’)\]]*$", t):  # 문장으로 끝나면 제목 아님
        return False
    return bool(SECTION_HEADING.match(t)) or _norm(t) in SECTION_NAMES


def split_sections(answer: str) -> list[tuple[str, str]]:
    """'1. 지원 동기' 같은 문항 제목으로 답변을 나눕니다. 제목이 2개 미만이면 나누지 않습니다 (빈 목록)."""
    sections: list[tuple[str, list[str]]] = []
    lead: list[str] = []  # 첫 제목 앞에 있는 글은 첫 문항에 붙인다
    for line in answer.splitlines():
        if SIGNATURE_LINE.search(line):
            continue
        if _is_section_heading(line):
            sections.append((line.strip(), []))
        elif sections:
            sections[-1][1].append(line)
        else:
            lead.append(line)
    result = [(h, "\n".join(body).strip()) for h, body in sections]
    result = [(h, b) for h, b in result if b]
    if len(result) < 2:
        return []
    if "\n".join(lead).strip():
        h, b = result[0]
        result[0] = (h, "\n".join(lead).strip() + "\n\n" + b)
    return result


_VERDICT_RANK = {Verdict.MET: 0, Verdict.NEEDS_WORK: 1, Verdict.MISSING: 2}


def merge_requirements(groups: list[list[RequirementResult]]) -> list[RequirementResult]:
    """문항마다 따로 판정한 요건을 합칩니다. 한 문항이라도 충족했으면 충족, 아니면 보완 필요, 어디에도 없으면 누락."""
    best: dict[tuple[RequirementKind, str], RequirementResult] = {}
    for group in groups:
        for r in group:
            key = (r.kind, _norm(r.keyword))
            if key not in best or _VERDICT_RANK[r.verdict] < _VERDICT_RANK[best[key].verdict]:
                best[key] = r
    return sorted(best.values(), key=_priority)


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _added_numbers(s: Suggestion) -> set[str]:
    """추천 문장에 새로 들어간 숫자 (원래 문장에 없던 것)."""
    return set(_NUMBER.findall(s.after_text or "")) - set(_NUMBER.findall(s.before_text or ""))


def _trim_parts(parts: list[_Part]) -> list[QuestionFeedback]:
    """문항별 결과를 합치기 전에 첨삭을 덜어 냅니다. 덜어 낸 첨삭은 수정본·구간에서도 빠집니다.

    - 문항당 SECTION_MAX_EDITS 개, 전체 TOTAL_MAX_EDITS 개까지
    - 다른 문장의 수치를 끌어온 첨삭은 같은 수치마다 1개까지 (여러 첨삭에 '1.2초 → 0.3초'가 반복되지 않게)
    """
    used: set[str] = set()
    total = 0
    trimmed: list[QuestionFeedback] = []
    for part in parts:
        keep: list[Suggestion] = []
        for s in part.feedback.suggestions:
            if len(keep) >= SECTION_MAX_EDITS or total >= TOTAL_MAX_EDITS:
                continue
            added = _added_numbers(s)
            if added & used:
                logger.warning("다른 첨삭에 이미 넣은 수치를 반복한 첨삭 무시 %s: %s", sorted(added & used), (s.before_text or "")[:40])
                FEEDBACK_DROPPED.labels("repeated_number").inc()
                continue
            used |= added
            keep.append(s)
            total += 1
        FEEDBACK_EDITS.labels("shown").inc(len(keep))
        kept = {id(s) for s in keep}
        replace_at = {i: s for i, s in part.replace_at.items() if id(s) in kept}
        insert_after = {i: [s for s in ss if id(s) in kept] for i, ss in part.insert_after.items()}
        fb = part.feedback
        revised, segments = apply_suggestions(fb.original_answer, replace_at, {i: ss for i, ss in insert_after.items() if ss})
        trimmed.append(fb.model_copy(update={"suggestions": keep, "revised_answer": revised, "segments": segments}))
    return trimmed


async def review_question_by_section(
    q: QuestionInput, posting: JobPosting, experiences: list[Experience]
) -> QuestionFeedback:
    """문항 제목이 여러 개면 문항마다 따로 첨삭하고(동시에), 결과를 원래 문항 하나로 합칩니다."""
    sections = split_sections(join_wrapped_lines(q.answer))
    if not sections:
        return await review_question(q, posting, experiences)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_QUESTIONS)

    async def run(i: int, heading: str, body: str) -> _Part:
        sub = QuestionInput(id=f"{q.id}#{i}", question=f"{q.question} - {heading}", answer=body)
        async with semaphore:
            return await _review_part(sub, posting, experiences)

    raw = list(await asyncio.gather(*(run(i, h, b) for i, (h, b) in enumerate(sections, 1))))
    parts = _trim_parts(raw)

    suggestions: list[Suggestion] = []
    for part in parts:  # 문항 순서대로, 문항마다 우선순위 높은 첨삭부터
        suggestions.extend(part.suggestions)

    segments: list[Segment] = []
    revised: list[str] = []
    for (heading, _), part in zip(sections, parts):
        segments.append(Segment(type="keep", text=f"{heading}\n\n"))
        segments.extend(part.segments)
        segments.append(Segment(type="keep", text="\n\n"))
        revised.append(f"{heading}\n\n{part.revised_answer}")
    revised_answer = "\n\n".join(revised)
    requirements = merge_requirements([part.requirements for part in parts])

    return QuestionFeedback(
        id=q.id,
        question=q.question,
        original_answer=q.answer,
        revised_answer=revised_answer,
        segments=segments,
        suggestions=suggestions,
        cards=build_cards(suggestions),
        requirements=requirements,
        coverage=build_coverage(requirements),
        original_char_count=len(q.answer),
        char_count=len(revised_answer),
        char_limit=q.char_limit,
        over_limit=bool(q.char_limit and len(revised_answer) > q.char_limit),
    )


async def generate_feedback(req: FeedbackRequest) -> FeedbackResponse:
    """모든 문항을 첨삭하고(최대 MAX_CONCURRENT_QUESTIONS 개 동시), 자소서 전체 결과를 종합합니다.

    '첨삭 반영하고 재분석' 은 문항 1개만 보내도 됩니다. (그 문항 기준으로 종합)
    """
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_QUESTIONS)

    async def run(q: QuestionInput) -> QuestionFeedback:
        async with semaphore:
            return await review_question_by_section(q, req.posting, req.experiences)

    results = list(await asyncio.gather(*(run(q) for q in req.questions)))
    overall = aggregate_results(req.posting, results)
    assign_missing_cards(results, overall)
    return FeedbackResponse(results=results, overall=overall)
