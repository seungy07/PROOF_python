"""자기소개서 첨삭 서비스 — 요건 판정 + 문장 단위 짧은 첨삭.

화면: 문항 탭 / 첨삭 보기(빨간 삭제·초록 추가) / 왜 이렇게 고쳤나요(짧은 카드) / 이 문항의 요건 반영
DB  : requirement_results(verdict·feedback) / evidences(quote) / revision_suggestions(before·after·reason)

설계 원칙
- Gemini 는 답변 전체를 다시 쓰지 않고, '바꿀 문장'만 최대 MAX_EDITS 개 고릅니다. (짧은 결과)
- Gemini 가 인용한 문장(quote, before, insert_after)은 서버가 원문에 실제로 있는지 검증합니다.
- 키워드가 원문에 있는지는 동의어 사전으로 서버가 한 번 더 확인합니다.
- 원문·경험 공간에 없는 사실은 쓰지 않습니다. 근거 id 도 서버가 검증합니다.
실행은 프로젝트 루트의 AppStart.py 에서 합니다. (POST /feedback)
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "feedback.txt"

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = "gemini-3.1-flash-lite,gemini-3.5-flash"
RETRYABLE_CODES = {429, 500, 503, 504}
MAX_ATTEMPTS_PER_MODEL = 3
MAX_CONCURRENT_QUESTIONS = 3

MAX_EDITS = 4  # 문항당 첨삭 문장 수 (화면 카드 수)
TITLE_MAX = 40  # 카드 제목 최대 글자
FEEDBACK_MAX = 60  # 요건별 수정 방향 최대 글자
SENTENCE_MATCH_RATIO = 0.85  # 인용 문장이 원문 문장과 이 이상 비슷해야 인정
ANSWER_EVIDENCE_ID = "answer"
MISSING_CARD_NOTE = "없는 경험은 쓰지 않아요. 관련 자료가 있으면 경험 공간에 추가해 주세요."
DEFAULT_NEEDS_FEEDBACK = "관련 경험의 상황·행동·결과를 구체적으로 쓰세요"
CARD_KEYWORD_MAX = 15  # 누락 카드 제목에 넣을 키워드 최대 글자

# 동의어 사전: 공고 키워드(정규화 전) → 원문에 이 단어 중 하나가 있으면 '언급'으로 봄
# 공고 키워드가 DB(requirements.keyword)에서 오면 여기에 계속 추가하면 됩니다.
SYNONYMS: dict[str, list[str]] = {
    "SQL": ["SQL", "MySQL", "MS-SQL", "MSSQL", "Oracle", "PostgreSQL", "쿼리", "DB", "데이터베이스"],
    "PostgreSQL": ["PostgreSQL", "Postgres", "포스트그레"],
    "Git": ["Git", "GitHub", "GitLab", "깃허브", "깃", "PR", "Pull Request"],
    "Python": ["Python", "파이썬"],
    "Django": ["Django", "장고", "DRF"],
    "Docker": ["Docker", "도커", "컨테이너"],
    "Linux": ["Linux", "리눅스"],
    "Redis": ["Redis", "레디스", "캐시"],
    "Celery": ["Celery", "비동기 작업", "작업 큐"],
    "API": ["API", "REST", "ajax", "연동", "통신"],
    "테스트 코드": ["테스트", "JUnit", "pytest", "단위 테스트"],
    "AI 코딩 도구": ["Claude", "Cursor", "Copilot", "ChatGPT", "AI 도구"],
}

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 설정 (.env) — 추후 core/config.py 로 옮길 예정
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    internal_api_key: str = ""
    gemini_api_key: str = ""
    gemini_model: str = ""
    gemini_fallback_models: str = ""  # 쉼표로 구분, 비우면 DEFAULT_FALLBACK_MODELS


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
    """요건 1개 판정 → requirement_results + evidences(quote)."""

    kind: RequirementKind
    keyword: str
    verdict: Verdict
    quote: str | None = None  # 원문에서 검증된 관련 문장
    missing_parts: list[MissingPart] = []
    feedback: str = ""  # 짧은 수정 방향


class Segment(BaseModel):
    type: Literal["keep", "delete", "add"]
    text: str


class Suggestion(BaseModel):
    """문장 단위 첨삭 1건 = '왜 이렇게 고쳤나요' 카드 1장 → revision_suggestions."""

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
    requirements: list[RequirementResult]  # 정렬: 필수 누락 → 필수 보완 → 우대 … → 충족
    coverage: dict[str, Coverage]  # kind → 언급 수 (예: REQUIRED 4개 중 3개)
    original_char_count: int
    char_count: int
    char_limit: int | None
    over_limit: bool


class FeedbackResponse(BaseModel):
    results: list[QuestionFeedback]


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
    feedback: str = Field(description="수정 방향 한 문장, 40자 이내. 충족이면 빈 문자열")


class _LLMEdit(BaseModel):
    before: str = Field(description="바꾸거나 지울 원문 문장 전체를 그대로 복사. 추가(ADD)면 빈 문자열")
    after: str = Field(description="새 문장 한 개, 80자 이내. 삭제면 빈 문자열")
    insert_after: str = Field(description="추가(ADD)일 때 이 원문 문장 뒤에 넣음. 그 외에는 빈 문자열")
    reason_type: ReasonType
    keyword: str = Field(description="관련 요건 키워드. 없으면 빈 문자열")
    title: str = Field(description="카드 제목 한 줄, 30자 이내")
    evidence_id: str = Field(description="근거 기록 id. 원문이면 'answer', 없으면 빈 문자열")


class _LLMResult(BaseModel):
    checks: list[_LLMCheck]
    edits: list[_LLMEdit]


# ---------------------------------------------------------------------------
# Gemini 호출 (재시도 + 모델 전환)
# ---------------------------------------------------------------------------
@lru_cache
def get_client() -> genai.Client:
    api_key = get_settings().gemini_api_key
    if not api_key:
        raise FeedbackServiceError("GEMINI_API_KEY 가 비어 있습니다. 프로젝트 루트의 .env 를 확인하세요.")
    return genai.Client(api_key=api_key)


def get_model_candidates() -> list[str]:
    settings = get_settings()
    fallback = settings.gemini_fallback_models or DEFAULT_FALLBACK_MODELS
    names = [settings.gemini_model or DEFAULT_MODEL, *(m.strip() for m in fallback.split(","))]
    return list(dict.fromkeys(n for n in names if n))


@lru_cache
def load_system_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


async def _call_gemini(contents: str) -> _LLMResult:
    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=load_system_prompt(),
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=_LLMResult,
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
                    raise FeedbackServiceError(f"Gemini API 호출 실패 ({e.code}, {model}): {e.message}") from e
                logger.warning("Gemini %s 일시 오류 %s (%d/%d)", model, e.code, attempt, MAX_ATTEMPTS_PER_MODEL)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    await asyncio.sleep(2**attempt)
        if response is not None:
            break
        logger.warning("Gemini %s 계속 실패 → 다음 모델로 전환", model)

    if response is None:
        code = last_error.code if last_error else "?"
        raise FeedbackServiceError(f"모든 Gemini 모델이 응답하지 않습니다 ({code}). 잠시 후 다시 시도하세요.") from last_error

    if isinstance(response.parsed, _LLMResult):
        return response.parsed
    if not response.text:
        raise FeedbackServiceError("Gemini 응답이 비어 있습니다. (안전 필터 차단 가능성)")
    try:
        return _LLMResult.model_validate_json(response.text)
    except ValueError as e:
        raise FeedbackServiceError(f"Gemini 응답을 해석하지 못했습니다: {response.text[:200]}") from e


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
# 문장·키워드 유틸
# ---------------------------------------------------------------------------
_SENTENCE_RE = re.compile(r"[^\n.!?]*[.!?]+[\"'”’)]*|[^\n.!?]+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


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


def keyword_terms(keyword: str) -> list[str]:
    """키워드 + 동의어. 'PostgreSQL·SQL', 'Celery·Redis' 처럼 묶인 키워드는 쪼개서 각각 찾습니다."""
    parts = [p.strip() for p in re.split(r"[·/,]| 및 |\(|\)", keyword) if p.strip()]
    terms = set(parts) | {keyword}
    for part in parts:
        for key, syns in SYNONYMS.items():
            if _norm(key) == _norm(part) or _norm(key) in _norm(part):
                terms.update(syns)
    return [t for t in terms if len(_norm(t)) >= 2]


def _term_in(term: str, text: str) -> bool:
    """영어 용어는 단어 단위로(예: 'PR' 이 'Spring' 에 걸리지 않게), 한글 용어는 포함 여부로 찾습니다."""
    if re.fullmatch(r"[A-Za-z0-9 .+#\-]+", term):
        return re.search(rf"(?<![A-Za-z]){re.escape(term)}(?![A-Za-z])", text, re.IGNORECASE) is not None
    return _norm(term) in _norm(text)


def keyword_in_text(keyword: str, text: str) -> bool:
    return any(_term_in(t, text) for t in keyword_terms(keyword))


def find_keyword_sentence(keyword: str, sentences: list[str]) -> str | None:
    """키워드(동의어 포함)가 처음 나오는 원문 문장."""
    terms = keyword_terms(keyword)
    return next((s for s in sentences if any(_term_in(t, s) for t in terms)), None)


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# 후처리: 판정 검증 · 첨삭 적용 · 카드 · 정렬
# ---------------------------------------------------------------------------
_KIND_ORDER = {RequirementKind.REQUIRED: 0, RequirementKind.DUTY: 1, RequirementKind.PREFERRED: 2, RequirementKind.TALENT: 3}
_VERDICT_ORDER = {Verdict.MISSING: 0, Verdict.NEEDS_WORK: 1, Verdict.MET: 2}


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
            if idx is not None:
                quote = sentences[idx]  # 원문 그대로 돌려줌
            else:
                logger.warning("원문에 없는 인용 무시 (%s): %s", kw, c.quote[:40])
        keyword_sentence = find_keyword_sentence(kw, sentences)
        mentioned = keyword_sentence is not None or quote is not None

        # 서버 검증: 근거 문장도 키워드도 없는데 충족/보완이면 → 누락,
        #            원문에 키워드가 있는데 누락이면 → 보완 필요 (동의어 처리)
        if verdict != Verdict.MISSING and not mentioned:
            verdict = Verdict.MISSING
        elif verdict == Verdict.MISSING and mentioned:
            verdict = Verdict.NEEDS_WORK
        if verdict == Verdict.MET and quote is None:
            verdict = Verdict.NEEDS_WORK

        if verdict == Verdict.NEEDS_WORK and quote is None:
            quote = keyword_sentence  # 동의어로 찾은 문장을 근거로 보여줌

        parts = list(dict.fromkeys(c.missing_parts)) if c else []
        if verdict == Verdict.MET:
            parts = []
        elif verdict == Verdict.MISSING:
            parts = [MissingPart.WHERE, MissingPart.HOW, MissingPart.RESULT]
        elif not parts:  # 보완 필요인데 빠진 항목이 비어 있으면 → 행동·결과 보완으로 봄
            parts = [MissingPart.HOW, MissingPart.RESULT]

        feedback = _clip(c.feedback, FEEDBACK_MAX) if c and c.feedback.strip() else ""
        if verdict == Verdict.MET:
            feedback = ""
        elif verdict == Verdict.NEEDS_WORK and (not feedback or (c and c.verdict == Verdict.MISSING)):
            feedback = DEFAULT_NEEDS_FEEDBACK
        elif verdict == Verdict.MISSING and not feedback:
            feedback = "관련 경험이 있다면 경험 공간에 추가하세요"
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
    results.sort(key=lambda r: (_VERDICT_ORDER[r.verdict] == 2, _KIND_ORDER[r.kind], _VERDICT_ORDER[r.verdict]))
    return results


def build_suggestions(
    edits: list[_LLMEdit], sentences: list[str], experiences: list[Experience]
) -> tuple[list[Suggestion], dict[int, Suggestion], dict[int, list[Suggestion]]]:
    """첨삭을 원문 문장에 맞춰 검증합니다. 원문에 없는 문장을 고치라는 첨삭은 버립니다."""
    sources = {e.id: e.source for e in experiences}
    suggestions: list[Suggestion] = []
    replace_at: dict[int, Suggestion] = {}  # 문장 번호 → 바꾸기/삭제
    insert_after: dict[int, list[Suggestion]] = {}  # 문장 번호 → 그 뒤에 추가

    for e in edits:
        if len(suggestions) >= MAX_EDITS:
            break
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
        common = dict(
            reason_type=e.reason_type,
            title=_clip(e.title, TITLE_MAX),
            keyword=e.keyword.strip() or None,
            evidence_id=evidence_id,
            evidence_source=evidence_source,
        )
        if e.before.strip():
            idx = find_sentence(e.before, sentences)
            if idx is None or idx in replace_at:
                logger.warning("원문에 없는 문장 첨삭 무시: %s", e.before[:40])
                continue
            s = Suggestion(
                change_type="REPLACE" if after else "DELETE", before_text=sentences[idx], after_text=after, **common
            )
            replace_at[idx] = s
        elif after:
            idx = find_sentence(e.insert_after, sentences) if e.insert_after.strip() else len(sentences) - 1
            if idx is None:
                idx = len(sentences) - 1
            s = Suggestion(change_type="ADD", before_text=None, after_text=after, **common)
            insert_after.setdefault(idx, []).append(s)
        else:
            continue
        suggestions.append(s)
    return suggestions, replace_at, insert_after


def apply_suggestions(
    sentences: list[str], replace_at: dict[int, Suggestion], insert_after: dict[int, list[Suggestion]]
) -> tuple[str, list[Segment]]:
    segments: list[Segment] = []
    revised: list[str] = []

    def push(seg_type: Literal["keep", "delete", "add"], text: str) -> None:
        if segments and segments[-1].type == seg_type == "keep":
            segments[-1].text += " " + text
        else:
            segments.append(Segment(type=seg_type, text=text))

    for i, s in enumerate(sentences):
        if i in replace_at:
            push("delete", s)
            if replace_at[i].after_text:
                push("add", replace_at[i].after_text)
                revised.append(replace_at[i].after_text)
        else:
            push("keep", s)
            revised.append(s)
        for add in insert_after.get(i, []):
            push("add", add.after_text or "")
            revised.append(add.after_text or "")
    return " ".join(revised), segments


def build_cards(suggestions: list[Suggestion], results: list[RequirementResult]) -> list[ReasonCard]:
    """'왜 이렇게 고쳤나요' 카드: 첨삭 카드 + 필수·담당 업무 누락 카드. 최대 MAX_EDITS + 1 장."""
    cards = [
        ReasonCard(
            type=s.reason_type,
            title=s.title,
            note=f"근거: {s.evidence_source}" if s.evidence_source else "근거: 지원자 원문",
        )
        for s in suggestions
    ]
    for r in results:
        if len(cards) > MAX_EDITS:
            break
        if r.verdict == Verdict.MISSING and r.kind in (RequirementKind.REQUIRED, RequirementKind.DUTY):
            cards.append(
                ReasonCard(
                    type=ReasonType.MISSING,
                    title=f"'{_clip(r.keyword, CARD_KEYWORD_MAX)}' 요건은 자료에서 찾지 못했어요",
                    note=MISSING_CARD_NOTE,
                )
            )
    return cards


def build_coverage(results: list[RequirementResult]) -> dict[str, Coverage]:
    coverage: dict[str, Coverage] = {}
    for kind in RequirementKind:
        items = [r for r in results if r.kind == kind]
        if items:
            coverage[kind.value] = Coverage(
                total=len(items), mentioned=sum(r.verdict != Verdict.MISSING for r in items)
            )
    return coverage


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------
async def review_question(q: QuestionInput, posting: JobPosting, experiences: list[Experience]) -> QuestionFeedback:
    """문항 1개를 판정·첨삭합니다. ('첨삭 반영하고 재분석' 시 문항 1개만 보내도 됩니다)"""
    sentences = split_sentences(q.answer)
    llm = await _call_gemini(build_user_prompt(q, posting, experiences))

    results = build_requirement_results(posting, llm.checks, q.answer, sentences)
    suggestions, replace_at, insert_after = build_suggestions(llm.edits, sentences, experiences)
    revised, segments = apply_suggestions(sentences, replace_at, insert_after)

    return QuestionFeedback(
        id=q.id,
        question=q.question,
        original_answer=q.answer,
        revised_answer=revised,
        segments=segments,
        suggestions=suggestions,
        cards=build_cards(suggestions, results),
        requirements=results,
        coverage=build_coverage(results),
        original_char_count=len(q.answer),
        char_count=len(revised),
        char_limit=q.char_limit,
        over_limit=bool(q.char_limit and len(revised) > q.char_limit),
    )


async def generate_feedback(req: FeedbackRequest) -> FeedbackResponse:
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_QUESTIONS)

    async def run(q: QuestionInput) -> QuestionFeedback:
        async with semaphore:
            return await review_question(q, req.posting, req.experiences)

    return FeedbackResponse(results=list(await asyncio.gather(*(run(q) for q in req.questions))))
