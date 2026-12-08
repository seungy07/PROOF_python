"""자기소개서 첨삭 서비스 — Gemini 호출, 문장 단위 diff, 요건 반영 계산.

화면 구성(문항 탭 / 첨삭 보기 / 왜 이렇게 고쳤나요 / 이 문항의 요건 반영)에 맞춰
문항별 결과를 만듭니다. 실행은 프로젝트 루트의 AppStart.py 에서 합니다. (POST /feedback)

설계 원칙
- LLM 에게는 '고친 답변 + 고친 이유 + 반영된 키워드'만 받고,
  삭제/추가 구간(diff)과 요건 반영 수, 글자 수는 서버가 직접 계산합니다. (LLM 계산 오류 방지)
- 원문과 경험 공간(experiences)에 없는 사실은 쓰지 않습니다. 근거 id 는 서버가 다시 검증합니다.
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
# 기본 모델이 과부하(503)일 때 순서대로 시도할 모델
DEFAULT_FALLBACK_MODELS = "gemini-3.1-flash-lite,gemini-3.5-flash"
# 재시도할 HTTP 상태 코드: 과부하·요청 한도·일시적 서버 오류
RETRYABLE_CODES = {429, 500, 503, 504}
MAX_ATTEMPTS_PER_MODEL = 3
# 문항을 동시에 몇 개까지 Gemini 에 보낼지 (무료 키 요청 한도 고려)
MAX_CONCURRENT_QUESTIONS = 3
# 원문 자체를 근거로 쓸 때의 id
ANSWER_EVIDENCE_ID = "answer"

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 설정 (.env) — 추후 core/config.py 로 옮길 예정
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """프로젝트 루트의 .env 에서 값을 읽습니다."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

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
class JobPosting(BaseModel):
    company: str | None = Field(default=None, description="지원 회사명")
    job_title: str | None = Field(default=None, description="지원 직무 (예: 신입 백엔드 개발자)")
    required: list[str] = Field(default_factory=list, description="공고 자격요건(필수 요건) 키워드")
    preferred: list[str] = Field(default_factory=list, description="공고 우대사항 키워드")
    talent_keywords: list[str] = Field(default_factory=list, description="회사 인재상 키워드")


class Experience(BaseModel):
    """경험 공간에 저장된 기록 1건. 첨삭은 여기와 원문에 있는 사실만 근거로 씁니다."""

    id: str = Field(..., description="기록 id (예: exp-12)")
    source: str = Field(..., description="화면에 보여줄 출처 (예: GitHub › q-flow › 문제 해결 · PR #41)")
    content: str = Field(..., description="기록 내용 (추출된 텍스트)")


class QuestionInput(BaseModel):
    id: str = Field(..., description="문항 id (예: q1)")
    question: str = Field(..., min_length=1, description="자기소개서 문항")
    answer: str = Field(..., min_length=1, max_length=5000, description="지원자 답변")
    char_limit: int | None = Field(default=None, gt=0, description="글자 수 제한 (공백 포함)")


class FeedbackRequest(BaseModel):
    posting: JobPosting
    questions: list[QuestionInput] = Field(..., min_length=1, max_length=10)
    experiences: list[Experience] = Field(default_factory=list, description="경험 공간 기록")


# ---------------------------------------------------------------------------
# 응답 스키마 (AI 서버 -> Spring -> 화면)
# ---------------------------------------------------------------------------
class ReasonType(str, Enum):
    SUPPLEMENT = "supplement"  # 보완: 요건 설명이 부족해 근거로 보강
    TALENT = "talent"  # 인재상: 인재상 키워드에 맞춰 수정
    MISSING = "missing"  # 누락: 요건은 있는데 근거 자료가 없음 (지어내지 않음)
    EXPRESSION = "expression"  # 표현: 맞춤법·중복·두괄식 등 문장 다듬기


class Segment(BaseModel):
    """첨삭 보기 한 줄. delete=빨간 취소선, add=초록 추가, keep=그대로."""

    type: Literal["keep", "delete", "add"]
    text: str


class Reason(BaseModel):
    """'왜 이렇게 고쳤나요' 카드 1장."""

    type: ReasonType
    title: str
    description: str
    evidence_id: str | None = None
    evidence_source: str | None = None  # 서버가 experiences 에서 찾아 채움


class Coverage(BaseModel):
    """'이 문항의 요건 반영' 한 줄 (예: 필수 요건 4개 중 3개)."""

    total: int
    matched: list[str]
    missing: list[str]


class QuestionFeedback(BaseModel):
    id: str
    question: str
    original_answer: str
    revised_answer: str
    segments: list[Segment]
    reasons: list[Reason]
    required: Coverage
    preferred: Coverage
    talent: Coverage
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
class _LLMReason(BaseModel):
    type: ReasonType
    title: str = Field(description="카드 제목 한 줄 (예: 필수 요건 '운영 중 문제 해결' 설명이 부족했어요)")
    description: str = Field(description="무엇을 어떻게 고쳤는지 한두 문장")
    evidence_id: str = Field(description="근거 기록 id. 원문이 근거면 'answer', 근거가 없으면 빈 문자열")


class _LLMResult(BaseModel):
    revised_answer: str = Field(description="첨삭한 답변 전문")
    reasons: list[_LLMReason]
    matched_required: list[str] = Field(description="고친 답변에 드러난 필수 요건 (주어진 문자열 그대로)")
    matched_preferred: list[str] = Field(description="고친 답변에 드러난 우대사항 (주어진 문자열 그대로)")
    matched_talent: list[str] = Field(description="고친 답변에 드러난 인재상 키워드 (주어진 문자열 그대로)")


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
    """기본 모델 + 대체 모델 목록 (중복 제거, 순서 유지)."""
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
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=_LLMResult,
    )

    response = None
    last_error: errors.APIError | None = None
    for model in get_model_candidates():
        for attempt in range(1, MAX_ATTEMPTS_PER_MODEL + 1):
            try:
                response = await client.aio.models.generate_content(
                    model=model, contents=contents, config=config
                )
                break
            except errors.APIError as e:
                last_error = e
                if e.code not in RETRYABLE_CODES:
                    # 400(요청 오류)·401/403(키 오류)·404(모델명 오류)는 재시도해도 같으므로 바로 실패
                    raise FeedbackServiceError(f"Gemini API 호출 실패 ({e.code}, {model}): {e.message}") from e
                logger.warning("Gemini %s 일시 오류 %s (%d/%d)", model, e.code, attempt, MAX_ATTEMPTS_PER_MODEL)
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    await asyncio.sleep(2**attempt)  # 2초, 4초 대기 후 재시도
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
def _bullet(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- (없음)"


def build_user_prompt(q: QuestionInput, posting: JobPosting, experiences: list[Experience]) -> str:
    exp_text = (
        "\n\n".join(f"[{e.id}] ({e.source})\n{e.content}" for e in experiences)
        if experiences
        else "(등록된 경험 기록 없음 — 원문에 있는 사실만 사용하세요)"
    )
    limit = f"{q.char_limit}자 이내 (공백 포함)" if q.char_limit else "제한 없음 (원문 분량 ±10%)"
    return "\n\n".join(
        [
            f"[지원 회사] {posting.company or '미기재'}",
            f"[지원 직무] {posting.job_title or '미기재'}",
            f"[필수 요건]\n{_bullet(posting.required)}",
            f"[우대사항]\n{_bullet(posting.preferred)}",
            f"[인재상 키워드]\n{_bullet(posting.talent_keywords)}",
            f"[경험 공간 기록]\n{exp_text}",
            f"[자기소개서 문항]\n{q.question}",
            f"[글자 수 제한] {limit}",
            f"[지원자 답변] ({len(q.answer)}자)\n{q.answer}",
        ]
    )


# ---------------------------------------------------------------------------
# 후처리: diff · 근거 검증 · 요건 반영 계산
# ---------------------------------------------------------------------------
_SENTENCE_RE = re.compile(r"[^\n.!?]*[.!?]+[\"'”’)]*|[^\n.!?]+")


def split_sentences(text: str) -> list[str]:
    """문장 단위로 자릅니다. (마침표·물음표·느낌표·줄바꿈 기준, 공백 제거)"""
    return [s.strip() for s in _SENTENCE_RE.findall(text) if s.strip()]


def build_segments(original: str, revised: str) -> list[Segment]:
    """원문과 첨삭본을 문장 단위로 비교해 keep / delete / add 구간을 만듭니다."""
    a, b = split_sentences(original), split_sentences(revised)
    segments: list[Segment] = []

    def push(seg_type: Literal["keep", "delete", "add"], sentences: list[str]) -> None:
        if not sentences:
            return
        text = " ".join(sentences)
        if segments and segments[-1].type == seg_type:
            segments[-1].text += " " + text
        else:
            segments.append(Segment(type=seg_type, text=text))

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag == "equal":
            push("keep", a[i1:i2])
        else:  # replace / delete / insert
            push("delete", a[i1:i2])
            push("add", b[j1:j2])
    return segments


def _normalize(s: str) -> str:
    return re.sub(r"[\s·/()\-_]", "", s).lower()


def build_coverage(keywords: list[str], llm_matched: list[str]) -> Coverage:
    """LLM 이 고른 키워드를 공고 키워드 목록과 대조해 실제로 있는 것만 인정합니다."""
    picked = {_normalize(m) for m in llm_matched}
    matched = [
        k for k in keywords
        if _normalize(k) in picked or any(p and (p in _normalize(k) or _normalize(k) in p) for p in picked)
    ]
    return Coverage(total=len(keywords), matched=matched, missing=[k for k in keywords if k not in matched])


def build_reasons(llm_reasons: list[_LLMReason], experiences: list[Experience]) -> list[Reason]:
    sources = {e.id: e.source for e in experiences}
    reasons: list[Reason] = []
    for r in llm_reasons:
        evidence_id = r.evidence_id.strip() or None
        evidence_source: str | None = None
        if evidence_id == ANSWER_EVIDENCE_ID:
            evidence_source = "지원자 원문"
        elif evidence_id in sources:
            evidence_source = sources[evidence_id]
        elif evidence_id is not None:
            # 경험 공간에 없는 id → 지어낸 근거로 보고 근거 표시를 지움
            logger.warning("존재하지 않는 근거 id 무시: %s", evidence_id)
            evidence_id = None
        reasons.append(
            Reason(
                type=r.type,
                title=r.title,
                description=r.description,
                evidence_id=evidence_id,
                evidence_source=evidence_source,
            )
        )
    return reasons


# ---------------------------------------------------------------------------
# 진입점
# ---------------------------------------------------------------------------
async def review_question(
    q: QuestionInput, posting: JobPosting, experiences: list[Experience]
) -> QuestionFeedback:
    """문항 1개를 첨삭합니다. ('첨삭 반영하고 재분석' 시 문항 1개만 보내도 됩니다)"""
    llm = await _call_gemini(build_user_prompt(q, posting, experiences))
    revised = llm.revised_answer.strip() or q.answer

    return QuestionFeedback(
        id=q.id,
        question=q.question,
        original_answer=q.answer,
        revised_answer=revised,
        segments=build_segments(q.answer, revised),
        reasons=build_reasons(llm.reasons, experiences),
        required=build_coverage(posting.required, llm.matched_required),
        preferred=build_coverage(posting.preferred, llm.matched_preferred),
        talent=build_coverage(posting.talent_keywords, llm.matched_talent),
        original_char_count=len(q.answer),
        char_count=len(revised),
        char_limit=q.char_limit,
        over_limit=bool(q.char_limit and len(revised) > q.char_limit),
    )


async def generate_feedback(req: FeedbackRequest) -> FeedbackResponse:
    """모든 문항을 동시에(최대 MAX_CONCURRENT_QUESTIONS 개씩) 첨삭합니다."""
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_QUESTIONS)

    async def run(q: QuestionInput) -> QuestionFeedback:
        async with semaphore:
            return await review_question(q, req.posting, req.experiences)

    results = await asyncio.gather(*(run(q) for q in req.questions))
    return FeedbackResponse(results=list(results))
