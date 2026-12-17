"""사업자등록증 · 채용공고 OCR — Gemini가 파일(PDF · 이미지)을 읽어 화면 칸에 채울 값을 돌려준다.

읽은 값은 화면에 채워 보여 주기만 한다. 사용자가 확인 · 수정한 뒤 저장하며, 사업자등록증은 국세청 진위확인을 따로 거친다.
"""

import re
from datetime import date, datetime
from typing import Literal

from google.genai import types
from pydantic import BaseModel

from core import gemini

# 받는 파일 형식 · 크기 (Spring 가입 화면과 같은 기준)
ALLOWED_MIME_TYPES = {"application/pdf", "image/jpeg", "image/png"}
MAX_BYTES = 10 * 1024 * 1024

OCR_TIMEOUT = 25  # 전체 제한 시간(초). Spring의 등록증 응답 대기 30초보다 짧아야 한다

# 진짜인지는 국세청 진위확인이 따로 하므로, 여기서는 사업자등록증 양식인지만 본다 (견본 · 사본도 읽음)
PROMPT = """첨부한 파일이 한국 사업자등록증 양식인지 보고(견본 · 사본 표시가 있어도 양식이 맞으면 사업자등록증으로 봅니다),
맞으면 아래 항목을 등록증에 적힌 그대로 읽어 주세요.
- companyName: 상호 (법인은 법인명)
- businessRegNo: 등록번호 (123-45-67890 형식)
- representativeName: 대표자 성명 (공동대표라 "홍길동 외 1명"처럼 적혀 있으면 첫 번째 이름만, 예: 홍길동)
- openDate: 개업연월일 (YYYY-MM-DD 형식)
사업자등록증이 아니면 isBusinessRegistration을 false로 하세요.
읽을 수 없거나 등록증에 없는 항목은 null로 두고, 절대 추측해서 채우지 마세요."""


class OcrServiceError(Exception):
    """Gemini 호출 실패 (Controller에서 502로 바꾼다)."""


class _LLMResult(BaseModel):
    """Gemini response_schema 용 (내부 전용)."""

    isBusinessRegistration: bool
    companyName: str | None = None
    businessRegNo: str | None = None
    representativeName: str | None = None
    openDate: str | None = None


class BusinessRegistrationOcr(BaseModel):
    """응답 (AI 서버 -> Spring). 못 읽은 항목은 null."""

    companyName: str | None = None
    businessRegNo: str | None = None  # 123-45-67890
    representativeName: str | None = None
    openDate: str | None = None  # YYYY-MM-DD


def _text(value: str | None, limit: int) -> str | None:
    value = (value or "").strip()
    return value[:limit] if value else None


# 공동대표 등록증의 "홍길동 외 1명" — 국세청 진위확인은 대표자 한 명의 이름만 받는다
_OTHER_REPRESENTATIVES = re.compile(r"\s*외\s*\d+\s*[명인]\s*$")


def _representative(value: str | None) -> str | None:
    """'홍길동 외 1명' → '홍길동'. Gemini가 그대로 옮겨 적어도 여기서 한 번 더 뺀다."""
    return _text(_OTHER_REPRESENTATIVES.sub("", (value or "").strip()), 50)


def _reg_no(value: str | None) -> str | None:
    """숫자 10자리만 123-45-67890 모양으로. 자릿수가 다르면 잘못 읽은 것으로 보고 버린다."""
    digits = re.sub(r"\D", "", value or "")
    if len(digits) != 10:
        return None
    return f"{digits[:3]}-{digits[3:5]}-{digits[5:]}"


def _open_date(value: str | None) -> str | None:
    """실제 있는 날짜이고 오늘 이전이면 YYYY-MM-DD, 아니면 버린다."""
    m = re.fullmatch(r"\s*(\d{4})\D+(\d{1,2})\D+(\d{1,2})\D*\s*", value or "")
    if not m:
        return None
    try:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    return d.isoformat() if d <= date.today() else None


def normalize(result: _LLMResult) -> BusinessRegistrationOcr:
    """Gemini가 읽은 값을 가입 칸 형식에 맞춘다. 사업자등록증이 아니면 모두 null."""
    if not result.isBusinessRegistration:
        return BusinessRegistrationOcr()
    return BusinessRegistrationOcr(
        companyName=_text(result.companyName, 100),
        businessRegNo=_reg_no(result.businessRegNo),
        representativeName=_representative(result.representativeName),
        openDate=_open_date(result.openDate),
    )


async def read_business_registration(data: bytes, mime_type: str) -> BusinessRegistrationOcr:
    """등록증 파일을 Gemini로 읽는다.

    가입 화면에서 사용자가 기다리고 있으므로 모델마다 한 번만 시도하고, 일시 오류면 다음 모델로 넘어간다.
    """
    contents = [types.Part.from_bytes(data=data, mime_type=mime_type), PROMPT]
    try:
        result = await gemini.generate_parsed(contents, schema=_LLMResult, attempts=1, timeout=OCR_TIMEOUT)
    except gemini.GeminiError as e:
        raise OcrServiceError(str(e)) from e
    return normalize(result)


# ---------------------------------------------------------------------------
# 채용공고 파일 → 공고 등록 칸
# ---------------------------------------------------------------------------
# 공고 등록 화면의 선택지와 같은 값 (PROOF_front Company.jsx CAREER_LEVELS · EMPLOYMENT_TYPES)
CareerLevel = Literal["신입", "경력", "신입·경력", "무관"]
EmploymentType = Literal["정규직", "계약직", "인턴", "파견직"]

POSTING_PROMPT = """첨부한 파일이 채용공고인지 보고, 맞으면 공고 등록 화면에 채울 값을 읽어 주세요.
- title: 공고 제목 (예: 백엔드 개발자 신입 채용)
- jobCategory: 모집 직무를 짧게 (예: 백엔드, 프론트엔드, 데이터 엔지니어)
- careerLevel: 신입 · 경력 · 신입·경력 · 무관 중 하나 (신입과 경력을 모두 받으면 신입·경력)
- employmentType: 정규직 · 계약직 · 인턴 · 파견직 중 하나
- location: 근무지 (예: 서울 성수)
- closeAt: 마감 일시 (YYYY-MM-DDTHH:MM 형식, 시각이 없으면 YYYY-MM-DD). 상시 채용 · 채용 시 마감이면 null
- sourceUrl: 공고에 적힌 지원 · 접수 링크 (http로 시작하는 주소만)
- keywords: 공고에 나온 핵심 기술 키워드 목록 (예: Spring Boot, JPA, Docker), 최대 15개
- description: 공고에 적힌 글자를 빠짐없이 원문 그대로 옮겨 적은 본문. 요약하거나 고치지 말고, 문단과 항목은 빈 줄로 구분하세요.
채용공고가 아니면 isJobPosting을 false로 하세요.
공고에 없거나 읽을 수 없는 항목은 null(목록은 빈 목록)로 두고, 절대 추측해서 채우지 마세요."""


class _PostingLLMResult(BaseModel):
    """Gemini response_schema 용 (내부 전용)."""

    isJobPosting: bool
    title: str | None = None
    jobCategory: str | None = None
    careerLevel: CareerLevel | None = None
    employmentType: EmploymentType | None = None
    location: str | None = None
    closeAt: str | None = None
    sourceUrl: str | None = None
    keywords: list[str] = []
    description: str | None = None


class PostingExtraction(BaseModel):
    """응답 (AI 서버 -> Spring). 공고 등록 칸 이름 · 길이 제한과 같다. 못 읽은 항목은 null."""

    title: str | None = None  # 200자
    jobCategory: str | None = None  # 50자
    careerLevel: CareerLevel | None = None
    employmentType: EmploymentType | None = None
    location: str | None = None  # 100자
    closeAt: str | None = None  # YYYY-MM-DDTHH:MM:SS
    sourceUrl: str | None = None  # 500자
    keywords: str | None = None  # 쉼표로 이은 문자열, 500자
    description: str | None = None


_CLOSE_AT = re.compile(r"\s*(\d{4})\D+(\d{1,2})\D+(\d{1,2})(?:\D+(\d{1,2})\D+(\d{1,2}))?\D*\s*")


def _close_at(value: str | None) -> str | None:
    """마감 일시를 datetime-local 칸 형식으로. 시각이 없으면 그날 23:59:59로 본다."""
    m = _CLOSE_AT.fullmatch(value or "")
    if not m:
        return None
    try:
        hour, minute, second = (int(m.group(4)), int(m.group(5)), 0) if m.group(4) else (23, 59, 59)
        d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), hour, minute, second)
    except ValueError:
        return None
    return d.isoformat()


def _url(value: str | None) -> str | None:
    value = (value or "").strip()
    return value if re.fullmatch(r"https?://\S+", value) and len(value) <= 500 else None


def _keywords(values: list[str]) -> str | None:
    """중복 · 빈 값을 빼고 쉼표로 잇는다. 500자를 넘기는 키워드부터는 버린다."""
    joined = ""
    for keyword in dict.fromkeys(v.strip().replace(",", " ") for v in values if v and v.strip()):
        candidate = f"{joined}, {keyword}" if joined else keyword
        if len(candidate) > 500:
            break
        joined = candidate
    return joined or None


def normalize_posting(result: _PostingLLMResult) -> PostingExtraction:
    """Gemini가 읽은 값을 공고 등록 칸 형식에 맞춘다. 채용공고가 아니면 모두 null."""
    if not result.isJobPosting:
        return PostingExtraction()
    return PostingExtraction(
        title=_text(result.title, 200),
        jobCategory=_text(result.jobCategory, 50),
        careerLevel=result.careerLevel,
        employmentType=result.employmentType,
        location=_text(result.location, 100),
        closeAt=_close_at(result.closeAt),
        sourceUrl=_url(result.sourceUrl),
        keywords=_keywords(result.keywords),
        description=(result.description or "").strip() or None,
    )


async def read_posting(data: bytes, mime_type: str) -> PostingExtraction:
    """채용공고 파일(PDF · 이미지)을 Gemini로 한 번 읽어 칸별 값과 본문 원문을 돌려준다."""
    contents = [types.Part.from_bytes(data=data, mime_type=mime_type), POSTING_PROMPT]
    try:
        result = await gemini.generate_parsed(contents, schema=_PostingLLMResult, attempts=1)
    except gemini.GeminiError as e:
        raise OcrServiceError(str(e)) from e
    return normalize_posting(result)
