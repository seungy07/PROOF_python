"""사업자등록증 OCR — Gemini가 등록증 파일(PDF · 이미지)을 읽어 기업 가입 칸에 채울 값을 돌려준다.

읽은 값은 화면에 채워 보여 주기만 한다. 사용자가 확인 · 수정한 뒤 국세청 진위확인을 따로 거친다.
"""

import re
from datetime import date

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
