"""사업자등록증 OCR API 엔드포인트 (Spring -> AI 서버)."""

import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from feedback.Controller import verify_internal_key
from feedback.Service import FeedbackServiceError
from ocr.Service import (
    ALLOWED_MIME_TYPES,
    MAX_BYTES,
    BusinessRegistrationOcr,
    OcrServiceError,
    read_business_registration,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ocr",
    tags=["ocr"],
    dependencies=[Depends(verify_internal_key)],
)


@router.post("/business-registration", response_model=BusinessRegistrationOcr)
async def business_registration(
    request: Request,
    content_type: str = Header(..., description="application/pdf · image/jpeg · image/png"),
) -> BusinessRegistrationOcr:
    """사업자등록증 파일을 읽어 회사명 · 사업자등록번호 · 대표자명 · 개업일자를 돌려줍니다.

    - 요청 본문: 파일 내용 그대로 (multipart 아님), Content-Type은 파일 형식
    - 못 읽은 항목, 사업자등록증이 아닌 파일은 null
    """
    mime_type = content_type.split(";")[0].strip().lower()
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "PDF · JPG · PNG 파일만 읽을 수 있습니다.")

    data = await request.body()
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "파일이 비어 있습니다.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "10MB 이하 파일만 읽을 수 있습니다.")

    try:
        return await read_business_registration(data, mime_type)
    except (OcrServiceError, FeedbackServiceError) as e:  # FeedbackServiceError: GEMINI_API_KEY 없음
        logger.error("사업자등록증 OCR 실패: %s", e)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "사업자등록증을 읽지 못했습니다.") from e
