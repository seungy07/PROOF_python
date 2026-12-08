"""자기소개서 첨삭 API 엔드포인트."""

import json
import logging
import secrets
from pathlib import Path

from fastapi import APIRouter, Body, Depends, Header, HTTPException, status

from feedback.Service import (
    FeedbackRequest,
    FeedbackResponse,
    FeedbackServiceError,
    generate_feedback,
    get_settings,
)

logger = logging.getLogger(__name__)

# /docs 의 "Try it out" 예시: eval/samples/feedback/*.json 을 모두 불러옵니다
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "eval" / "samples" / "feedback"


def _load_examples() -> dict:
    examples = {}
    for path in sorted(SAMPLE_DIR.glob("*.json")):
        try:
            examples[path.stem] = {"summary": path.stem, "value": json.loads(path.read_text(encoding="utf-8"))}
        except ValueError:
            logger.warning("샘플 JSON 을 읽지 못했습니다: %s", path)
    return examples


def verify_internal_key(x_internal_key: str | None = Header(default=None)) -> None:
    """Spring -> AI 서버 내부 호출 검증 (추후 core/security.py 로 이동 예정).

    INTERNAL_API_KEY 가 비어 있으면 로컬 개발용으로 검사를 건너뜁니다.
    """
    expected = get_settings().internal_api_key
    if not expected:
        return
    if not x_internal_key or not secrets.compare_digest(x_internal_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="유효하지 않은 내부 키입니다.")


router = APIRouter(
    prefix="/feedback",
    tags=["feedback"],
    dependencies=[Depends(verify_internal_key)],
)


@router.post("", response_model=FeedbackResponse)
async def create_feedback(
    req: FeedbackRequest = Body(openapi_examples=_load_examples()),
) -> FeedbackResponse:
    """문항별 자기소개서 첨삭 결과를 반환합니다.

    - 처음 분석: 모든 문항을 보냅니다.
    - '첨삭 반영하고 재분석': 해당 문항 1개만 (answer 에 반영된 답변을 넣어) 다시 보내면 됩니다.
    """
    try:
        return await generate_feedback(req)
    except FeedbackServiceError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e)) from e
