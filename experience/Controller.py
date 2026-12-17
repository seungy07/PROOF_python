"""경험 공간 API 엔드포인트 (Spring -> AI 서버)."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, PositiveInt

from core.gemini import GeminiError
from experience import Service

router = APIRouter(prefix="/experience", tags=["experience"])


class ExtractRequest(BaseModel):
    version_id: PositiveInt


class ExtractResponse(BaseModel):
    items: list[Service.ExperienceItem]


# 자료 버전 하나를 경험별로 나눠 돌려준다. 저장은 하지 않는다.
@router.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest) -> ExtractResponse:
    try:
        return ExtractResponse(items=Service.extract_experiences(req.version_id))
    except Service.TextMissing as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except GeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
