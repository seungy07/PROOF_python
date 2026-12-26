from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, PositiveInt

from rag import Service

router = APIRouter(prefix="/rag", tags=["rag"])


class RecommendationRequest(BaseModel):
    version_ids: list[int]
    exclude_posting_ids: list[int] = []


class PostingMatchRequest(BaseModel):
    user_id: PositiveInt
    posting_id: PositiveInt
    posting_version: PositiveInt
    version_ids: list[PositiveInt] = Field(min_length=1)


# 자료를 기준으로 추천 공고와 공고별 매칭률을 반환한다.
@router.post("/recommendations")
def recommend(req: RecommendationRequest) -> dict:                              #req = 매개변수, 딕셔너리로 반환
    try:
        return Service.recommend_postings(req.version_ids, req.exclude_posting_ids)                       #지정 함수 반환값을 반환
    except Service.InvalidVersions as error:
        raise HTTPException(status_code=400, detail=str(error)) from error       # 예외처리
    except Service.RecommendationFailed as error:
        raise HTTPException(status_code=502, detail=str(error)) from error       # 예외처리


# Spring이 지정한 공고 한 건을 선택한 자료와 비교한다.
@router.post("/posting-match")
def posting_match(req: PostingMatchRequest) -> dict:
    try:
        return Service.compare_posting(
            user_id=req.user_id,
            posting_id=req.posting_id,
            posting_version=req.posting_version,
            version_ids=req.version_ids,
        )
    except Service.InvalidVersions as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Service.PostingUnavailable as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Service.PostingMatchConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Service.RecommendationFailed as error:
        raise HTTPException(status_code=502, detail=str(error)) from error