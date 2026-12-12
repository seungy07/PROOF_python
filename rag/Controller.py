from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from rag import Service

router = APIRouter(prefix="/rag", tags=["rag"])


class RecommendationRequest(BaseModel):
    version_ids: list[int]  # 사용자가 고른 자료 버전 (이력서·포트폴리오는 하나씩, 깃은 여러 개)


# 1) 사용자 자료 -> 가까운 공고 5개 -> 요건 충족률 계산 -> 매칭률 높은 순
@router.post("/recommendations")
def recommend(req: RecommendationRequest) -> dict:
    try:
        return Service.recommend_postings(req.version_ids)
    except Service.InvalidVersions as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Service.RecommendationFailed as e:
        raise HTTPException(status_code=502, detail=str(e))
