from fastapi import APIRouter
from pydantic import BaseModel

from embedding.service import Service

router = APIRouter(prefix="/embedding", tags=["embedding"])


class IngestRequest(BaseModel):
    file_path: str  # 지금은 로컬 파일 경로 (S3 연동 전)
    version_id: int


class SearchRequest(BaseModel):
    query: str
    limit: int = 3


# 1) 원문 -> 벡터 저장
@router.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    return Service.ingest_doc(req.file_path, req.version_id)


# 2) 질문 -> 유사 청크 검색
@router.post("/search")
def search(req: SearchRequest) -> list[dict]:
    return Service.search_chunks(req.query, req.limit)
