from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from embedding.service import Service

router = APIRouter(prefix="/embedding", tags=["embedding"])


class DocumentRequest(BaseModel):
    version_id: int
    s3_key: str  # S3 연동 전이라 지금은 로컬 파일 경로


class PostingRequest(BaseModel):
    posting_id: int
    s3_key: str | None = None  # 공고 파일이 있을 때만 (S3 연동 전이라 지금은 로컬 경로). 없으면 description 사용


class SearchRequest(BaseModel):
    query: str
    version_ids: list[int]  # 사용자가 고른 자료 버전
    limit: int = 3


# 1) 사용자 자료 -> 청크 임베딩 저장
@router.post("/documents")
def ingest_document(req: DocumentRequest) -> dict:
    return Service.ingest_doc(req.s3_key, req.version_id)


# 2) 공고 -> 요건 추출·임베딩 저장 (자바가 버전을 올린 뒤 호출)
@router.post("/postings")
def ingest_posting(req: PostingRequest) -> dict:
    try:
        return Service.ingest_posting(req.s3_key, req.posting_id)
    except Service.VersionConflict as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Service.PostingTextMissing as e:
        raise HTTPException(status_code=400, detail=str(e))


# 3) 질문 -> 고른 자료 버전 안에서 유사 청크 검색
@router.post("/search")
def search(req: SearchRequest) -> list[dict]:
    return Service.search_chunks(req.query, req.version_ids, req.limit)
