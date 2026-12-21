from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.gemini import GeminiError
from embedding.service import Service

router = APIRouter(prefix="/embedding", tags=["embedding"])


class DocumentRequest(BaseModel):
    version_id: int
    s3_key: str


class PostingRequest(BaseModel):
    posting_id: int
    s3_key: str | None = None
    posting_version: int | None = Field(default=None, gt=0)


class SearchRequest(BaseModel):
    query: str
    version_ids: list[int]
    limit: int = 3


# 사용자 자료를 청킹하고 임베딩을 저장한다.
@router.post("/documents")
def ingest_document(req: DocumentRequest) -> dict:
    return Service.ingest_doc(req.s3_key, req.version_id)


# 게시된 공고를 분석하고 해당 버전에 결과를 저장한다.
@router.post("/postings")
def ingest_posting(req: PostingRequest) -> dict:
    try:
        return Service.ingest_posting(
            path=req.s3_key,
            posting_id=req.posting_id,
            posting_version=req.posting_version,
        )
    except Service.VersionConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Service.PostingTextMissing as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except (GeminiError, Service.RequirementsMissing) as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


# 사용자가 선택한 자료 버전 안에서 유사 문단을 찾는다.
# @router.post("/search")
# def search(req: SearchRequest) -> list[dict]:
#     return Service.search_chunks(req.query, req.version_ids, req.limit)