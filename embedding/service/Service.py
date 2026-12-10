

import mimetypes
import os
from typing import Literal

import numpy as np
import psycopg
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg import register_vector
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_ID = "google/embeddinggemma-300m"
GEMINI_MODEL = "gemini-3.5-flash-lite"  # 이미지 텍스트 추출 + 공고 요건 추출
MAX_TOKENS = 2048  # EmbeddingGemma 최대 입력 토큰

client = genai.Client(api_key=GEMINI_API_KEY)

# 모델은 한 번만 로드 (CPU에서는 기본값 fp32 그대로 사용)
model = SentenceTransformer(MODEL_ID)

# 청크 길이는 임베딩 모델과 같은 토크나이저로 센다 (약 400토큰, 겹침 약 50)
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    model.tokenizer,
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""],
    keep_separator="end",
)


class Requirement(BaseModel):
    kind: Literal["REQUIRED", "PREFERRED", "DUTY", "TALENT"]  # 필수 / 우대 / 담당 업무 / 인재상
    content: str  # 요건 문장
    keyword: str  # 정규화 키워드 (예: 테스트 코드)
    source_text: str  # 요건이 나온 공고 본문 문장



# [A] 모듈 함수


# 1. 파일 받기: 로컬 파일 -> 전체 텍스트 (문자열 하나)
#    S3 연동 전이라 s3_key 자리에 로컬 경로를 받는다. S3를 붙일 때는 read_file만 바꾸면 된다

def read_file(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def load_text(path: str) -> str:
    data = read_file(path)

    # 깃 README는 텍스트 그대로
    if path.lower().endswith(".md"):
        return data.decode("utf-8")

    if path.lower().endswith(".pdf"):
        # 텍스트 블록(≈문단) 사이에 빈 줄을 넣어 문단 경계를 남긴다
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return "\n\n".join(b[4] for page in doc for b in page.get_text("blocks"))

    # 이미지(공고 이미지 등)는 Gemini로 텍스트 추출
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=data, mime_type=mime_type),
            "이미지 속 텍스트를 빠짐없이 그대로 옮겨 적어 줘. 문단은 빈 줄로 구분해 줘.",
        ],
    )
    return resp.text or ""


# 2. 청킹: 문단 -> 줄 -> 문장 순으로 나눠 약 400토큰 청크로

def split_chunks(text: str) -> list[str]:
    return splitter.split_text(text)



# 3. 토크나이즈 + 임베딩: 토큰화·풀링·정규화는 sentence-transformers가 처리

def get_embedding(chunks: list[str]):
    return model.encode_document(chunks, normalize_embeddings=True)


# 공고 대표 벡터: 요건을 이어 붙여 2048토큰 이하면 통째로, 넘으면 요건 벡터 평균을 정규화

def get_posting_vector(contents: list[str], req_vectors):
    if not contents:
        return None
    joined = "\n".join(contents)
    if len(model.tokenizer.tokenize(joined)) <= MAX_TOKENS:
        return model.encode_document(joined, normalize_embeddings=True)
    mean = np.mean(req_vectors, axis=0)
    return mean / np.linalg.norm(mean)



# 4. 요건 추출: 공고 텍스트 -> Gemini -> [필수/우대/담당 업무/인재상 요건]

def extract_requirements(text: str) -> list[Requirement]:
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            "아래 채용 공고에서 요건을 한 문장씩 뽑아 줘.\n"
            "- kind: 필수 자격은 REQUIRED, 우대 사항은 PREFERRED, 담당 업무는 DUTY, 인재상은 TALENT\n"
            "- content: 요건 문장 (예: 운영 중 발생한 문제를 해결한 경험)\n"
            "- keyword: 짧게 정규화한 키워드 (예: 테스트 코드, 문제 해결, 배포)\n"
            "- source_text: 그 요건이 나온 공고 본문 문장을 그대로\n\n" + text
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=list[Requirement],
        ),
    )
    return resp.parsed or []



# 5. 저장 (사용자 자료): 청크를 chunks에 INSERT만 한다
#    자료가 바뀌면 자바가 새 document_versions를 만들어 새 version_id로 호출한다
#    (evidences가 chunks를 참조하므로 기존 청크는 지우지 않는다)

def save_chunks(version_id: int, chunks: list[str], vectors, source_path: str | None) -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (version_id, chunk_index, content, source_path, embedding)"
                " VALUES (%s, %s, %s, %s, %s)",
                [(version_id, i, content, source_path, vectors[i]) for i, content in enumerate(chunks)],
            )



# 6. 저장 (공고): description·embedding UPDATE + 요건 INSERT를 한 트랜잭션으로
#    버전은 자바가 올린 뒤 호출하므로, 파이썬은 지금의 current_version으로 INSERT만 한다

class VersionConflict(Exception):
    """현재 공고 버전에 요건이 이미 있음 (분석 결과가 참조할 수 있어 덮어쓰지 않는다)"""


class PostingTextMissing(Exception):
    """s3_key도 없고 postings.description도 비어 있어 요건을 뽑을 본문이 없음"""


def load_description(posting_id: int) -> str:
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("SELECT description FROM postings WHERE id = %s", (posting_id,)).fetchone()
    if not row or not row[0]:
        raise PostingTextMissing(f"공고 {posting_id}의 본문(description)이 비어 있어요")
    return row[0]


def save_posting(posting_id: int, text: str, posting_vector, reqs: list[Requirement], req_vectors) -> int:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor() as cur:
            version = cur.execute(
                "SELECT current_version FROM postings WHERE id = %s FOR UPDATE", (posting_id,)
            ).fetchone()[0]
            if cur.execute(
                "SELECT 1 FROM requirements WHERE posting_id = %s AND posting_version = %s LIMIT 1",
                (posting_id, version),
            ).fetchone():
                raise VersionConflict(f"공고 {posting_id}의 버전 {version}에 요건이 이미 있어요")
            cur.execute(
                "UPDATE postings SET description = %s, embedding = %s WHERE id = %s",
                (text, posting_vector, posting_id),
            )
            cur.executemany(
                "INSERT INTO requirements"
                " (posting_id, posting_version, kind, content, keyword, source_text, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (posting_id, version, r.kind, r.content, r.keyword, r.source_text, req_vectors[i])
                    for i, r in enumerate(reqs)
                ],
            )
    return version



# [B] 컨트롤러 호출 함수


# 사용자 자료: 파일 받기 -> 청킹 -> 임베딩 -> chunks 저장

def ingest_doc(path: str, version_id: int) -> dict:
    chunks = split_chunks(load_text(path))
    if not chunks:
        return {"저장건수": 0}
    vectors = get_embedding(chunks)
    # 깃 자료는 README만 받으므로 출처도 README.md로 남긴다
    source_path = "README.md" if path.lower().endswith(".md") else None
    save_chunks(version_id, chunks, vectors, source_path)
    return {"저장건수": len(chunks)}



# 공고: 본문 받기 -> 요건 추출 -> 요건·공고 임베딩 -> 저장
#      파일(s3_key)이 있으면 파일에서 본문을 뽑고, 없으면 DB의 description을 쓴다 (텍스트 등록 공고)
#      (LLM 호출은 DB 트랜잭션 밖에서 먼저 한다)

def ingest_posting(path: str | None, posting_id: int) -> dict:
    text = load_text(path) if path else load_description(posting_id)
    reqs = extract_requirements(text)
    contents = [r.content for r in reqs]
    # 요건은 검색어로 쓰므로 질문용 프롬프트
    req_vectors = model.encode_query(contents, normalize_embeddings=True) if reqs else []
    # 인재상(TALENT)은 직무 구분에 도움이 안 되어 공고 대표 벡터에서 뺀다
    job = [i for i, r in enumerate(reqs) if r.kind != "TALENT"]
    posting_vector = get_posting_vector([contents[i] for i in job], [req_vectors[i] for i in job])
    version = save_posting(posting_id, text, posting_vector, reqs, req_vectors)
    return {"공고버전": version, "요건수": len(reqs)}



# 검색: 고른 자료 버전(version_ids) 안에서 질문과 가장 비슷한 청크 상위 limit개
#      (유사도 = 1 - 코사인 거리)

def search_chunks(query: str, version_ids: list[int], limit: int = 3) -> list[dict]:
    # 질문은 문서용이 아닌 질문용 프롬프트로 임베딩
    vector = model.encode_query(query, normalize_embeddings=True)

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        rows = conn.execute(
            "SELECT version_id, chunk_index, content, 1 - (embedding <=> %s) AS similarity"
            " FROM chunks WHERE version_id = ANY(%s) ORDER BY embedding <=> %s LIMIT %s",
            (vector, version_ids, vector, limit),
        ).fetchall()

    return [
        {"버전ID": r[0], "청크번호": r[1], "원문": r[2], "유사도": float(r[3])}
        for r in rows
    ]
