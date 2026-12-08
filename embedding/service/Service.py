"""파일(PDF·이미지)을 청크로 나눠 임베딩한 뒤 chunks 테이블에 저장하고, 질문으로 검색한다."""

import mimetypes
import os

import psycopg
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_ID = "google/embeddinggemma-300m"
IMAGE_MODEL = "gemini-3.5-flash-lite"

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



# 1. 파일 받기: 로컬 파일 -> 전체 텍스트 (문자열 하나)

def load_text(path: str) -> str:
    if path.lower().endswith(".pdf"):
        # 텍스트 블록(≈문단) 사이에 빈 줄을 넣어 문단 경계를 남긴다
        with pymupdf.open(path) as doc:
            return "\n\n".join(b[4] for page in doc for b in page.get_text("blocks"))

    # 이미지(공고 이미지 등)는 Gemini로 텍스트 추출
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        data = f.read()
    client = genai.Client(api_key=GEMINI_API_KEY)
    resp = client.models.generate_content(
        model=IMAGE_MODEL,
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



# 4. 저장: 같은 version_id 기존 청크를 지우고 한 트랜잭션으로 INSERT

def ingest_doc(path: str, version_id: int) -> dict:
    chunks = split_chunks(load_text(path))  # 1. 파일 받기 + 2. 청킹
    if not chunks:
        return {"저장건수": 0}
    vectors = get_embedding(chunks)  # 3. 임베딩

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE version_id = %s", (version_id,))
            cur.executemany(
                "INSERT INTO chunks (version_id, chunk_index, content, embedding)"
                " VALUES (%s, %s, %s, %s)",
                [(version_id, i, content, vectors[i]) for i, content in enumerate(chunks)],
            )
    return {"저장건수": len(chunks)}



# 5. 검색: 질문과 가장 비슷한 청크 상위 limit개 (유사도 = 1 - 코사인 거리)

def search_chunks(query: str, limit: int = 3) -> list[dict]:
    # 질문은 문서용이 아닌 질문용 프롬프트로 임베딩
    vector = model.encode_query(query, normalize_embeddings=True)

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        rows = conn.execute(
            "SELECT version_id, chunk_index, content, 1 - (embedding <=> %s) AS similarity"
            " FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (vector, vector, limit),
        ).fetchall()

    return [
        {"버전ID": r[0], "청크번호": r[1], "원문": r[2], "유사도": float(r[3])}
        for r in rows
    ]
