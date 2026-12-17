import mimetypes
import os
import re
import time
from typing import Literal

import numpy as np
import psycopg
import pymupdf
from dotenv import load_dotenv
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg import register_vector
from pydantic import BaseModel

from core import gemini
from embedding.service.onnx_model import OnnxEmbeddingModel

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

MODEL_ID = "onnx-community/embeddinggemma-300m-ONNX"
GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_TOKENS = 2048

# 시작할 때 임베딩 모델을 한 번 불러온다.
model = OnnxEmbeddingModel()

# 임베딩 모델과 같은 토크나이저로 청크 길이를 계산한다.
splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    model.tokenizer,
    chunk_size=550,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""],
    keep_separator="end",
)

# 제목을 비교할 때만 공백을 제거하므로 원문에는 영향을 주지 않는다.
INTRO_HEADINGS = {
    "자기소개",
    "자기소개서",
    "간단한자기소개",
    "지원동기",
    "입사후포부",
    "성장과정",
    "성격의장단점",
    "직무역량",
}

OTHER_HEADINGS = {
    "인적사항",
    "기본정보",
    "연락처",
    "학력",
    "학력사항",
    "경력",
    "경력사항",
    "프로젝트",
    "프로젝트경험",
    "프로젝트이력",
    "기술스택",
    "보유기술",
    "교육",
    "교육이력",
    "교육사항",
    "자격증",
    "자격사항",
    "수상경력",
    "어학",
    "첨부파일",
    "포트폴리오",
}

HEADING_PREFIX = re.compile(r"^\s*(?:[•·▪●■▶◆]\s*|\d{1,2}[.)]\s*)")
HEADING_SEPARATOR = re.compile(r"[:：]", maxsplit=0) if False else re.compile(r"[:：]")


class Requirement(BaseModel):
    kind: Literal["REQUIRED", "PREFERRED", "DUTY", "TALENT"]
    content: str
    keyword: str
    source_text: str


class VersionConflict(Exception):
    """공고 버전이 달라졌거나 해당 버전의 요건이 이미 저장된 경우."""


class PostingTextMissing(Exception):
    """공고를 찾을 수 없거나 분석할 본문이 없는 경우."""


class RequirementsMissing(Exception):
    """공고 본문에서 요건을 하나도 추출하지 못한 경우."""


# Spring이 전달한 로컬 경로에서 원본 파일을 읽는다.
def read_file(path: str) -> bytes:
    with open(path, "rb") as file:
        return file.read()


def load_text(path: str, timeout: float = gemini.TOTAL_TIMEOUT) -> str:
    data = read_file(path)

    if path.lower().endswith(".md"):
        return data.decode("utf-8")

    if path.lower().endswith(".pdf"):
        # 각 페이지의 텍스트 블록 사이에 빈 줄을 넣는다.
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return "\n\n".join(
                block[4]
                for page in document
                for block in page.get_text("blocks")
                if block[6] == 0
            )

    # 공고 이미지의 텍스트는 Gemini로 추출한다.
    mime_type = mimetypes.guess_type(path)[0] or "image/png"
    response = gemini.generate(
        [
            types.Part.from_bytes(data=data, mime_type=mime_type),
            "이미지 속 텍스트를 빠짐없이 그대로 옮겨 적어 줘. 문단은 빈 줄로 구분해 줘.",
        ],
        timeout=timeout,
    )
    return response.text or ""


# 제목이 확인된 자기소개 문단을 원문 순서대로 모은다.
def extract_cover_letter_text(text: str) -> str | None:
    sections: list[str] = []
    paragraphs: list[str] = []
    in_intro = False

    for line in text.splitlines():
        heading_candidate = HEADING_PREFIX.sub("", line, count=1)
        parts = HEADING_SEPARATOR.split(heading_candidate, maxsplit=1)
        heading = "".join(parts[0].split()).strip("[]【】")

        if heading in INTRO_HEADINGS or heading in OTHER_HEADINGS:
            section = "\n".join(paragraphs).strip()
            if section:
                sections.append(section)

            paragraphs = []
            in_intro = heading in INTRO_HEADINGS

            # `지원동기: 본문`처럼 제목과 본문이 같은 줄에 있는 경우다.
            if in_intro and len(parts) == 2 and parts[1].strip():
                paragraphs.append(parts[1].strip())

            continue

        if in_intro:
            paragraphs.append(line)

    last_section = "\n".join(paragraphs).strip()
    if last_section:
        sections.append(last_section)

    return "\n\n".join(sections) or None


def split_chunks(text: str) -> list[str]:
    return splitter.split_text(text)


def get_embedding(chunks: list[str]):
    return model.encode_document(chunks, normalize_embeddings=True)


# 공고 요건을 합쳐 대표 벡터를 만들고, 길이 제한을 넘으면 요건 벡터 평균을 쓴다.
def get_posting_vector(contents: list[str], req_vectors):
    if not contents:
        return None

    joined = "\n".join(contents)
    if len(model.tokenizer.tokenize(joined)) <= MAX_TOKENS:
        return model.encode_document(joined, normalize_embeddings=True)

    mean = np.mean(req_vectors, axis=0)
    return mean / np.linalg.norm(mean)


# 공고 본문에서 필수·우대 요건과 담당 업무, 인재상을 추출한다.
def extract_requirements(
    text: str, timeout: float = gemini.TOTAL_TIMEOUT
) -> list[Requirement]:
    response = gemini.generate(
        [
            "아래 채용 공고에서 요건을 한 문장씩 뽑아 줘.\n"
            "- kind: 필수 자격은 REQUIRED, 우대 사항은 PREFERRED, 담당 업무는 DUTY, 인재상은 TALENT\n"
            "- content: 요건 문장 (예: 운영 중 발생한 문제를 해결한 경험)\n"
            "- keyword: 짧게 정규화한 키워드 (예: 테스트 코드, 문제 해결, 배포)\n"
            "- source_text: 그 요건이 나온 공고 본문 문장을 그대로\n\n"
            + text
        ],
        types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=list[Requirement],
        ),
        timeout=timeout,
    )
    return response.parsed or []


# 청크와 이력서의 자기소개 원문을 같은 트랜잭션에서 저장한다.
def save_chunks(
    version_id: int,
    chunks: list[str],
    vectors,
    source_path: str | None,
    cover_letter_text: str | None = None,
) -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (
                    version_id, chunk_index, content, source_path, embedding
                )
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (version_id, index, content, source_path, vectors[index])
                    for index, content in enumerate(chunks)
                ],
            )

            # 같은 PDF 형식이어도 이력서 버전에만 자기소개 원문을 저장한다.
            if cover_letter_text is not None:
                cur.execute(
                    """
                    UPDATE document_versions AS v
                    SET extracted_cover_letter_text = %s
                    FROM documents AS d
                    WHERE v.id = %s
                      AND d.id = v.document_id
                      AND d.doc_type = 'RESUME'
                    """,
                    (cover_letter_text, version_id),
                )


# 분석할 본문과 현재 공고 버전을 같은 조회에서 가져온다.
def load_posting_snapshot(posting_id: int) -> tuple[int, str | None]:
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT current_version, description FROM postings WHERE id = %s",
            (posting_id,),
        ).fetchone()

    if row is None:
        raise PostingTextMissing(f"공고 {posting_id}를 찾을 수 없어요.")

    return row[0], row[1]


# 공고 본문, 대표 벡터, 요건을 같은 트랜잭션에서 저장한다.
def save_posting(
    posting_id: int,
    posting_version: int,
    text: str,
    posting_vector,
    requirements: list[Requirement],
    requirement_vectors,
) -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor() as cur:
            # 공고 행을 잠그고 분석한 버전이 현재 버전인지 확인한다.
            row = cur.execute(
                "SELECT current_version FROM postings WHERE id = %s FOR UPDATE",
                (posting_id,),
            ).fetchone()

            if row is None:
                raise VersionConflict(f"분석 중 공고 {posting_id}가 삭제됐어요.")

            if row[0] != posting_version:
                raise VersionConflict(
                    f"분석 중 공고 {posting_id}가 "
                    f"v{posting_version}에서 v{row[0]}으로 바뀌었어요."
                )

            existing_requirement = cur.execute(
                """
                SELECT 1 FROM requirements
                WHERE posting_id = %s AND posting_version = %s
                LIMIT 1
                """,
                (posting_id, posting_version),
            ).fetchone()

            if existing_requirement is not None:
                raise VersionConflict(
                    f"공고 {posting_id}의 v{posting_version}에 요건이 이미 있어요."
                )

            cur.execute(
                "UPDATE postings SET description = %s, embedding = %s WHERE id = %s",
                (text, posting_vector, posting_id),
            )

            cur.executemany(
                """
                INSERT INTO requirements (
                    posting_id, posting_version, kind, content,
                    keyword, source_text, embedding
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        posting_id,
                        posting_version,
                        requirement.kind,
                        requirement.content,
                        requirement.keyword,
                        requirement.source_text,
                        requirement_vectors[index],
                    )
                    for index, requirement in enumerate(requirements)
                ],
            )


# 자료 본문은 검색에 쓰고, 이력서의 자기소개는 첨삭 입력으로 쓴다.
def ingest_doc(path: str, version_id: int) -> dict:
    text = load_text(path)
    chunks = split_chunks(text)
    if not chunks:
        return {"저장건수": 0}

    vectors = get_embedding(chunks)
    extension = os.path.splitext(path)[1].lower()
    source_path = "README.md" if extension == ".md" else None
    cover_letter_text = extract_cover_letter_text(text) if extension == ".pdf" else None

    save_chunks(version_id, chunks, vectors, source_path, cover_letter_text)

    return {"저장건수": len(chunks)}


# 사용자가 확인해 저장한 DB 본문을 분석하고, 본문이 비어 있을 때만 첨부 파일에서 읽는다.
def ingest_posting(
    path: str | None,
    posting_id: int,
    posting_version: int | None = None,
) -> dict:
    current_version, description = load_posting_snapshot(posting_id)

    if posting_version is not None and posting_version != current_version:
        raise VersionConflict(
            f"공고 {posting_id}의 요청 버전은 v{posting_version}, "
            f"현재 버전은 v{current_version}이에요."
        )

    # 이미지 읽기와 요건 추출을 합쳐 Spring의 응답 대기 시간 안에 끝낸다.
    deadline = time.monotonic() + gemini.TOTAL_TIMEOUT
    if description and description.strip():
        text = description
    else:
        text = load_text(path, timeout=gemini.TOTAL_TIMEOUT / 2) if path else None
    if not text or not text.strip():
        raise PostingTextMissing(
            f"공고 {posting_id}에서 분석할 본문을 찾을 수 없어요."
        )

    requirements = extract_requirements(text, timeout=deadline - time.monotonic())
    if not requirements:
        # 요건 없는 공고가 정상 처리된 것처럼 저장되지 않게 실패로 알린다.
        raise RequirementsMissing(f"공고 {posting_id}에서 요건을 찾지 못했어요.")

    contents = [requirement.content for requirement in requirements]
    requirement_vectors = model.encode_query(contents, normalize_embeddings=True)

    # 대표 벡터는 필수·우대 요건과 담당 업무로 만든다.
    job_indexes = [
        index
        for index, requirement in enumerate(requirements)
        if requirement.kind != "TALENT"
    ]
    posting_vector = get_posting_vector(
        [contents[index] for index in job_indexes],
        [requirement_vectors[index] for index in job_indexes],
    )

    save_posting(
        posting_id,
        current_version,
        text,
        posting_vector,
        requirements,
        requirement_vectors,
    )

    return {"공고버전": current_version, "요건수": len(requirements)}


# 사용자가 선택한 자료 버전에서 코사인 유사도가 높은 청크를 찾는다.
def search_chunks(query: str, version_ids: list[int], limit: int = 3) -> list[dict]:
    vector = model.encode_query(query, normalize_embeddings=True)

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        rows = conn.execute(
            """
            SELECT version_id, chunk_index, content, 1 - (embedding <=> %s) AS similarity
            FROM chunks
            WHERE version_id = ANY(%s)
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (vector, version_ids, vector, limit),
        ).fetchall()

    return [
        {
            "버전ID": row[0],
            "청크번호": row[1],
            "원문": row[2],
            "유사도": float(row[3]),
        }
        for row in rows
    ]