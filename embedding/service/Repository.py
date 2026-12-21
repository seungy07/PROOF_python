# 임베딩 기능의 DB 읽기·쓰기를 모은다. 흐름은 Service.py가 잡는다.
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from embedding.service.Exceptions import PostingTextMissing, VersionConflict

if TYPE_CHECKING:
    from PROOF_python.embedding.service.utils import Requirement

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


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


# 사용자가 선택한 자료 버전에서 벡터와 가까운 청크를 코사인 유사도와 함께 가져온다.
def search_chunk_rows(vector, version_ids: list[int], limit: int) -> list[tuple]:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        return conn.execute(
            """
            SELECT version_id, chunk_index, content, 1 - (embedding <=> %s) AS similarity
            FROM chunks
            WHERE version_id = ANY(%s)
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (vector, version_ids, vector, limit),
        ).fetchall()
