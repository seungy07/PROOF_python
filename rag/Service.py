import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


class InvalidVersions(Exception):
    """version_ids가 추천 입력 규칙에 맞지 않거나 쓸 청크가 없음"""



# [A] 모듈 함수


# 1. 입력 확인: 이력서·포트폴리오는 하나씩, 깃은 여러 개(같은 저장소는 한 번만)

def check_versions(conn, version_ids: list[int]) -> None:
    rows = conn.execute(
        "SELECT v.id, d.doc_type, coalesce(lower(v.repo_url), d.id::text)"
        " FROM document_versions v JOIN documents d ON d.id = v.document_id WHERE v.id = ANY(%s)",
        (version_ids,),
    ).fetchall()

    missing = set(version_ids) - {r[0] for r in rows}
    if missing:
        raise InvalidVersions(f"없는 자료 버전이에요: {sorted(missing)}")
    for doc_type in ("RESUME", "PORTFOLIO"):
        if sum(r[1] == doc_type for r in rows) > 1:
            raise InvalidVersions(f"{doc_type}는 하나만 고를 수 있어요")
    repos = [r[2] for r in rows if r[1] == "GITHUB"]
    if len(repos) != len(set(repos)):
        raise InvalidVersions("같은 깃 저장소는 한 번만 고를 수 있어요")


# 2. 사용자 벡터: 자료마다 청크 평균 -> 종류(이력서·포트폴리오·깃)마다 평균 -> 전체 평균
#    단계마다 정규화해서, 청크가 많은 자료나 저장소가 많은 깃 쪽으로 쏠리지 않게 한다

def get_user_vector(conn, version_ids: list[int]):
    vector = conn.execute(
        """
        WITH per_doc AS (
            SELECT d.doc_type, l2_normalize(avg(c.embedding)) AS e
            FROM chunks c
            JOIN document_versions v ON v.id = c.version_id
            JOIN documents d ON d.id = v.document_id
            WHERE v.id = ANY(%s) AND d.doc_type IN ('RESUME', 'PORTFOLIO', 'GITHUB')
              AND c.embedding IS NOT NULL
            GROUP BY d.doc_type, v.id
        ), per_type AS (
            SELECT l2_normalize(avg(e)) AS e FROM per_doc GROUP BY doc_type
        )
        SELECT avg(e) FROM per_type
        """,
        (version_ids,),
    ).fetchone()[0]
    if vector is None:
        raise InvalidVersions("고른 자료에 임베딩된 청크가 없어요")
    return vector


# 3. 공고 찾기: 게시 중이고 마감 전인 공고 중 사용자 벡터와 가까운 순
#    (close_at은 한국 시간으로 저장된다고 보고 비교한다. DB 시계는 UTC)

def find_postings(conn, vector, limit: int) -> list[tuple]:
    # HNSW 인덱스는 거른 뒤 개수가 모자랄 수 있어, 채워질 때까지 이어서 찾게 한다
    conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
    return conn.execute(
        "SELECT id, current_version, 1 - (embedding <=> %s) AS similarity"
        " FROM postings"
        " WHERE status = 'OPEN' AND embedding IS NOT NULL"
        " AND (close_at IS NULL OR close_at > now() AT TIME ZONE 'Asia/Seoul')"
        " ORDER BY embedding <=> %s LIMIT %s",
        (vector, vector, limit),
    ).fetchall()



# [B] 컨트롤러 호출 함수


# 공고 추천: 입력 확인 -> 사용자 벡터 -> 가까운 공고 5개

def recommend_postings(version_ids: list[int]) -> list[dict]:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        check_versions(conn, version_ids)
        vector = get_user_vector(conn, version_ids)
        rows = find_postings(conn, vector, limit=5)

    return [{"posting_id": r[0], "posting_version": r[1], "유사도": float(r[2])} for r in rows]
