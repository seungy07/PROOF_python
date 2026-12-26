# 공고 추천·직접 비교의 DB 읽기·쓰기를 모은다.
# 연결과 트랜잭션은 Service.py가 열고, 여기 함수는 받은 conn으로만 실행한다.
from psycopg.types.json import Jsonb

from rag.Exceptions import InvalidVersions, PostingMatchConflict, PostingUnavailable


# 추천은 이력서·포트폴리오 각 하나, GitHub는 저장소마다 하나를 사용한다.
def check_versions(conn, version_ids: list[int]) -> int:
    rows = conn.execute(
        """
        SELECT v.id, d.doc_type, COALESCE(LOWER(v.repo_url), d.id::text), d.user_id
        FROM document_versions v
        JOIN documents d ON d.id = v.document_id
        WHERE v.id = ANY(%s)
        """,
        (version_ids,),
    ).fetchall()

    missing = set(version_ids) - {row[0] for row in rows}
    if missing:
        raise InvalidVersions(f"없는 자료 버전이에요: {sorted(missing)}")

    for doc_type in ("RESUME", "PORTFOLIO"):
        if sum(row[1] == doc_type for row in rows) > 1:
            raise InvalidVersions(f"{doc_type}는 하나만 고를 수 있어요.")

    repos = [row[2] for row in rows if row[1] == "GITHUB"]
    if len(repos) != len(set(repos)):
        raise InvalidVersions("같은 깃 저장소는 한 번만 고를 수 있어요.")
    if not rows:
        raise InvalidVersions("자료를 하나 이상 골라 주세요.")
    if len({row[3] for row in rows}) > 1:
        raise InvalidVersions("한 사람의 자료만 고를 수 있어요.")

    return rows[0][3]


# 직접 비교에 사용한 자료가 로그인한 사용자 소유이며 추출 완료 상태인지 확인한다.
def check_match_versions(conn, user_id: int, version_ids: list[int]) -> None:
    rows = conn.execute(
        """
        SELECT v.id
        FROM document_versions v
        JOIN documents d ON d.id = v.document_id
        WHERE d.user_id = %s AND v.id = ANY(%s) AND v.parse_status = 'DONE'
        """,
        (user_id, version_ids),
    ).fetchall()

    if not version_ids or len(rows) != len(version_ids):
        raise InvalidVersions("본인 자료 중 추출이 완료된 버전을 선택해 주세요.")


# 자료별·유형별로 평균을 내서 청크가 많은 자료에 점수가 쏠리는 것을 줄인다.
def get_user_vector(conn, version_ids: list[int]):
    row = conn.execute(
        """
        WITH per_doc AS (
            SELECT d.doc_type, l2_normalize(avg(c.embedding)) AS e
            FROM chunks c
            JOIN document_versions v ON v.id = c.version_id
            JOIN documents d ON d.id = v.document_id
            WHERE v.id = ANY(%s)
              AND d.doc_type IN ('RESUME', 'PORTFOLIO', 'GITHUB')
              AND c.embedding IS NOT NULL
            GROUP BY d.doc_type, v.id
        ), per_type AS (
            SELECT l2_normalize(avg(e)) AS e
            FROM per_doc
            GROUP BY doc_type
        )
        SELECT avg(e) FROM per_type
        """,
        (version_ids,),
    ).fetchone()

    if row[0] is None:
        raise InvalidVersions("고른 자료에 임베딩된 청크가 없어요.")

    return row[0]


# 신입이면 경력만 뽑는 공고를 뺀다. 경력자는 신입 공고에도 지원할 수 있어 거르지 않는다.
def find_postings(conn, vector, limit: int, newcomer: bool) -> list[tuple]:
    conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
    return conn.execute(
        """
        SELECT id, current_version, 1 - (embedding <=> %s) AS similarity
        FROM postings
        WHERE status = 'OPEN'
          AND embedding IS NOT NULL
          AND (close_at IS NULL OR close_at > now() AT TIME ZONE 'Asia/Seoul')
          AND NOT (%s AND career_level IS NOT DISTINCT FROM '경력')
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (vector, newcomer, vector, limit),
    ).fetchall()


# 추천과 직접 비교가 같은 평가 대상 요건을 가져온다.
def get_requirements(conn, posting_id: int, posting_version: int) -> list[tuple]:
    return conn.execute(
        """
        SELECT id, kind, content
        FROM requirements
        WHERE posting_id = %s AND posting_version = %s AND kind <> 'TALENT'
        ORDER BY id
        """,
        (posting_id, posting_version),
    ).fetchall()


def find_chunks(conn, requirement_ids: list[int], version_ids: list[int]) -> list[tuple]:
    conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
    return conn.execute(
        """
        SELECT DISTINCT c.id, c.content
        FROM requirements r
        CROSS JOIN LATERAL (
            SELECT id, content
            FROM chunks
            WHERE version_id = ANY(%s) AND embedding IS NOT NULL
            ORDER BY embedding <=> r.embedding
            LIMIT 3
        ) c
        WHERE r.id = ANY(%s)
        ORDER BY c.id
        """,
        (version_ids, requirement_ids),
    ).fetchall()


def find_posting_chunks(
    conn, requirements: list[tuple], version_ids: list[int]
) -> list[tuple]:
    if not requirements:
        return []
    return find_chunks(conn, [row[0] for row in requirements], version_ids)


# 총 경력이 적혀 있을 만한 문단을 찾는다.
def find_career_chunks(conn, version_ids: list[int]) -> list[tuple]:
    return conn.execute(
        "SELECT id, content FROM chunks WHERE version_id = ANY(%s) AND content ~ '경력|신입' ORDER BY id",
        (version_ids,),
    ).fetchall()


# 요건의 기술이 자료 어디에도 없는지 보려고 고른 자료의 문단을 모두 가져온다.
def find_all_chunks(conn, version_ids: list[int]) -> list[tuple]:
    return conn.execute(
        "SELECT id, content FROM chunks WHERE version_id = ANY(%s) ORDER BY id",
        (version_ids,),
    ).fetchall()


# 근거 문단이 어느 자료 버전에서 나왔는지 청크 ID별로 찾는다.
def get_chunk_versions(conn, chunk_ids: list[int]) -> dict[int, int]:
    return dict(
        conn.execute(
            "SELECT id, version_id FROM chunks WHERE id = ANY(%s)",
            (chunk_ids,),
        ).fetchall()
    )


# 분석 시작과 결과 저장 전에 게시 상태와 공고 버전을 확인한다.
def check_posting_version(
    conn, posting_id: int, posting_version: int, *, lock: bool = False
) -> None:
    query = "SELECT current_version, status FROM postings WHERE id = %s"
    if lock:
        query += " FOR SHARE"

    row = conn.execute(query, (posting_id,)).fetchone()
    if row is None or row[1] != "OPEN":
        raise PostingUnavailable("게시 중인 공고를 찾을 수 없어요.")
    if row[0] != posting_version:
        raise PostingMatchConflict("공고 버전이 바뀌었어요. 공고를 다시 열어 주세요.")


# 같은 회원·공고 버전·자료 버전 묶음으로 완료된 분석이 있으면 가장 최근 ID를 찾는다.
def find_saved_analysis(
    conn,
    user_id: int,
    posting_id: int,
    posting_version: int,
    version_ids: list[int],
) -> int | None:
    row = conn.execute(
        """
        SELECT id
        FROM analyses
        WHERE user_id = %s
          AND posting_id = %s
          AND posting_version = %s
          AND status = 'DONE'
          AND evaluated_count > 0
          AND version_ids @> %s
          AND version_ids <@ %s
        ORDER BY id DESC
        LIMIT 1
        """,
        (user_id, posting_id, posting_version, Jsonb(version_ids), Jsonb(version_ids)),
    ).fetchone()
    return row[0] if row else None


def load_saved_summary(conn, analysis_id: int) -> dict:
    posting_id, posting_version, match_rate, matched, evaluated = conn.execute(
        """
        SELECT posting_id, posting_version, match_rate, matched_count, evaluated_count
        FROM analyses
        WHERE id = %s
        """,
        (analysis_id,),
    ).fetchone()

    return {
        "analysis_id": analysis_id,
        "posting_id": posting_id,
        "posting_version": posting_version,
        "match_rate": None if match_rate is None else float(match_rate),
        "matched_count": matched,
        "evaluated_count": evaluated,
    }


# 저장된 요건별 판정과 근거를 직접 비교 응답 형식으로 읽는다.
def load_saved_results(conn, analysis_id: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT rr.requirement_id, r.kind, r.content, rr.verdict,
               e.chunk_id, c.version_id, e.quote
        FROM requirement_results rr
        JOIN requirements r ON r.id = rr.requirement_id
        LEFT JOIN evidences e ON e.result_id = rr.id AND e.rank_no = 1
        LEFT JOIN chunks c ON c.id = e.chunk_id
        WHERE rr.analysis_id = %s
        ORDER BY rr.requirement_id
        """,
        (analysis_id,),
    ).fetchall()

    return [
        {
            "requirement_id": requirement_id,
            "kind": kind,
            "content": content,
            "verdict": verdict,
            "chunk_id": chunk_id,
            "version_id": version_id,
            "quote": quote,
        }
        for requirement_id, kind, content, verdict, chunk_id, version_id, quote in rows
    ]


def save_recommendation(conn, user_id: int, candidate_count: int) -> int:
    return conn.execute(
        """
        INSERT INTO recommendations (user_id, status, candidate_count, requested_at)
        VALUES (%s, 'SCORING', %s, now() AT TIME ZONE 'Asia/Seoul')
        RETURNING id
        """,
        (user_id, candidate_count),
    ).fetchone()[0]


def finish_recommendation(conn, recommendation_id: int, status: str) -> None:
    conn.execute(
        """
        UPDATE recommendations
        SET status = %s, finished_at = now() AT TIME ZONE 'Asia/Seoul'
        WHERE id = %s
        """,
        (status, recommendation_id),
    )


# 추천은 추천 ID를 기록하고, 직접 비교는 같은 analyses 테이블에 NULL로 기록한다.
def save_analysis(
    conn,
    user_id: int,
    recommendation_id: int | None,
    version_ids: list[int],
    posting_id: int,
    posting_version: int,
    status: str,
    step: str,
    matched: int | None = None,
    evaluated: int | None = None,
    match_rate: float | None = None,
    error: str | None = None,
) -> int:
    return conn.execute(
        """
        INSERT INTO analyses (
            user_id, posting_id, posting_version, recommendation_id, version_ids,
            status, current_step, matched_count, evaluated_count, match_rate,
            error_message, requested_at, finished_at
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
            COALESCE(
                (SELECT requested_at FROM recommendations WHERE id = %s),
                now() AT TIME ZONE 'Asia/Seoul'
            ),
            now() AT TIME ZONE 'Asia/Seoul'
        )
        RETURNING id
        """,
        (
            user_id, posting_id, posting_version, recommendation_id,
            Jsonb(version_ids), status, step, matched, evaluated, match_rate,
            error, recommendation_id,
        ),
    ).fetchone()[0]


def save_results(conn, analysis_id: int, results: list[tuple]) -> None:
    for requirement_id, verdict, chunk_id, quote in results:
        result_id = conn.execute(
            """
            INSERT INTO requirement_results (analysis_id, requirement_id, verdict)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (analysis_id, requirement_id, verdict),
        ).fetchone()[0]

        if chunk_id is not None:
            conn.execute(
                """
                INSERT INTO evidences (
                    result_id, source_type, chunk_id, evidence_role, quote, rank_no
                )
                VALUES (%s, 'CHUNK', %s, %s, %s, 1)
                """,
                (
                    result_id,
                    chunk_id,
                    "SUPPORT" if verdict == "CONFIRMED" else "CURRENT",
                    quote,
                ),
            )
