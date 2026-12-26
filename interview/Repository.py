"""모의 면접 기능의 DB 읽기·쓰기를 모은다. 면접 진행 기록은 Spring이 저장한다."""

import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# 출제하지 않는 질문의 문구. 등록은 해 두므로 문구를 지우면 다시 출제된다.
# - “갱신 유실”처럼 따옴표로 상황을 가정한 질문: 정답이 하나로 정해져 있어 다른 맞는 답도 틀리게 채점된다.
# - 나머지: 기술 이름만 바꾼 같은 틀의 문장이라 실제 면접 질문처럼 들리지 않는다.
SKIPPED = "“|실무 과제가 두 건|두 동작을 구분하는 단서|가상 측정에서|가상 부하 시험에서"
ASKABLE = f"question !~ '{SKIPPED}'"


# 제출한 자료에서 이력서 속 자기소개서와 포트폴리오 본문만 읽는다. 없으면 빈 글.
def load_sources(version_ids: list[int]) -> dict[str, str]:
    with psycopg.connect(DATABASE_URL) as conn:
        cover_letters = conn.execute(
            """
            SELECT v.extracted_cover_letter_text
            FROM document_versions AS v
            JOIN documents AS d ON d.id = v.document_id
            WHERE v.id = ANY(%s) AND d.doc_type = 'RESUME'
              AND v.extracted_cover_letter_text IS NOT NULL
            ORDER BY v.id
            """,
            (version_ids,),
        ).fetchall()
        portfolios = conn.execute(
            """
            SELECT c.content
            FROM chunks AS c
            JOIN document_versions AS v ON v.id = c.version_id
            JOIN documents AS d ON d.id = v.document_id
            WHERE v.id = ANY(%s) AND d.doc_type = 'PORTFOLIO'
            ORDER BY v.id, c.chunk_index
            """,
            (version_ids,),
        ).fetchall()
    return {
        "COVER_LETTER": "\n\n".join(row[0] for row in cover_letters).strip(),
        "PORTFOLIO": "\n\n".join(row[0] for row in portfolios).strip(),
    }


# 지원 당시 버전의 요건과 공고 글. 어떤 기술을 먼저 물을지 정할 때만 쓴다.
def load_posting_text(posting_id: int, posting_version: int) -> str:
    with psycopg.connect(DATABASE_URL) as conn:
        posting = conn.execute(
            "SELECT concat_ws(E'\\n', title, keywords, description) FROM postings WHERE id = %s",
            (posting_id,),
        ).fetchone()
        requirements = conn.execute(
            """
            SELECT concat_ws(' ', keyword, content) FROM requirements
            WHERE posting_id = %s AND posting_version = %s
            """,
            (posting_id, posting_version),
        ).fetchall()
    return "\n".join(row[0] for row in [*([posting] if posting else []), *requirements])


# 질문이 준비된 기술 이름
def load_technologies() -> list[str]:
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            f"SELECT DISTINCT category FROM interview_questions WHERE {ASKABLE} ORDER BY category"
        ).fetchall()
    return [row[0] for row in rows]


# 받아쓰기에 알려 줄 영문 용어 (예: ConfigurationProperties, LPUSH).
# 'LTRIM 0 99' 같은 구절을 넣으면 말하지 않은 정답까지 적히므로 띄어쓰기가 없는 한 단어만 쓴다.
def load_terms() -> list[str]:
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            f"""
            SELECT DISTINCT point
            FROM interview_questions, jsonb_array_elements_text(key_points) AS point
            WHERE {ASKABLE} AND point ~ '^[@A-Za-z][A-Za-z0-9.+#_/@-]{{3,39}}$'
            ORDER BY point
            """
        ).fetchall()
    return [row[0] for row in rows]


# 한 기술의 질문을 자료 문장과 가까운 순서로 가져온다.
def find_questions(technology: str, vector) -> list[dict]:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        rows = conn.execute(
            f"""
            SELECT id, question, key_points FROM interview_questions
            WHERE category = %s AND {ASKABLE}
            ORDER BY embedding <=> %s NULLS LAST, id
            """,
            (technology, vector),
        ).fetchall()
    return [{"id": row[0], "question": row[1], "key_points": row[2]} for row in rows]


# 같은 code가 있으면 내용을 바꾼다. id는 그대로라 지난 면접 기록이 끊기지 않는다.
def save_questions(rows: list[dict]) -> None:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO interview_questions
                    (code, category, question, answer, keywords, key_points, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (code) DO UPDATE SET
                    category = EXCLUDED.category,
                    question = EXCLUDED.question,
                    answer = EXCLUDED.answer,
                    keywords = EXCLUDED.keywords,
                    key_points = EXCLUDED.key_points,
                    embedding = EXCLUDED.embedding
                """,
                [
                    (
                        row["code"], row["category"], row["question"], row["answer"],
                        Jsonb(row["keywords"]), Jsonb(row["key_points"]), row["embedding"],
                    )
                    for row in rows
                ],
            )
