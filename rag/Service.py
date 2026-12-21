import logging
import os
from concurrent.futures import ThreadPoolExecutor

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

# Controller가 Service.PostingUnavailable처럼 Service를 거쳐 예외를 참조하므로 여기서 가져온다.
from rag.Exceptions import (
    InvalidVersions,
    PostingMatchConflict,
    PostingUnavailable,
    RecommendationFailed,
)
from PROOF_python.rag.utils import analyze_posting
from rag.Repository import (
    check_match_versions,
    check_posting_version,
    check_versions,
    find_posting_chunks,
    find_postings,
    find_saved_analysis,
    finish_recommendation,
    get_chunk_versions,
    get_requirements,
    get_user_vector,
    load_saved_results,
    load_saved_summary,
    save_analysis,
    save_recommendation,
    save_results,
)

load_dotenv()

logger = logging.getLogger(__name__)
DATABASE_URL = os.getenv("DATABASE_URL")

# 추천 후보 공고를 동시에 판정할 최대 Gemini 요청 수
JUDGE_WORKERS = 5


#=================================
def recommend_postings(version_ids: list[int]) -> dict:
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        user_id = check_versions(conn, version_ids)
        vector = get_user_vector(conn, version_ids)
        postings = find_postings(conn, vector, limit=5)

        # 이미 같은 자료로 분석한 공고는 저장된 결과를 그대로 사용한다.
        saved_ids = {
            posting[0]: find_saved_analysis(conn, user_id, posting[0], posting[1], version_ids)
            for posting in postings
        }
        saved_results = [
            load_saved_summary(conn, analysis_id)
            for analysis_id in saved_ids.values()
            if analysis_id is not None
        ]

        # 직접 비교와 같도록 공고마다 그 공고의 요건으로만 문단을 찾는다.
        pending = []
        for posting in postings:
            if saved_ids[posting[0]] is not None:
                continue
            requirements = get_requirements(conn, posting[0], posting[1])
            pending.append(
                (posting, requirements, find_posting_chunks(conn, requirements, version_ids))
            )

        recommendation_id = save_recommendation(conn, user_id, len(postings))

    def judge(item: tuple) -> tuple[tuple | None, Exception | None]:
        posting, requirements, chunks = item
        try:
            return analyze_posting(requirements, chunks), None
        except Exception as error:
            logger.exception(
                "요건 판정 실패: recommendation_id=%s, posting_id=%s",
                recommendation_id, posting[0],
            )
            return None, error

    # Gemini 요청은 DB 연결을 닫은 뒤 공고별로 동시에 실행한다.
    if pending:
        with ThreadPoolExecutor(max_workers=min(JUDGE_WORKERS, len(pending))) as pool:
            outcomes = list(pool.map(judge, pending))
    else:
        outcomes = []

    with psycopg.connect(DATABASE_URL) as conn:
        results = list(saved_results)
        for (posting, _, _), (outcome, error) in zip(pending, outcomes):
            posting_id, posting_version, _ = posting

            if outcome is None:
                save_analysis(
                    conn, user_id, recommendation_id, version_ids, posting_id,
                    posting_version, "FAILED", "RETRIEVE", error=str(error)[:500],
                )
                continue

            rows, matched, evaluated, match_rate = outcome
            analysis_id = save_analysis(
                conn, user_id, recommendation_id, version_ids, posting_id,
                posting_version, "DONE", "DONE", matched, evaluated, match_rate,
            )
            save_results(conn, analysis_id, rows)
            results.append({
                "analysis_id": analysis_id,
                "posting_id": posting_id,
                "posting_version": posting_version,
                "match_rate": match_rate,
                "matched_count": matched,
                "evaluated_count": evaluated,
            })

        finish_recommendation(
            conn, recommendation_id, "DONE" if results or not postings else "FAILED"
        )

    if postings and not results:
        raise RecommendationFailed("공고를 분석하지 못했어요. 잠시 뒤 다시 시도해 주세요.")

    results.sort(
        key=lambda result: -1 if result["match_rate"] is None else result["match_rate"],
        reverse=True,
    )
    return {"recommendation_id": recommendation_id, "results": results}


#=================================
def compare_posting(
    user_id: int,
    posting_id: int,
    posting_version: int,
    version_ids: list[int],
) -> dict:
    version_ids = list(dict.fromkeys(version_ids))

    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        check_posting_version(conn, posting_id, posting_version)
        check_match_versions(conn, user_id, version_ids)

        saved_id = find_saved_analysis(
            conn, user_id, posting_id, posting_version, version_ids
        )
        if saved_id is not None:
            return {
                **load_saved_summary(conn, saved_id),
                "results": load_saved_results(conn, saved_id),
            }

        requirements = get_requirements(conn, posting_id, posting_version)
        if not requirements:
            raise PostingMatchConflict("이 공고에 평가할 요건이 아직 없어요.")

        chunks = find_posting_chunks(conn, requirements, version_ids)
        if not chunks:
            raise InvalidVersions("선택한 자료에서 검색할 문단을 찾지 못했어요.")

        chunk_versions = get_chunk_versions(
            conn, [chunk_id for chunk_id, _ in chunks]
        )

    # Gemini 요청은 DB 조회를 마친 뒤 실행한다.
    try:
        rows, matched, evaluated, match_rate = analyze_posting(requirements, chunks)
    except Exception as error:
        logger.exception("직접 비교 판정 실패: posting_id=%s", posting_id)
        raise RecommendationFailed("공고를 분석하지 못했어요. 잠시 뒤 다시 시도해 주세요.") from error

    with psycopg.connect(DATABASE_URL) as conn:
        check_posting_version(conn, posting_id, posting_version, lock=True)
        analysis_id = save_analysis(
            conn, user_id, None, version_ids, posting_id, posting_version,
            "DONE", "DONE", matched, evaluated, match_rate,
        )
        save_results(conn, analysis_id, rows)

    results = [
        {
            "requirement_id": requirement_id,
            "kind": kind,
            "content": content,
            "verdict": verdict,
            "chunk_id": chunk_id,
            "version_id": chunk_versions.get(chunk_id),
            "quote": quote,
        }
        for (requirement_id, kind, content), (_, verdict, chunk_id, quote)
        in zip(requirements, rows)
    ]

    return {
        "analysis_id": analysis_id,
        "posting_id": posting_id,
        "posting_version": posting_version,
        "match_rate": match_rate,
        "matched_count": matched,
        "evaluated_count": evaluated,
        "results": results,
    }
