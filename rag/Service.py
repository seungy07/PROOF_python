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
from rag.skill_ontology import infer_skills
from rag.utils import analyze_posting, find_career, is_career_mismatch
from rag.Repository import (
    check_match_versions,
    check_posting_version,
    check_versions,
    find_all_chunks,
    find_career_chunks,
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
# 경력이 안 맞는 공고를 빼고도 5개를 채우도록 넉넉히 뽑는 후보 수
CANDIDATE_LIMIT = 50
# 한 번에 판정할 공고 수
RECOMMEND_SIZE = 5
# "더 추천받기"로 이어서 볼 수 있는 최대 공고 수 (15위 밖은 매칭률이 크게 떨어진다)
RECOMMEND_LIMIT = 15


#=================================
# exclude_posting_ids는 화면에 이미 보여준 공고로, "더 추천받기"에서 이 공고들을 빼고 다음 5개를 고른다.
def recommend_postings(version_ids: list[int], exclude_posting_ids: list[int] | None = None) -> dict: # 숫자형 list가 매개변수 이고 딕셔너리로 반환
    with psycopg.connect(DATABASE_URL) as conn:         # pg DB 접속
        register_vector(conn)                           # pg 제어함수에 DB정보 주입
        user_id = check_versions(conn, version_ids)     # 유저 체크
        vector = get_user_vector(conn, version_ids)     # 해당 유저 벡터 get
        career = find_career(find_career_chunks(conn, version_ids))
        newcomer = career is not None and career[0] == 0

        # 얻은 벡터로 가까운 공고부터 보면서, 필수 경력이 안 맞는 공고를 빼고 15개까지 추린다.
        candidates = []
        for posting in find_postings(conn, vector, limit=CANDIDATE_LIMIT, newcomer=newcomer):
            requirements = get_requirements(conn, posting[0], posting[1])
            if any(kind == "REQUIRED" and is_career_mismatch(content, career) for _, kind, content in requirements):
                continue
            candidates.append(posting)
            if len(candidates) == RECOMMEND_LIMIT:
                break

        shown = set(exclude_posting_ids or [])
        remaining = [posting for posting in candidates if posting[0] not in shown]
        postings = remaining[:RECOMMEND_SIZE]

        # 이미 같은 자료로 분석한 공고는 저장된 결과를 그대로 사용한다.
        saved_ids = {  # 유저id, 공고 ID, 공고 버전Id, 사용자 목록id들을 함수에 넣어서 저장된 분석 결과를 찾고 딕셔너리에 넣음
            posting[0]: find_saved_analysis(conn, user_id, posting[0], posting[1], version_ids)   
            for posting in postings
        }
        saved_results = [
            load_saved_summary(conn, analysis_id)  # 저장된 요약을 리스트에 담는다 
            for analysis_id in saved_ids.values()  # saved_ids 값(공고id)을 꺼내
            if analysis_id is not None     #none이 아닌것
        ]

        # 직접 비교와 같도록 공고마다 그 공고의 요건으로만 문단을 찾는다.
        pending = []
        for posting in postings:                    #n개중 한개씩
            if saved_ids[posting[0]] is not None:   # 공고 id가 none이 아닐때
                continue
            requirements = get_requirements(conn, posting[0], posting[1])  # 공고 요건을 담고
            pending.append(
                (posting, requirements, find_posting_chunks(conn, requirements, version_ids))   #리스트에 담아놓기(공고정보,요건,유사한 청크)
            )

        all_chunks = find_all_chunks(conn, version_ids) if pending else []
        recommendation_id = save_recommendation(conn, user_id, len(postings)) #추천 공고 저장
 
    def judge(item: tuple) -> tuple[tuple | None, Exception | None]:  # 반환값을 [결과, 에러]로 줌
        posting, requirements, chunks = item # 언패킹 item값을 3개에 변수에 담음 
        try:
            return analyze_posting(requirements, chunks, career, skills), None      #청크와 요건 분석   즉, 결과, 에러 정보 반환
        except Exception as error:                                  #에러는  해당 공고 로그 남김
            logger.exception(
                "요건 판정 실패: recommendation_id=%s, posting_id=%s",
                recommendation_id, posting[0],
            )
            return None, error                                      # 여기도 결과, 에러 정보 반환

    # Gemini 요청은 DB 연결을 닫은 뒤 공고별로 동시에 실행한다.
    if pending:
        skills = infer_skills(all_chunks)  # 추론은 요청마다 한 번만 하고 공고들이 같이 쓴다.
        with ThreadPoolExecutor(max_workers=min(JUDGE_WORKERS, len(pending))) as pool:
            outcomes = list(pool.map(judge, pending))      # 공고를 스레드로 판단함수에 돌림 그걸 리스트로 저장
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
    # 판정에 실패한 공고는 보여준 적이 없으므로 남은 공고로 세어 다음에 다시 판정한다.
    return {
        "recommendation_id": recommendation_id,
        "results": results,
        "has_more": len(remaining) > len(results),
    }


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

        career_chunks = find_career_chunks(conn, version_ids)
        career = find_career(career_chunks)
        all_chunks = find_all_chunks(conn, version_ids)
        chunk_versions = get_chunk_versions(
            conn, [chunk_id for chunk_id, _ in chunks + career_chunks]
        )

    # Gemini 요청은 DB 조회를 마친 뒤 실행한다.
    try:
        rows, matched, evaluated, match_rate = analyze_posting(requirements, chunks, career, infer_skills(all_chunks))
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
