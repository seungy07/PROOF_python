"""경력 연수를 코드로 비교하는지 확인한다. (DB · Gemini 없이)"""

from contextlib import nullcontext

import pytest

from rag import Service, utils


@pytest.mark.parametrize(("text", "months"), [
    ("학력\n대학교(4년) 졸업\n\n경력\n\n5년 6개월\n\n희망연봉", 66),
    ("경력총 6년 10개월\n2023.03 ~ 재직중", 82),
    ("Java 경력 3년, 총 경력 5년", 60),
    ("경력\n\n신입\n\n희망연봉", 0),
    ("지원 분야: 백엔드 개발자 (신입)", 0),
])
def test_find_career(text, months):
    found = utils.find_career([(7, text)])
    assert found[:2] == (months, 7)
    assert utils.find_quote(found[2], [(7, text)]) == 7


@pytest.mark.parametrize("text", [
    "경력\n2021년 3월 ~ 2023년 5월 (주)가나",
    "실무 경력 2년 이상 우대 공고에 지원합니다.",
    "신입 개발자 교육을 맡았습니다.",
    "학력 · 경력\n\n4년제 대학교 졸업",
    "경력\n4년제 대학교 졸업",
    "경력\n21년 3월 ~ 23년 5월 (주)가나",
    "기술\nJava 경력 3년",
    "(주)가나 경력 2년 / (주)다라 경력 3년",
    "경력\n신입 개발자로 입사해 결제 서버를 4년간 운영",
])
def test_find_career_unknown(text):
    assert utils.find_career([(7, text)]) is None


@pytest.mark.parametrize(("content", "months", "mismatch"), [
    ("Java 서버 개발 실무 경력 2년 이상", 0, True),
    ("Java 서버 개발 실무 경력 2년 이상", 24, False),
    ("Java 서버 개발 실무 경력 5년 이상", 36, True),
    ("경력 2년 이하 (신입 지원 가능)", 66, False),
    ("경력 2년 이하 (신입 지원 가능)", 0, False),
    ("신입 또는 경력 3년 이상", 0, False),
    ("학사 이상 또는 관련 경력 4년 이상", 0, False),
    ("경력 2년 이상 또는 정보처리기사 보유", 0, False),
    ("Java 또는 Kotlin 실무 경력 3년 이상", 0, True),
    ("경력 무관 (3년 이상 우대)", 0, False),
    ("학력 무관, 경력 3년 이상", 0, True),
    ("10년 이상 된 서비스 운영 경험", 0, False),
])
def test_is_career_mismatch(content, months, mismatch):
    assert utils.is_career_mismatch(content, (months, 1, "경력")) is mismatch


def test_unknown_career_is_never_a_mismatch():
    assert utils.is_career_mismatch("경력 2년 이상", None) is False


def test_mismatch_overrides_gemini(monkeypatch):
    quote = "주문 API를 Spring Boot로 개발했습니다."
    monkeypatch.setattr(utils, "judge_requirements", lambda *args: [
        utils.Judgement(requirement_no=n, verdict="CONFIRMED", quote=quote) for n in range(2)])
    requirements = [(10, "REQUIRED", "Java 실무 경력 2년 이상"), (11, "REQUIRED", "Spring Boot 개발 경험")]
    rows, matched, evaluated, rate = utils.analyze_posting(requirements, [(1, quote)], (0, 5, "경력 신입"))
    assert rows == [(10, "NOT_FOUND", 5, "경력 신입"), (11, "CONFIRMED", 1, quote)]
    assert (matched, evaluated, rate) == (1, 2, 50.0)


@pytest.mark.parametrize(("judged", "rate"), [
    ([("REQUIRED", "CONFIRMED"), ("PREFERRED", "NOT_FOUND")], 66.67),
    ([("REQUIRED", "NOT_FOUND"), ("PREFERRED", "CONFIRMED"), ("DUTY", "CONFIRMED")], 50.0),
    ([("REQUIRED", "NEEDS_IMPROVEMENT"), ("DUTY", "CONFIRMED")], 66.67),
    ([("REQUIRED", "CONFIRMED"), ("PREFERRED", "CONFIRMED"), ("DUTY", "CONFIRMED")], 100.0),
])
def test_match_rate_weights(judged, rate):
    """필수는 2배, 보완 필요는 0.5점으로 매칭률을 계산한다."""
    requirements = [(i, kind, "Java 개발") for i, (kind, _) in enumerate(judged)]
    judgements = {i: utils.Judgement(requirement_no=i, verdict=v, quote="근거") for i, (_, v) in enumerate(judged)}
    assert utils.evaluate_posting(requirements, judgements, [(1, "근거")])[3] == rate


@pytest.mark.parametrize(("content", "months", "verdict"), [
    ("경력 2년 이하 (신입 지원 가능)", 66, "CONFIRMED"),
    ("신입 또는 경력 3년 미만", 66, "CONFIRMED"),
    ("경력 2년 이상 5년 이하", 66, "NOT_FOUND"),
    ("경력 2년 이상 5년 이하", 12, "NOT_FOUND"),
    ("Java 실무 경력 2년 이하", 66, "NOT_FOUND"),
    ("경력 2년 이하 (신입 지원 가능)", 0, "NOT_FOUND"),
])
def test_experienced_meets_upper_limit_only(content, months, verdict):
    """Gemini가 누락으로 봐도 상한만 있는 경력 요건은 경력자에게 충족이다. 나머지는 Gemini 판정을 따른다."""
    judgements = {10: utils.Judgement(requirement_no=0, verdict="NOT_FOUND")}
    rows = utils.evaluate_posting([(10, "REQUIRED", content)], judgements, [], (months, 5, "총 경력"))[0]
    assert rows[0][1] == verdict


@pytest.fixture
def recommend(monkeypatch):
    """요건 {공고 ID: (종류, 내용)}과 경력 문단으로 추천을 실행해 판정한 공고 ID를 돌려준다."""
    def run(postings, career_text, career_only=(), shown=(), failed=()):
        monkeypatch.setattr(Service.psycopg, "connect", lambda *args: nullcontext(None))
        fakes = {
            "register_vector": None, "check_versions": 1, "get_user_vector": None, "find_saved_analysis": None,
            "save_recommendation": 1, "finish_recommendation": None,
            "save_analysis": 1, "save_results": None, "find_career_chunks": [(1, career_text)],
            "find_all_chunks": [],
        }
        for name, value in fakes.items():
            monkeypatch.setattr(Service, name, lambda *args, value=value, **kwargs: value)
        monkeypatch.setattr(Service, "find_postings", lambda conn, vector, limit, newcomer: [
            (i, 1, 0.9) for i in postings if not (newcomer and i in career_only)][:limit])
        monkeypatch.setattr(Service, "get_requirements", lambda conn, i, version: [(i, *postings[i])])
        monkeypatch.setattr(Service, "find_posting_chunks", lambda conn, requirements, version_ids: requirements)

        def analyze(requirements, chunks, career, skills):
            if requirements[0][0] in failed:
                raise RuntimeError("Gemini 실패")
            return [], 0, 1, 0.0

        monkeypatch.setattr(Service, "analyze_posting", analyze)
        run.response = Service.recommend_postings([1], list(shown))
        return {result["posting_id"] for result in run.response["results"]}

    return run


def test_recommendation_skips_mismatch_and_fills_five(recommend):
    postings = {i: ("REQUIRED", "경력 2년 이상" if i <= 3 else "Java 개발 경험") for i in range(1, 11)}
    assert recommend(postings, "경력\n신입") == {4, 5, 6, 7, 8}


def test_recommendation_keeps_preferred_and_unknown(recommend):
    assert recommend({1: ("PREFERRED", "경력 3년 이상 우대")}, "경력\n신입") == {1}
    assert recommend({1: ("REQUIRED", "경력 3년 이상")}, "2021.03 ~ 재직중 경력 기술") == {1}


def test_newcomer_skips_career_only_posting_but_experienced_gets_both(recommend):
    postings = {1: ("REQUIRED", "Java 개발 경험"), 2: ("REQUIRED", "Java 개발 경험")}
    assert recommend(postings, "경력\n신입", career_only={2}) == {1}
    assert recommend(postings, "총 경력 3년", career_only={2}) == {1, 2}
    assert recommend(postings, "2021.03 ~ 재직중 경력 기술", career_only={2}) == {1, 2}


def test_recommendation_can_be_empty(recommend):
    assert recommend({1: ("REQUIRED", "경력 3년 이상")}, "경력\n신입") == set()


def test_recommend_more_continues_after_shown(recommend):
    """보여준 공고를 뺀 다음 5개를 주고, 가까운 15개까지만 이어 간다."""
    postings = {i: ("REQUIRED", "경력 2년 이상" if i == 2 else "Java 개발 경험") for i in range(1, 21)}
    assert recommend(postings, "경력\n신입") == {1, 3, 4, 5, 6}
    assert recommend.response["has_more"] is True
    assert recommend(postings, "경력\n신입", shown=[1, 3, 4, 5, 6]) == {7, 8, 9, 10, 11}
    assert recommend.response["has_more"] is True
    assert recommend(postings, "경력\n신입", shown=[1, *range(3, 12)]) == {12, 13, 14, 15, 16}
    assert recommend.response["has_more"] is False


def test_recommend_more_retries_failed_posting(recommend):
    """판정에 실패한 공고는 보여준 적이 없으므로 다음 요청에서 다시 판정한다."""
    postings = {i: ("REQUIRED", "Java 개발 경험") for i in range(1, 6)}
    assert recommend(postings, "총 경력 3년", failed={3}) == {1, 2, 4, 5}
    assert recommend.response["has_more"] is True
    assert recommend(postings, "총 경력 3년", shown=[1, 2, 4, 5]) == {3}
    assert recommend.response["has_more"] is False
