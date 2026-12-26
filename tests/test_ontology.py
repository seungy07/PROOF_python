"""온톨로지가 자료에 없는 기술의 충족만 누락으로 바꾸는지 확인한다. (DB · Gemini 없이)"""

from concurrent.futures import ThreadPoolExecutor

import pytest
from pyshacl import validate
from rdflib import Graph

from rag import skill_ontology, utils

SHAPES = skill_ontology.ONTOLOGY_PATH.with_name("shapes.ttl")


def is_unsupported(resume, content, quote=""):
    skills = skill_ontology.infer_skills([(1, resume)])
    return skill_ontology.find_unsupported(skills, {10: (content, quote)}) == {10}


@pytest.mark.parametrize(("resume", "content"), [
    ("Docker로 서버를 배포했습니다.", "Docker, Kubernetes 기반 배포 경험"),
    ("Python으로 크롤러를 만들었습니다.", "Java 개발 경험"),
    ("JavaScript로 화면을 만들었습니다.", "Java 개발 경험"),
    ("JavaScript로 화면을 만들었습니다.", "React 개발 경험"),
    ("Docker로 서버를 배포했습니다.", "Kafka 등 메시지 큐 활용 경험"),
    ("Docker로 서버를 배포했습니다.", "MySQL 또는 PostgreSQL 사용 경험"),
])
def test_missing_skill_is_unsupported(resume, content):
    assert is_unsupported(resume, content)


@pytest.mark.parametrize(("resume", "content"), [
    ("Spring Boot로 주문 API를 개발했습니다.", "Java 개발 경험"),
    ("spring-boot-starter-web", "Spring Boot 개발 경험"),
    ("EKS에 서비스를 배포했습니다.", "AWS, Kubernetes 운영 경험"),
    ("집계 SQL로 주간 지표를 만들었습니다.", "관계형 데이터베이스에 대한 이해"),
    ("Pull Request 120건을 검토했습니다.", "Git을 이용한 협업 경험"),
    ("RabbitMQ로 알림을 보냈습니다.", "Kafka 등 메시지 큐 활용 경험"),
    ("PostgreSQL을 썼습니다.", "MySQL 또는 PostgreSQL 사용 경험"),
    ("관계형 데이터베이스를 설계했습니다.", "관계형 데이터베이스 설계 경험"),
    ("CI/CD 파이프라인을 구축했습니다.", "GitHub Actions 등 CI/CD 구축 경험"),
    ("MongoDB를 썼습니다.", "MySQL, PostgreSQL 또는 MongoDB 사용 경험"),
    ("Java로 개발했습니다.", "Java, Kotlin 중 하나 이상 사용 경험"),
    ("Java로 개발했습니다.", "Java/Kotlin 개발 경험"),
    ("RabbitMQ로 알림을 보냈습니다.", "Kafka와 같은 메시지 큐 경험"),
    ("MySQL을 썼습니다.", "MySQL, PostgreSQL 같은 RDBMS 경험"),
    ("ReactJS로 화면을 개발했습니다.", "React로 웹 서비스를 개발해 본 경험"),
])
def test_inferred_skill_is_supported(resume, content):
    assert not is_unsupported(resume, content)


@pytest.mark.parametrize("content", [
    "성실하고 책임감 있는 분",
    "Rust 개발 경험",
    "Kafka 또는 Pulsar 사용 경험",
    "Java 개발 경험 또는 관련 학과 졸업",
    "Java 개발 경험, Kotlin 경험자 우대",
    "SNS 로그인 구현 경험",
])
def test_unreadable_requirement_keeps_gemini(content):
    """기술 이름이 없거나, 목록에 없는 기술이나 기술이 아닌 선택지가 있으면 판단하지 않는다."""
    assert not is_unsupported("요리를 했습니다.", content)


def test_unknown_product_in_quote_keeps_gemini():
    """목록에 없는 제품이라도 물어본 종류일 수 있으면 Gemini 판정을 둔다."""
    quote = "Tibero에 주문 내역을 저장했습니다."
    assert not is_unsupported(quote, "관계형 데이터베이스 사용 경험", quote)
    assert is_unsupported("엑셀에 저장했습니다.", "관계형 데이터베이스 사용 경험", "엑셀에 저장했습니다.")


@pytest.fixture
def analyze(monkeypatch):
    def run(judged, resume, career=None):
        monkeypatch.setattr(utils, "judge_requirements", lambda *args: [
            utils.Judgement(requirement_no=i, verdict=verdict, quote=quote)
            for i, (_, verdict, quote) in enumerate(judged)])
        chunks = [(1, resume)]
        requirements = [(i, "REQUIRED", content) for i, (content, _, _) in enumerate(judged)]
        return utils.analyze_posting(requirements, chunks, career, skill_ontology.infer_skills(chunks))

    return run


def test_only_unsupported_confirmed_becomes_not_found(analyze):
    resume = "Spring Boot로 API를 개발했습니다."
    rows, matched, evaluated, rate = analyze([
        ("Java 개발 경험", "CONFIRMED", resume),
        ("Kubernetes 운영 경험", "CONFIRMED", resume),
        ("Kubernetes 운영 경험", "NEEDS_IMPROVEMENT", resume),
        ("Java 개발 경험", "NOT_FOUND", None),
    ], resume)
    # 누락에 근거 문장이 남으면 화면이 "경력 조건 안 맞음"으로 읽으므로 비운다.
    assert rows == [
        (0, "CONFIRMED", 1, resume), (1, "NOT_FOUND", None, None),
        (2, "NEEDS_IMPROVEMENT", 1, resume), (3, "NOT_FOUND", None, None),
    ]
    assert (matched, evaluated, rate) == (1, 4, 37.5)


def test_career_mismatch_comes_first(analyze):
    resume = "경력 신입"
    rows = analyze([("Kubernetes 실무 경력 3년 이상", "CONFIRMED", resume)], resume, (0, 1, resume))[0]
    assert rows == [(0, "NOT_FOUND", 1, resume)]


def test_off_keeps_gemini(analyze, monkeypatch):
    monkeypatch.setenv("ONTOLOGY_CHECK", "off")
    resume = "Docker로 배포했습니다."
    assert analyze([("Kubernetes 운영 경험", "CONFIRMED", resume)], resume)[0] == [(0, "CONFIRMED", 1, resume)]


def test_parallel_postings_share_skills():
    """추천은 공고 여러 건을 동시에 판정하면서 지원자 그래프 하나를 같이 읽는다."""
    skills = skill_ontology.infer_skills([(1, "Spring Boot로 API를 개발했습니다.")])
    items = {1: ("Java 개발 경험", ""), 2: ("Kubernetes 운영 경험", "")}
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda _: skill_ontology.find_unsupported(skills, items), range(20)))
    assert results == [{2}] * 20


def check_shapes(graph):
    return validate(graph, shacl_graph=Graph().parse(SHAPES), inference="none")


def test_ontology_and_generated_data_fit_shapes():
    graph = Graph()
    graph += skill_ontology.BASE
    skill_ontology.add_applicant(graph, [(1, "Spring Boot와 MySQL로 개발했습니다.")])
    skill_ontology.add_requirement(graph, 1, skill_ontology.parse_requirement("Java, Kafka 등 활용 경험"))
    conforms, _, report = check_shapes(graph)
    assert conforms, report


@pytest.mark.parametrize("broken", [
    ":Rust a :Language .",
    ':Rust a :Language ; rdfs:label "Rust" ; :basedOn :Unregistered .',
    ':Rust a :Language ; rdfs:label "java" .',
    ":Java :basedOn :SpringBoot .",
    ":condition1 a :Condition .",
    ":requirement1 a :Requirement .",
])
def test_shapes_catch_broken_data(broken):
    prefixes = "@prefix : <https://proof.local/onto#> . @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . "
    assert not check_shapes(skill_ontology.BASE + Graph().parse(data=prefixes + broken, format="turtle"))[0]
