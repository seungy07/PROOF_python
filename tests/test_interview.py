"""모의 면접 — AI 답을 그대로 믿지 않고 확인하는지 본다. (DB · Gemini · 임베딩 모델 없이)"""

import json
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.gemini import GeminiError
from interview import Repository, Service
from interview.Controller import router
from interview.import_questions import load_rows, to_row
from interview.Service import FoundKeyword, GradedPoint, JudgedPoint

app = FastAPI()
app.include_router(router)
client = TestClient(app)

SOURCES = {
    "COVER_LETTER": "스프링부트로 결제 서버를 만들었습니다.\nRedis를 캐시로 써서 조회를 줄였습니다.",
    "PORTFOLIO": "JPA의 N+1 문제를\nfetch join으로 해결했습니다.",
}
TECHNOLOGIES = ["C", "JPA", "Redis", "Spring Boot"]


def found(technology, keyword, sentence, source="COVER_LETTER"):
    return FoundKeyword(technology=technology, keyword=keyword, source=source, sentence=sentence)


def judged(index, verdict, quote="", note="설명"):
    return JudgedPoint(index=index, verdict=verdict, quote=quote, note=note)


def reply(monkeypatch, *answers):
    """Gemini가 차례로 돌려줄 답. 예외를 넣으면 실패한 것으로 본다."""
    remaining = list(answers)

    async def fake(contents, *, schema, **kwargs):
        answer = remaining.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return schema.model_validate(answer)

    monkeypatch.setattr(Service, "generate_parsed", fake)


# ---- 등록
def test_파일의_키워드를_채점_기준으로_저장한다():
    row = to_row({"id": "A", "technology": "C++", "question": "[C++] RAII란?", "answer": "답", "keywords": ["소멸자", "소멸자 "]})
    assert (row["code"], row["category"], row["question"]) == ("A", "C++", "RAII란?")
    assert (row["keywords"], row["key_points"]) == (["C++"], ["소멸자"])


def test_빈_값이나_겹치는_id는_등록하지_않는다(tmp_path):
    item = {"id": "A", "technology": "C", "question": "질문", "answer": "답", "keywords": ["기준"]}
    with pytest.raises(ValueError, match="A: 비어 있는 값 keywords"):
        to_row({**item, "keywords": [" "]})
    path = tmp_path / "q.json"
    path.write_text(json.dumps([item, item]), encoding="utf-8")
    with pytest.raises(ValueError, match="겹치는"):
        load_rows(path)


# ---- 키워드
def test_자료에_있는_문장과_준비된_기술만_남긴다():
    items = [
        found("spring boot", "스프링부트", "스프링부트로 결제 서버를 만들었습니다."),
        found("JPA", "JPA", "JPA의 N+1 문제를 fetch join으로 해결했습니다."),  # 줄바꿈이 달라도 찾고, 출처를 바로잡는다
        found("Redis", "Redis", "Redis로 분산 락을 구현했습니다."),  # 자료에 없는 문장
        found("Redis", "Memcached", "Redis를 캐시로 써서 조회를 줄였습니다."),  # 문장에 없는 키워드
        found("Kafka", "결제", "스프링부트로 결제 서버를 만들었습니다."),  # 질문이 없는 기술
    ]
    cleaned = Service.clean_keywords(items, SOURCES, TECHNOLOGIES)
    assert [(k.technology, k.source) for k in cleaned] == [("Spring Boot", "COVER_LETTER"), ("JPA", "PORTFOLIO")]


def test_공고에_나온_기술을_먼저_묻는다():
    items = [found("C", "C", "C"), found("Redis", "Redis", "Redis"), found("Spring Boot", "스프링부트", "스프링부트")]
    assert list(Service.group_by_technology(items, "CSS와 C++ 경험, 스프링부트 우대")) == ["Spring Boot", "C", "Redis"]


def test_기술마다_돌아가며_고르고_모자라면_있는_만큼만_고른다(monkeypatch):
    questions = {"JPA": [1, 2], "Redis": [3]}
    fake_model = SimpleNamespace(encode_query=lambda text: text)
    monkeypatch.setitem(sys.modules, "embedding.service.utils", SimpleNamespace(model=fake_model))
    monkeypatch.setattr(Repository, "find_questions", lambda technology, vector: [
        {"id": id, "question": "질문", "key_points": []} for id in questions[technology]])
    groups = Service.group_by_technology([found("JPA", "JPA", "JPA"), found("Redis", "Redis", "Redis")], "")

    assert [k.technology for k, _ in Service.pick_questions(groups, 2)] == ["JPA", "Redis"]
    assert sorted(q["id"] for _, q in Service.pick_questions(groups, 10)) == [1, 2, 3]


# ---- 질문 API
def prepare_questions(monkeypatch, sources=SOURCES):
    monkeypatch.setattr(Repository, "load_sources", lambda ids: sources)
    monkeypatch.setattr(Repository, "load_technologies", lambda: TECHNOLOGIES)
    monkeypatch.setattr(Repository, "load_posting_text", lambda *args: "")
    monkeypatch.setattr(Service, "pick_questions", lambda groups, count: [
        (keywords[0], {"id": index, "question": f"원래 질문 {index}", "key_points": ["즉시 로딩"]})
        for index, keywords in enumerate(groups.values(), 1)])


def ask():
    return client.post("/interview/questions", json={
        "version_ids": [1], "posting_id": 1, "posting_version": 1, "count": 2})


FOUND = {"items": [
    found("JPA", "JPA", "JPA의 N+1 문제를 fetch join으로 해결했습니다.").model_dump(),
    found("Redis", "Redis", "Redis를 캐시로 써서 조회를 줄였습니다.").model_dump(),
]}


def test_자료에_맞게_바꾸고_답을_알려_주면_원래_질문을_쓴다(monkeypatch):
    prepare_questions(monkeypatch)
    reply(monkeypatch, FOUND, {"items": [
        {"index": 0, "question": "JPA를 쓰셨는데 이유가 무엇인가요?"}, {"index": 1, "question": "즉시  로딩을 아시나요?"}]})
    body = ask().json()
    assert body["questions"] == [
        {"question_id": 1, "text": "JPA를 쓰셨는데 이유가 무엇인가요?"}, {"question_id": 2, "text": "원래 질문 2"}]
    assert body["keywords"][0]["source"] == "PORTFOLIO"
    assert body["notice"] is None


def test_질문을_바꾸지_못해도_원래_질문으로_진행한다(monkeypatch):
    prepare_questions(monkeypatch, {**SOURCES, "COVER_LETTER": ""})
    reply(monkeypatch, FOUND, GeminiError("실패"))
    body = ask().json()
    assert [q["text"] for q in body["questions"]] == ["원래 질문 1"]
    assert "자기소개서를 찾지 못해" in body["notice"]


@pytest.mark.parametrize(("sources", "answer", "status"), [
    ({"COVER_LETTER": "", "PORTFOLIO": ""}, None, 404),
    (SOURCES, {"items": []}, 409),
    (SOURCES, GeminiError("실패"), 502),
])
def test_질문을_만들_수_없으면_이유를_알린다(monkeypatch, sources, answer, status):
    prepare_questions(monkeypatch, sources)
    reply(monkeypatch, answer)
    response = ask()
    assert response.status_code == status
    assert response.json()["detail"]


# ---- 채점
def test_답변에_근거가_없는_판정은_낮춘다():
    points = Service.clean_points([
        judged(0, "MET", "쿼리가 한 번"), judged(1, "MET", "없는 말"), judged(2, "PARTIAL", ""),
        judged(3, "WRONG", "없는 말"), judged(4, "MET", "쿼리가 … 나갑니다."),
    ], 5, "조회 쿼리가  한 번 나가고 추가 쿼리가 나갑니다")
    assert [p.verdict for p in points] == ["MET", "PARTIAL", "MISSING", "MISSING", "MET"]
    assert points[1].quote is None and points[1].note is None


def test_맞는_다른_방법은_틀린_답으로_보지_않는다():
    points = [judged(0, "WRONG", "Sorted Set")]
    assert Service.clean_points(points, 1, "Sorted Set을 써요")[0].verdict == "WRONG"
    assert Service.clean_points(points, 1, "Sorted Set을 써요", valid_other=True)[0].verdict == "PARTIAL"


def test_빠진_기준이_있는_채점은_쓰지_않는다():
    with pytest.raises(GeminiError):
        Service.clean_points([judged(0, "MISSING")], 2, "답")


def test_꼬리_질문은_정답을_알려_주지_않는다():
    points = [GradedPoint(verdict="MET"), GradedPoint(verdict="MISSING")]
    keys = ["지연 로딩", "페치 조인"]
    assert Service.clean_follow_up("페치조인은요?", points, keys, "질문") == Service.DEFAULT_FOLLOW_UP
    assert Service.clean_follow_up("어떻게 줄이나요?", points, keys, "질문") == "어떻게 줄이나요?"
    assert Service.clean_follow_up("더 있나요?", points[:1], keys[:1], "질문") is None


@pytest.mark.parametrize("need_follow_up", [True, False])
def test_채점_API(monkeypatch, need_follow_up):
    reply(monkeypatch, {"review": "확인", "approach": "SAME", "points": [judged(0, "PARTIAL", "느려요").model_dump()], "follow_up": "왜 느린가요?"})
    response = client.post("/interview/grade", json={
        "question": "질문", "reference_answer": "답", "key_points": ["추가 조회"], "answer": "느려요",
        "need_follow_up": need_follow_up})
    assert response.json() == {
        "points": [{"verdict": "PARTIAL", "quote": "느려요", "note": "설명"}],
        "follow_up": "왜 느린가요?" if need_follow_up else None}


# ---- 피드백
def test_피드백은_문답_순서와_개수를_맞춘다(monkeypatch):
    turn = {"category": "JPA", "question": "질문", "reference_answer": "답", "answer": "답변",
            "points": [{"point": "기준", "verdict": "MISSING", "quote": None, "note": None}],
            "follow_up_question": None, "follow_up_answer": None}
    reply(monkeypatch, {"items": [{"index": 1, "feedback": "좋아요", "improved_answer": "예시"}], "overall": "총평"})
    response = client.post("/interview/feedback", json={"turns": [turn, turn]})
    assert response.json() == {"overall": "총평", "items": [
        {"feedback": None, "improved_answer": None}, {"feedback": "좋아요", "improved_answer": "예시"}]}
