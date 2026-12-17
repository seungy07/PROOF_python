"""경험 공간 — 자료에 없는 기술과 수치를 빼는지 확인한다. (DB · Gemini 없이)"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import gemini
from experience import Service
from experience.Controller import router
from experience.Service import ExperienceField, ExperienceItem, clean_items

app = FastAPI()
app.include_router(router)
client = TestClient(app)

TEXT = "Q-Flow 제조 모니터링. Spring Boot, JPA 사용. 중복 저장 1,200건을 0건으로 줄였다."


def field(type, content):
    return ExperienceField(type=type, content=content)


def test_자료에_없는_기술과_수치는_뺀다():
    items = [ExperienceItem(title=" Q-Flow ", summary="사용자 500명 서비스", fields=[
        field("SKILLS", "SpringBoot, JPA, Kafka, JPA"),
        field("RESULT", "중복 1200건을 0건으로 줄였다"),
        field("RESULT", "두 번째 성과"),
        field("ROLE", "3인 팀 백엔드"),
    ])]

    [item] = clean_items(items, TEXT)
    assert (item.title, item.summary) == ("Q-Flow", "")
    assert [(f.type, f.content) for f in item.fields] == [
        ("SKILLS", "SpringBoot, JPA"), ("RESULT", "중복 1200건을 0건으로 줄였다")]


def test_제목이나_세부_내용이_없는_항목은_뺀다():
    items = [ExperienceItem(title=" ", fields=[field("ROLE", "백엔드")]), ExperienceItem(title="Q-Flow")]
    assert clean_items(items, TEXT) == []


def test_자료를_경험별로_돌려준다(monkeypatch):
    parsed = [ExperienceItem(title="Q-Flow", fields=[field("DESCRIPTION", "제조 모니터링")])]
    monkeypatch.setattr(Service, "load_version_text", lambda version_id: TEXT)
    monkeypatch.setattr(gemini, "generate", lambda *args, **kwargs: SimpleNamespace(parsed=parsed))

    response = client.post("/experience/extract", json={"version_id": 1})
    assert response.status_code == 200
    assert response.json()["items"][0]["title"] == "Q-Flow"


@pytest.mark.parametrize(("text", "status"), [("", 404), (TEXT, 502)])
def test_글이_없거나_Gemini가_실패하면_오류를_알린다(monkeypatch, text, status):
    def fail(*args, **kwargs):
        raise gemini.GeminiError("test")

    monkeypatch.setattr(Service, "load_version_text", lambda version_id: text)
    monkeypatch.setattr(gemini, "generate", fail)
    assert client.post("/experience/extract", json={"version_id": 1}).status_code == status
