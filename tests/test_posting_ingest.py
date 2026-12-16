"""공고 분석 — 요건을 얻지 못하면 저장하지 않고 502로 알리는지 확인한다. (DB · Gemini 없이)"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core import gemini
from embedding.controller.Controller import router
from embedding.service import Service

app = FastAPI()
app.include_router(router)
client = TestClient(app)
REQUEST = {"posting_id": 1, "posting_version": 1}


@pytest.fixture
def saved(monkeypatch):
    calls = []
    monkeypatch.setattr(Service, "load_posting_snapshot", lambda posting_id: (1, "필수: Java 개발 경험"))
    monkeypatch.setattr(Service, "save_posting", lambda *args: calls.append(args))
    return calls


def test_saves_requirements(saved, monkeypatch):
    requirement = Service.Requirement(kind="REQUIRED", content="Java 개발 경험", keyword="Java", source_text="필수: Java 개발 경험")
    monkeypatch.setattr(gemini, "generate", lambda *args, **kwargs: SimpleNamespace(parsed=[requirement]))
    response = client.post("/embedding/postings", json=REQUEST)
    assert response.status_code == 200
    assert response.json() == {"공고버전": 1, "요건수": 1}
    assert len(saved) == 1


@pytest.mark.parametrize("parsed", [None, []])
def test_does_not_save_without_requirements(saved, monkeypatch, parsed):
    monkeypatch.setattr(gemini, "generate", lambda *args, **kwargs: SimpleNamespace(parsed=parsed))
    assert client.post("/embedding/postings", json=REQUEST).status_code == 502
    assert saved == []


def test_does_not_save_when_gemini_fails(saved, monkeypatch):
    def fail(*args, **kwargs):
        raise gemini.GeminiError("test")

    monkeypatch.setattr(gemini, "generate", fail)
    assert client.post("/embedding/postings", json=REQUEST).status_code == 502
    assert saved == []
