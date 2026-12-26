"""모의 면접 음성 — 전용 모델로 부르고 음성 · 글을 그대로 돌려주는지 본다. (DB · Gemini 없이)"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.genai import types

from core.gemini import GeminiError
from interview import Repository, Voice
from interview.Controller import MAX_AUDIO_BYTES, router

app = FastAPI()
app.include_router(router)
client = TestClient(app)


def response(*parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(parts=list(parts)))])


@pytest.fixture
def gemini(monkeypatch):
    """부른 내용은 calls에 쌓이고 answer를 돌려준다. 예외를 넣으면 실패한 것으로 본다."""
    state = {"calls": [], "answer": None}

    def fake(contents, config, *, models, timeout):
        state["calls"].append((contents, config, models))
        if isinstance(state["answer"], Exception):
            raise state["answer"]
        return state["answer"]

    monkeypatch.setattr(Voice, "generate", fake)
    monkeypatch.setattr(Repository, "load_technologies", lambda: ["JPA"])
    monkeypatch.setattr(Repository, "load_terms", lambda: ["LPUSH"])
    return state


def transcribe(audio=b"audio", content_type="audio/webm"):
    return client.post("/interview/transcription", content=audio, headers={"Content-Type": content_type})


def test_질문을_읽은_음성을_그대로_돌려준다(gemini):
    gemini["answer"] = response(types.Part.from_bytes(data=b"RIFF", mime_type="audio/wav"))
    result = client.post("/interview/speech", json={"text": "질문"})
    assert (result.status_code, result.headers["content-type"], result.content) == (200, "audio/wav", b"RIFF")
    contents, config, models = gemini["calls"][0]
    assert (contents, models) == ("질문", Voice.SPEECH_MODELS)
    assert config.http_options.api_version == "v1beta"


@pytest.mark.parametrize("answer", [response(), response(types.Part(text="글")), GeminiError("실패")])
def test_음성을_만들지_못하면_502(gemini, answer):
    gemini["answer"] = answer
    assert client.post("/interview/speech", json={"text": "질문"}).status_code == 502


def test_녹음을_기술_용어와_함께_보내_받아쓴다(gemini):
    gemini["answer"] = response(types.Part(text=" JPA를 "), types.Part(text="썼어요. "))
    assert transcribe(content_type="audio/webm;codecs=opus").json() == {"text": "JPA를 썼어요."}
    contents, config, models = gemini["calls"][0]
    assert (contents[0].inline_data.data, contents[0].inline_data.mime_type) == (b"audio", "audio/webm")
    assert config.audio_transcription_config.custom_vocabulary == ["JPA", "LPUSH"]
    assert models == Voice.TRANSCRIBE_MODELS


@pytest.mark.parametrize("answer", [response(), types.GenerateContentResponse(candidates=[types.Candidate()])])
def test_말소리가_없으면_빈_글(gemini, answer):
    gemini["answer"] = answer
    assert transcribe().json() == {"text": ""}


def test_녹음이_아니거나_비었거나_너무_크면_거절한다(gemini):
    assert transcribe(content_type="image/png").status_code == 415
    assert transcribe(audio=b"").status_code == 400
    assert transcribe(audio=b"0" * (MAX_AUDIO_BYTES + 1)).status_code == 413
    assert gemini["calls"] == []


def test_받아쓰지_못하면_502(gemini):
    gemini["answer"] = GeminiError("실패")
    assert transcribe().status_code == 502
