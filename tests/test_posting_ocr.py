"""채용공고 OCR — Gemini 없이 값 정리 · 엔드포인트 검사만 확인한다."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

import ocr.Controller as controller
from ocr.Service import PostingExtraction, _PostingLLMResult, normalize_posting

app = FastAPI()
app.include_router(controller.router)
client = TestClient(app)
URL = "/ocr/posting"


def test_normalize_posting_formats_values():
    r = normalize_posting(_PostingLLMResult(
        isJobPosting=True, title=" 백엔드 개발자 채용 ", jobCategory="백엔드", careerLevel="신입",
        employmentType="정규직", location="서울 성수", closeAt="2026.12.31 18:00",
        sourceUrl="https://example.com/apply", keywords=["Spring Boot", "JPA", "JPA", " ", "A,B"],
        description="  모집 부문\n\n백엔드  "))
    assert r == PostingExtraction(
        title="백엔드 개발자 채용", jobCategory="백엔드", careerLevel="신입", employmentType="정규직",
        location="서울 성수", closeAt="2026-12-31T18:00:00", sourceUrl="https://example.com/apply",
        keywords="Spring Boot, JPA, A B", description="모집 부문\n\n백엔드")


def test_normalize_posting_drops_wrong_values():
    r = normalize_posting(_PostingLLMResult(isJobPosting=True, closeAt="2026-02-30", sourceUrl="지원서 접수"))
    assert r.closeAt is None and r.sourceUrl is None
    assert normalize_posting(_PostingLLMResult(isJobPosting=True, closeAt="2026-12-31")).closeAt == "2026-12-31T23:59:59"
    assert normalize_posting(_PostingLLMResult(isJobPosting=True, keywords=["a" * 600])).keywords is None


def test_normalize_not_posting_returns_nulls():
    assert normalize_posting(_PostingLLMResult(isJobPosting=False, title="영수증")) == PostingExtraction()


def test_posting_endpoint_reads_file(monkeypatch):
    seen = {}

    async def fake_read(data, mime_type):
        seen.update(data=data, mime_type=mime_type)
        return PostingExtraction(title="백엔드 채용")

    monkeypatch.setattr(controller, "read_posting", fake_read)
    res = client.post(URL, content=b"\x89PNG", headers={"Content-Type": "image/png"})
    assert res.status_code == 200
    assert res.json()["title"] == "백엔드 채용"
    assert seen == {"data": b"\x89PNG", "mime_type": "image/png"}


def test_posting_endpoint_rejects_wrong_type_and_empty():
    assert client.post(URL, content=b"abc", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post(URL, content=b"", headers={"Content-Type": "application/pdf"}).status_code == 400
