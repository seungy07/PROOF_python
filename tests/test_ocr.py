"""사업자등록증 OCR — Gemini 없이 값 정리 · 엔드포인트 검사만 확인한다."""

from datetime import date, timedelta

from fastapi import FastAPI
from fastapi.testclient import TestClient

import ocr.Controller as controller
from ocr.Service import BusinessRegistrationOcr, _LLMResult, normalize

# AppStart 전체를 띄우면 임베딩 모델까지 올라와 느리므로 OCR 라우터만 띄운다
app = FastAPI()
app.include_router(controller.router)
client = TestClient(app)
URL = "/ocr/business-registration"


def test_normalize_formats_values():
    r = normalize(_LLMResult(isBusinessRegistration=True, companyName=" 테스트랩스 ",
                             businessRegNo="2148812345", representativeName="홍길동", openDate="2020.01.05"))
    assert r == BusinessRegistrationOcr(companyName="테스트랩스", businessRegNo="214-88-12345",
                                        representativeName="홍길동", openDate="2020-01-05")


def test_normalize_drops_wrong_values():
    future = (date.today() + timedelta(days=1)).isoformat()
    r = normalize(_LLMResult(isBusinessRegistration=True, companyName="", businessRegNo="123-45-678",
                             representativeName=None, openDate=future))
    assert r == BusinessRegistrationOcr()
    assert normalize(_LLMResult(isBusinessRegistration=True, openDate="2020-02-30")).openDate is None


def test_normalize_drops_other_representatives():
    for raw in ["홍길동 외 1명", "홍길동외2인", " 홍길동 외 12 명 "]:
        assert normalize(_LLMResult(isBusinessRegistration=True, representativeName=raw)).representativeName == "홍길동"
    assert normalize(_LLMResult(isBusinessRegistration=True, representativeName="외길동")).representativeName == "외길동"


def test_normalize_not_certificate_returns_nulls():
    r = normalize(_LLMResult(isBusinessRegistration=False, companyName="아무 회사", businessRegNo="2148812345"))
    assert r == BusinessRegistrationOcr()


def test_endpoint_reads_file(monkeypatch):
    seen = {}

    async def fake_read(data, mime_type):
        seen.update(data=data, mime_type=mime_type)
        return BusinessRegistrationOcr(businessRegNo="214-88-12345")

    monkeypatch.setattr(controller, "read_business_registration", fake_read)
    res = client.post(URL, content=b"%PDF-1.4", headers={"Content-Type": "application/pdf"})
    assert res.status_code == 200
    assert res.json()["businessRegNo"] == "214-88-12345"
    assert seen == {"data": b"%PDF-1.4", "mime_type": "application/pdf"}


def test_endpoint_rejects_wrong_type_and_empty():
    assert client.post(URL, content=b"abc", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post(URL, content=b"", headers={"Content-Type": "image/png"}).status_code == 400
