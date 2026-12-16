"""첨삭 · 챗봇 · 사업자등록증이 공통 Gemini 코드를 쓰고, Spring보다 먼저 응답을 끝내는지 확인한다."""

import asyncio

import pytest

import chatbot.Service as chatbot
import feedback.Service as feedback
import ocr.Service as ocr
from core import gemini

CASES = [
    (lambda: feedback._call_gemini("질문"), feedback.FeedbackServiceError, 120, 3),
    (lambda: chatbot._call_gemini("지시", []), chatbot.ChatServiceError, 60, 3),
    (lambda: ocr.read_business_registration(b"%PDF-", "application/pdf"), ocr.OcrServiceError, 30, 1),
]


@pytest.mark.parametrize("call, error, spring_timeout, attempts", CASES)
def test_실패는_기능별_오류로_바꾸고_Spring보다_먼저_끝낸다(monkeypatch, call, error, spring_timeout, attempts):
    used = {}

    def fail(contents, config, *, attempts, timeout):
        used.update(attempts=attempts, timeout=timeout)
        raise gemini.GeminiBusy("AI 요청이 많아요.")

    monkeypatch.setattr(gemini, "generate", fail)
    with pytest.raises(error, match="AI 요청이 많아요"):
        asyncio.run(call())
    assert used["timeout"] < spring_timeout
    assert used["attempts"] == attempts


def test_첨삭_재요청은_남은_시간이_없으면_하지_않는다(monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda *args, **kwargs: pytest.fail("호출하면 안 됨"))
    assert asyncio.run(feedback._retry_edits("질문", timeout=5)) == []
