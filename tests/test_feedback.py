import asyncio

import pytest

from feedback import Service as feedback
from feedback.Service import (
    Experience,
    JobPosting,
    QuestionInput,
    _LLMCheck,
    _LLMEdit,
    _LLMResult,
    Verdict,
    build_suggestions,
    join_wrapped_lines,
    split_sentences,
)

SENTENCES = ["졸업 프로젝트에서 Spring으로 예약 API를 만들었습니다.", "응답 시간을 1.2초에서 0.3초로 줄였습니다.", "팀원들과 소통도 잘했습니다."]


def edit(before: str, after: str, **extra) -> _LLMEdit:
    values = dict(insert_after="", reason_type="SUPPLEMENT", keyword="", title="제목", evidence_id="answer")
    return _LLMEdit(before=before, after=after, **{**values, **extra})


def kept(*edits: _LLMEdit, experiences: list[Experience] = ()) -> list[str | None]:
    return [s.after_text for s in build_suggestions(list(edits), SENTENCES, list(experiences))[0]]


@pytest.mark.parametrize(
    "after",
    [
        "팀원들과 Git으로 협업했습니다.",  # 원문에 없는 기술
        "팀원들과 소통해 개발 기간을 30% 줄였습니다.",  # 원문에 없는 수치
        "팀원 3명과 소통했습니다.",
    ],
)
def test_원문에_없는_기술명과_수치를_넣은_문장은_버린다(after):
    assert kept(edit(SENTENCES[2], after)) == []


def test_다른_문장의_사실을_연결한_문장은_남긴다():
    after = "Spring으로 예약 API를 만들며 팀원들과 소통했습니다."
    assert kept(edit(SENTENCES[2], after)) == [after]


def test_경험_공간_기록에_있는_기술은_쓸_수_있다():
    after = "팀원들과 Git으로 협업했습니다."
    record = Experience(id="exp-1", source="GitHub", content="Git 브랜치 전략으로 협업")
    assert kept(edit(SENTENCES[2], after), experiences=[record]) == [after]


def test_한_자리_수치를_지우거나_띄어쓰기만_바꾼_문장은_버린다():
    sentences = ["중복 알림을 0건으로 줄였습니다."]
    edits = [edit(sentences[0], "중복 알림을 줄였습니다."), edit(sentences[0], "중복알림을 0건으로 줄였습니다")]
    assert build_suggestions(edits, sentences, [])[0] == []


def test_PDF에서_끊긴_줄을_한_문장으로_이어_붙인다():
    text = (
        "2. 협업 경험\n\n\n"
        "물류 인턴으로 일하며 배송 상태 이벤트 하나가 늦게 처리되면 정산까지 영향을 받는다는 것을 처음 체\n\n\n"
        "감했습니다. 이후 매주 API 변경 사항을 한 페이지로 정리해서 팀원들에게 공유하고,\n"
        "목업을 먼저 배포했습니다.\n\n작성자 : 홍길동"
    )
    assert split_sentences(join_wrapped_lines(text)) == [
        "2. 협업 경험",
        "물류 인턴으로 일하며 배송 상태 이벤트 하나가 늦게 처리되면 정산까지 영향을 받는다는 것을 처음 체감했습니다.",
        "이후 매주 API 변경 사항을 한 페이지로 정리해서 팀원들에게 공유하고, 목업을 먼저 배포했습니다.",
        "작성자 : 홍길동",
    ]


def test_짧은_줄은_이어_붙이지_않는다():
    text = "저는 개발자입니다\n협업을 좋아합니다"
    assert join_wrapped_lines(text) == text


def review(monkeypatch, *answers):
    """Gemini 답을 순서대로 돌려주고, 결과와 호출 횟수를 반환한다."""
    calls = []

    async def fake_call(contents, timeout=None):
        answer = answers[len(calls)]
        calls.append(contents)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(feedback, "_call_gemini", fake_call)
    question = QuestionInput(id="q1", question="자기소개", answer=" ".join(SENTENCES))
    result = asyncio.run(feedback.review_question(question, JobPosting(required=["협업"]), []))
    return result, len(calls)


CHECK = _LLMCheck(keyword="협업", verdict=Verdict.NEEDS_WORK, quote=SENTENCES[2], missing_parts=["RESULT"], feedback="결과를 추가하세요")
GOOD_EDIT = edit(SENTENCES[2], "예약 API를 만들며 팀원들과 소통했습니다.")


def test_추천_문장이_있으면_한_번만_요청한다(monkeypatch):
    result, calls = review(monkeypatch, _LLMResult(checks=[CHECK], edits=[GOOD_EDIT]))
    assert (len(result.suggestions), calls) == (1, 1)


def test_추천_문장이_없으면_첨삭만_한_번_더_요청한다(monkeypatch):
    result, calls = review(monkeypatch, _LLMResult(checks=[CHECK], edits=[]), _LLMResult(checks=[], edits=[GOOD_EDIT]))
    assert (len(result.suggestions), calls) == (1, 2)
    assert result.requirements[0].feedback == "결과를 추가하세요"


def test_다시_요청한_첨삭이_실패해도_요건_판정은_돌려준다(monkeypatch):
    result, calls = review(monkeypatch, _LLMResult(checks=[CHECK], edits=[]), feedback.FeedbackServiceError("busy"))
    assert (result.suggestions, calls) == ([], 2)
    assert result.requirements[0].feedback == "결과를 추가하세요"
