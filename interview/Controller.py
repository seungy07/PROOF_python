"""모의 면접 API 엔드포인트 (Spring -> AI 서버)."""

from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, PositiveInt

from core.gemini import GeminiError
from interview import Service

router = APIRouter(prefix="/interview", tags=["interview"])

Text = Annotated[str, Field(min_length=1)]


class QuestionsRequest(BaseModel):
    version_ids: list[PositiveInt] = Field(min_length=1)
    posting_id: PositiveInt
    posting_version: PositiveInt
    count: int = Field(ge=1, le=10)


class GradeRequest(BaseModel):
    question: Text
    reference_answer: Text
    key_points: list[Text] = Field(min_length=1)
    answer: Text
    need_follow_up: bool


class FeedbackRequest(BaseModel):
    turns: list[Service.FeedbackTurn] = Field(min_length=1)


# 자기소개서와 포트폴리오의 기술에 맞는 질문을 고르고 자료에 맞게 바꾼다.
@router.post("/questions", response_model=Service.Questions)
async def questions(req: QuestionsRequest) -> Service.Questions:
    try:
        return await Service.create_questions(req.version_ids, req.posting_id, req.posting_version, req.count)
    except Service.TextMissing as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Service.QuestionMissing as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except GeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


# 채점 기준마다 판정하고, 부족하면 꼬리 질문을 함께 만든다.
@router.post("/grade", response_model=Service.Grade)
async def grade(req: GradeRequest) -> Service.Grade:
    try:
        return await Service.grade_answer(
            req.question, req.reference_answer, req.key_points, req.answer, req.need_follow_up
        )
    except GeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


# 면접이 끝난 뒤 문답별 피드백과 총평을 쓴다.
@router.post("/feedback", response_model=Service.Feedback)
async def feedback(req: FeedbackRequest) -> Service.Feedback:
    try:
        return await Service.write_feedback(req.turns)
    except GeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
