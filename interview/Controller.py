"""모의 면접 API 엔드포인트 (Spring -> AI 서버)."""

from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field, PositiveInt

from core.gemini import GeminiError
from interview import Service, Voice

router = APIRouter(prefix="/interview", tags=["interview"])

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # Spring의 업로드 한도와 같다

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


class SpeechRequest(BaseModel):
    text: Text


class Transcription(BaseModel):
    text: str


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


# 질문을 읽은 음성을 WAV 파일 그대로 돌려준다.
@router.post("/speech", response_class=Response)
async def speech(req: SpeechRequest) -> Response:
    try:
        return Response(await Voice.speak(req.text), media_type="audio/wav")
    except GeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


# 녹음 파일을 본문에 그대로 받아 글로 바꾼다.
@router.post("/transcription", response_model=Transcription)
async def transcription(request: Request, content_type: Annotated[str, Header()]) -> Transcription:
    mime_type = content_type.split(";")[0].strip().lower()
    if not mime_type.startswith("audio/"):
        raise HTTPException(status_code=415, detail="녹음 파일만 받아쓸 수 있어요.")
    audio = await request.body()
    if not audio:
        raise HTTPException(status_code=400, detail="녹음된 내용이 없어요.")
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="10MB 이하 녹음만 받아쓸 수 있어요.")
    try:
        return Transcription(text=await Voice.transcribe(audio, mime_type))
    except GeminiError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
