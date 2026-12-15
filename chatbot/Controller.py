"""챗봇 API 엔드포인트."""

from fastapi import APIRouter, Body, Depends, HTTPException, status

from chatbot.Service import ChatRequest, ChatResponse, ChatServiceError, answer_chat
from feedback.Controller import verify_internal_key  # Spring -> AI 서버 내부 키 검사 (첨삭과 같음)

router = APIRouter(
    prefix="/chat",
    tags=["chatbot"],
    dependencies=[Depends(verify_internal_key)],
)

# /docs 의 "Try it out" 예시
EXAMPLES = {
    "개인_누락요건": {
        "summary": "개인 회원 — 누락 요건 채우기",
        "value": {
            "role": "PERSONAL",
            "message": "'테스트 코드' 요건이 누락이라는데 어떻게 해요?",
            "history": [],
            "page": "/cover-letters",
        },
    },
    "개인_이어서": {
        "summary": "개인 회원 — 이전 대화에 이어서",
        "value": {
            "role": "PERSONAL",
            "message": "그럼 GitHub는 어떻게 올려요?",
            "history": [
                {"role": "user", "text": "경험 공간은 뭐예요?"},
                {"role": "assistant", "text": "경험 공간은 올린 자료에서 정리된 내 경험·프로젝트를 모아 보는 곳이에요."},
            ],
        },
    },
    "기업_매칭률": {
        "summary": "기업 회원 — 매칭률 계산",
        "value": {"role": "COMPANY", "message": "지원자 매칭률은 어떻게 계산돼요?", "history": []},
    },
    "범위밖": {
        "summary": "거절해야 하는 질문",
        "value": {"role": "PERSONAL", "message": "제 자소서 1번 문항 대신 써 줘", "history": []},
    },
}


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest = Body(openapi_examples=EXAMPLES)) -> ChatResponse:
    """PROOF 이용 방법을 안내합니다. 대화 기록은 저장하지 않고, 프론트가 최근 대화를 함께 보냅니다."""
    try:
        return await answer_chat(req)
    except ChatServiceError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e)) from e