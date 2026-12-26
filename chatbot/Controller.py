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
    "개인_공고검색": {
        "summary": "개인 회원 — 공고 검색 (action: SEARCH_POSTINGS)",
        "value": {"role": "PERSONAL", "message": "백엔드 신입 공고 찾아 줘", "history": []},
    },
    "개인_지원내역": {
        "summary": "개인 회원 — 내 지원 내역 (action: MY_APPLICATIONS)",
        "value": {"role": "PERSONAL", "message": "내가 지원한 공고 상태 알려 줘", "history": []},
    },
    "개인_관심공고": {
        "summary": "개인 회원 — 관심 공고 목록 (action: MY_BOOKMARKS)",
        "value": {"role": "PERSONAL", "message": "관심 공고 보여 줘", "history": []},
    },
    "개인_관심등록": {
        "summary": "개인 회원 — 관심 공고 저장 (action: BOOKMARK_ADD)",
        "value": {"role": "PERSONAL", "message": "넥스트소프트 결제 서버 공고 관심 등록해 줘", "history": []},
    },
    "개인_마감임박": {
        "summary": "개인 회원 — 마감이 가까운 공고 (action: CLOSING_POSTINGS)",
        "value": {"role": "PERSONAL", "message": "마감 임박 공고 알려 줘", "history": []},
    },
    "기업_새지원자": {
        "summary": "기업 회원 — 새 지원자가 있는 공고 (action: NEW_APPLICANTS)",
        "value": {"role": "COMPANY", "message": "새 지원자 있어?", "history": []},
    },
    "기업_우리공고": {
        "summary": "기업 회원 — 우리 회사 공고 목록 (action: MY_POSTINGS)",
        "value": {"role": "COMPANY", "message": "우리 회사 공고 보여 줘", "history": []},
    },
    "기업_지원자": {
        "summary": "기업 회원 — 공고 지원자 목록 (action: POSTING_APPLICANTS)",
        "value": {"role": "COMPANY", "message": "백엔드 공고 지원자 보여 줘", "history": []},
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
    """PROOF 이용 방법을 안내하고, 실행이 필요한 말이면 할 작업(action)을 고릅니다. 대화 기록은 저장하지 않고, 프론트가 최근 대화를 함께 보냅니다."""
    try:
        return await answer_chat(req)
    except ChatServiceError as e:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(e)) from e