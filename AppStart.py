# AppStart.py — 프루프 AI 서버 통합 실행 진입점
# 실행 (프로젝트 루트에서): python AppStart.py
# API 문서: http://127.0.0.1:8000/docs

import logging
import secrets

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from embedding.controller.Controller import router as embedding_router
from feedback.Controller import router as feedback_router
from chatbot.Controller import router as chatbot_router   # ← 추가
from feedback.Service import get_settings
from embedding.controller.Controller import router as embedding_router
from feedback.Service import get_settings
from embedding.controller.Controller import router as embedding_router
from chatbot.Controller import router as chatbot_router   # ← 추가
from rag.Controller import router as rag_router
from ocr.Controller import router as ocr_router

# Gemini 재시도·모델 전환 로그가 콘솔에 보이도록 설정
logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

app = FastAPI(title="프루프 AI 서버")

# ---- 내부 키 검사 (Spring -> AI 서버) ----
# 아래 경로를 뺀 모든 요청에 X-Internal-Key 헤더를 확인합니다.
# INTERNAL_API_KEY 가 비어 있으면 로컬 개발용으로 검사를 건너뜁니다.
PUBLIC_PATHS = {"/health", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}


@app.middleware("http")
async def check_internal_key(request: Request, call_next):
    expected = get_settings().internal_api_key
    if expected and request.url.path not in PUBLIC_PATHS:
        given = request.headers.get("X-Internal-Key", "")
        if not secrets.compare_digest(given.encode(), expected.encode()):
            return JSONResponse(status_code=401, content={"detail": "유효하지 않은 내부 키입니다."})
    return await call_next(request)

app.include_router(embedding_router)

# ---- 기능별 라우터 등록 ----
app.include_router(feedback_router)  # POST /feedback  자기소개서 피드백
app.include_router(rag_router)  # POST /rag/recommendations  공고 추천
app.include_router(ocr_router)  # POST /ocr/business-registration  사업자등록증 읽기

app.include_router(chatbot_router)  # POST /chat  이용 안내 챗봇   ← 추가

@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("AppStart:app", host="127.0.0.1", port=8000, reload=True)
