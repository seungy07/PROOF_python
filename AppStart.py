# AppStart.py — 프루프 AI 서버 통합 실행 진입점
# 실행 (프로젝트 루트에서): python AppStart.py
# API 문서: http://127.0.0.1:8000/docs

import logging

import uvicorn
from fastapi import FastAPI

from embedding.controller.Controller import router as embedding_router
from feedback.Controller import router as feedback_router
from chatbot.Controller import router as chatbot_router   # ← 추가
from rag.Controller import router as rag_router
from ocr.Controller import router as ocr_router

# Gemini 재시도·모델 전환 로그가 콘솔에 보이도록 설정
logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")

app = FastAPI(title="프루프 AI 서버")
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
