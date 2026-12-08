# main.py
# 최초 설치: py -m pip install fastapi uvicorn


import uvicorn
import uvicorn
from fastapi import FastAPI

from embedding.controller.Controller import router as embedding_router

app = FastAPI(title="프루프 AI 서버")
app.include_router(embedding_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)