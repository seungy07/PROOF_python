"""서버 지표 — Prometheus가 GET /metrics 로 15초마다 가져간다 (Grafana 그래프 · 관리자 '서버 상태' 화면).

이름은 모두 proof_ 로 시작한다. 경로 · 모델처럼 값의 종류가 정해진 것만 라벨로 붙인다 (값이 끝없이 늘면 안 됨).
"""

import time

from fastapi import Request
from prometheus_client import Counter, Gauge, Histogram

# ---- Gemini ----
GEMINI_CALLS = Counter(
    "proof_gemini_calls_total",
    "Gemini 요청 한 번 한 번의 결과 (ok · http_429 · http_503 · no_response · busy · error)",
    ["model", "result"],
)
GEMINI_CALL_SECONDS = Histogram(
    "proof_gemini_call_seconds",
    "Gemini 요청 한 번에 걸린 시간(초)",
    ["model"],
    buckets=(0.5, 1, 2, 3, 5, 8, 13, 20, 30, 45),
)
GEMINI_IN_FLIGHT = Gauge("proof_gemini_in_flight", "지금 Gemini에 보내고 기다리는 요청 수 (최대 6)")
GEMINI_GENERATE = Counter(
    "proof_gemini_generate_total",
    "기능 쪽에서 본 Gemini 결과 — 재시도 · 모델 전환까지 마친 최종 성공(ok) · 실패(failed)",
    ["result"],
)

# ---- 자소서 첨삭 ----
FEEDBACK_EDITS = Counter(
    "proof_feedback_edits_total",
    "Gemini가 낸 첨삭 후보(candidate)와 서버 검증을 통과한 첨삭(kept) 수",
    ["stage"],
)
FEEDBACK_DROPPED = Counter("proof_feedback_dropped_total", "서버 검증에서 버린 첨삭 수 (버린 이유별)", ["reason"])

# ---- API ----
HTTP_REQUESTS = Counter("proof_http_requests_total", "Python API 요청 수", ["method", "path", "status"])
HTTP_SECONDS = Histogram(
    "proof_http_request_seconds",
    "Python API 응답 시간(초)",
    ["path"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 40, 60, 90, 120),
)
SKIP_PATHS = {"/metrics", "/health"}


async def record_request(request: Request, call_next):
    """요청마다 걸린 시간과 결과 코드를 남긴다. 경로는 실제 주소가 아니라 라우트 모양(/rag/{id})으로 묶는다."""
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "unmatched"
        if path not in SKIP_PATHS:
            HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            HTTP_SECONDS.labels(path).observe(time.perf_counter() - start)
