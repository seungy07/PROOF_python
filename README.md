# PROOF AI 서버

PROOF의 AI 기능(RAG 검색, 자기소개서 피드백)을 담당하는 FastAPI 서버입니다.
Spring 백엔드가 `X-Internal-Key` 헤더를 붙여 내부 API로 호출합니다.

- Python 3.12, FastAPI
- DB: PostgreSQL + pgvector (별도 벡터 DB 없음)
- LLM: Gemini API / 임베딩: 로컬 EmbeddingGemma 300M (bf16)
- 비동기 작업: FastAPI BackgroundTasks
- 파일 저장소: S3 예정 (초기엔 더미)

## 실행 방법 (Windows 기준)

```powershell
# 1. 가상환경 생성·활성화
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

# 2. 패키지 설치
pip install -r requirements.txt

# 3. 환경 변수 작성
#    .env.example을 복사해 .env를 만들고 값을 채웁니다. (.env는 커밋되지 않습니다)
copy .env.example .env          # macOS/Linux: cp .env.example .env

# 4. 커밋 전 비밀값 검사 훅 설치 (최초 1회)
pre-commit install

# 5. 서버 실행
uvicorn main:app --reload
```

실행 후 http://127.0.0.1:8000/docs 에서 API 문서를 볼 수 있습니다.

## 폴더 구조 (계획)

```
.
├─ main.py                  FastAPI 앱 진입점 (현재는 AppStart.py)
├─ core/                    공통 설정
│  ├─ config.py             .env 로딩 (pydantic-settings)
│  ├─ security.py           X-Internal-Key 검증
│  ├─ db.py                 PostgreSQL + pgvector 연결
│  ├─ embedding.py          텍스트추출(pdf or 이미지), 임베딩
│  └─ llm.py                Gemini 클라이언트
├─ rag/                     공고·문서 RAG
│  ├─ Controller.py         API 엔드포인트 (요청·응답)
│  └─ Service.py            PDF 추출·청크 분할·임베딩·벡터 검색 로직
├─ feedback/                자기소개서 피드백
│  ├─ Controller.py         API 엔드포인트 (요청·응답)
│  ├─ Service.py            Gemini 호출·피드백 생성 로직
│  └─ prompts/
│     └─feedback.txt
├─ tests/                   pytest 테스트
├─ eval/                    품질 평가 스크립트
│  ├─ eval_search.py
│  ├─ eval_feedback.py
│  └─ samples/
├─ .env.example
├─ .pre-commit-config.yaml
├─ requirements.txt
└─ README.md
```
