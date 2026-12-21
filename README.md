# PROOF AI 서버

PROOF의 AI 기능(RAG 검색, 자기소개서 피드백)을 담당하는 FastAPI 서버입니다.
Spring 백엔드가 `X-Internal-Key` 헤더를 붙여 내부 API로 호출합니다.

- Python 3.12, FastAPI
- DB: PostgreSQL + pgvector (별도 벡터 DB 없음)
- LLM: Gemini API / 임베딩: 로컬 Snowflake arctic-embed-m v2.0 (ONNX int8, CPU)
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

## 임베딩 모델 (Snowflake arctic-embed-m v2.0, ONNX int8)

문서 청크와 공고 요건을 벡터로 바꾸는 모델입니다. 768차원 출력의 앞 256개만 다시 정규화해 씁니다(MRL). DB 벡터 컬럼도 `vector(256)`입니다. API 키 없이 로컬 CPU에서 onnxruntime으로 실행됩니다.
[Snowflake/snowflake-arctic-embed-m-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v2.0) 저장소가 함께 제공하는 int8 양자화 파일을 씁니다.
라이선스는 Apache 2.0입니다.

> 이전 모델(EmbeddingGemma)로 만든 벡터와 섞어 쓸 수 없습니다. 모델을 바꾼 뒤에는 DB에 저장된 청크·요건·공고 벡터를 모두 다시 만들어야 합니다.

### 설치 (PC마다 최초 1회)

`pip install -r requirements.txt`까지 마친 뒤, 가상환경을 켠 상태에서 프로젝트 폴더(`AppStart.py`가 있는 폴더)에서 실행합니다 (약 330MB).
받은 뒤 `models/snowflake-arctic-embed-m-v2.0-onnx/onnx/` 안에 `model_quantized.onnx`(약 311MB)가 있어야 합니다.
버전이 바뀌면 저장된 벡터와 어긋나므로 `--revision`으로 고정한 파일을 받습니다.

```powershell
hf download Snowflake/snowflake-arctic-embed-m-v2.0 onnx/model_quantized.onnx tokenizer.json tokenizer_config.json special_tokens_map.json config.json --revision 95c2741480856aa9666782eb4afe11959938017f --local-dir models/snowflake-arctic-embed-m-v2.0-onnx
```

받은 파일의 SHA256이 아래와 같은지 확인합니다 (`Get-FileHash 파일경로`, Hugging Face 저장소의 값과 같습니다).

- `onnx/model_quantized.onnx`: `03d923bb1850ebdccb068e2f3abd8aa43fe81c50d07d037ef103fe3d0fb78e3b`
- `tokenizer.json`: `f1cc44ad7faaeec47241864835473fd5403f2da94673f3f764a77ebcb0a803ec`

모델은 `models/snowflake-arctic-embed-m-v2.0-onnx`에 저장됩니다. 이 폴더는 `.gitignore`에 들어 있어 커밋되지 않습니다.
서버를 켜면 이 폴더에서 자동으로 불러오고, 폴더가 없으면 위 명령을 실행하라는 오류가 납니다.

받기가 거부되면 [토큰 설정](https://huggingface.co/settings/tokens)에서 Read 권한 토큰을 만들고 `hf auth login`으로 로그인한 뒤 다시 받습니다. 토큰은 코드나 README에 적지 않습니다.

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
