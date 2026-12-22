import os

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

# 모델 파일은 README의 받기 명령으로 이 폴더에 미리 받아 둔다(저장소에는 올리지 않음).
# 출처: Snowflake/snowflake-arctic-embed-m-v2.0, revision 95c2741480856aa9666782eb4afe11959938017f
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "snowflake-arctic-embed-m-v2.0-onnx")
# 질의에만 접두어를 붙이는 모델이다.
QUERY_PROMPT = "query: "
DOCUMENT_PROMPT = ""
# MRL: 768차원 출력의 앞 256개만 쓴다(DB 컬럼 vector(256)과 맞춰야 함). 저장 공간은 768의 약 1/3.
EMBEDDING_DIM = 256


# ONNX int8 모델을 SentenceTransformer와 같은 이름(encode_query, encode_document, tokenizer)으로 쓰게 감싼다.
class OnnxEmbeddingModel:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, batch_size: int = 1):
        model_path = os.path.join(model_dir, "onnx", "model_quantized.onnx")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"임베딩 모델 파일이 없어요: {model_path}. README의 모델 받기 명령을 먼저 실행해 주세요.")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.batch_size = batch_size

    def _encode(self, texts, prompt: str, normalize_embeddings: bool = True):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        out = []
        for i in range(0, len(items), self.batch_size):
            # 토크나이저 파일에 512토큰 자르기가 저장돼 있어 끈다(모델 한도는 8192토큰).
            enc = self.tokenizer([prompt + t for t in items[i:i + self.batch_size]], padding=True, truncation=False, return_tensors="np")
            # 문장 벡터는 첫 토큰(CLS)의 출력이다.
            vectors = self.session.run(["token_embeddings"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0][:, 0, :EMBEDDING_DIM]
            if normalize_embeddings:
                vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            out.append(vectors)
        result = np.vstack(out) if out else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return result[0] if single else result

    def encode_query(self, texts, normalize_embeddings: bool = True):
        return self._encode(texts, QUERY_PROMPT, normalize_embeddings)

    def encode_document(self, texts, normalize_embeddings: bool = True):
        return self._encode(texts, DOCUMENT_PROMPT, normalize_embeddings)