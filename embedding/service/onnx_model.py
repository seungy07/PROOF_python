import os

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

# 모델 파일은 README의 받기 명령으로 이 폴더에 미리 받아 둔다(저장소에는 올리지 않음).
# 출처: onnx-community/embeddinggemma-300m-ONNX, revision 5090578d9565bb06545b4552f76e6bc2c93e4a66
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "embeddinggemma-300m-onnx")
QUERY_PROMPT = "task: search result | query: "
DOCUMENT_PROMPT = "title: none | text: "
# MRL: 768차원 출력의 앞 256개만 쓴다(DB 컬럼 vector(256)과 맞춰야 함). 품질은 768과 같고 저장 공간은 약 1/3.
EMBEDDING_DIM = 256


# ONNX q8 모델을 SentenceTransformer와 같은 이름(encode_query, encode_document, tokenizer)으로 쓰게 감싼다.
class OnnxEmbeddingModel:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR, batch_size: int = 16):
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
            enc = self.tokenizer([prompt + t for t in items[i:i + self.batch_size]], padding=True, return_tensors="np")
            vectors = self.session.run(["sentence_embedding"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0][:, :EMBEDDING_DIM]
            if normalize_embeddings:
                vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            out.append(vectors)
        result = np.vstack(out) if out else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        return result[0] if single else result

    def encode_query(self, texts, normalize_embeddings: bool = True):
        return self._encode(texts, QUERY_PROMPT, normalize_embeddings)

    def encode_document(self, texts, normalize_embeddings: bool = True):
        return self._encode(texts, DOCUMENT_PROMPT, normalize_embeddings)