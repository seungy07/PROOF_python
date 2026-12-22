"""임베딩 모델과 공고 대표 벡터 — 긴 글이 잘리지 않는지, 요건 비율이 맞는지 확인한다. (DB · Gemini 없이)"""

from types import SimpleNamespace

import numpy as np
import pytest

from core import gemini
from embedding.service import Service
from embedding.service.utils import get_posting_vector, model, split_chunks


def test_vectors_are_256_dim_and_normalized():
    for vectors in (model.encode_document(["Java 개발", "AWS 배포 경험"]), model.encode_query(["Java 개발", "AWS 배포 경험"])):
        assert vectors.shape == (2, 256)
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1, abs=1e-5)


def test_query_prompt_is_applied():
    assert model.encode_query("Java 개발") == pytest.approx(model.encode_document("query: Java 개발"), abs=1e-6)


# 토크나이저 파일에 저장된 512토큰 자르기가 켜지면 뒷부분만 다른 두 글의 벡터가 같아진다.
def test_long_text_is_not_truncated():
    head = "주문 API를 개발했습니다. " * 120
    assert len(model.tokenizer.tokenize(head)) > 600
    first = model.encode_document(head + "Kafka로 결제 이벤트를 처리했습니다.")
    second = model.encode_document(head + "React로 관리자 화면을 만들었습니다.")
    assert np.abs(first - second).max() > 1e-3


def test_chunks_fit_model_tokenizer():
    chunks = split_chunks("주문 API를 개발했습니다. " * 300)
    lengths = [len(model.tokenizer.tokenize(chunk)) for chunk in chunks]
    assert 512 < max(lengths) <= 550


def test_posting_vector_is_weighted_average():
    vectors = np.eye(4, dtype=np.float32)
    vector = get_posting_vector(["REQUIRED", "PREFERRED", "DUTY", "TALENT"], vectors)
    assert vector == pytest.approx(np.array([2, 1, 2, 0]) / 3)


@pytest.mark.parametrize("kinds", [[], ["TALENT"]])
def test_posting_vector_without_job_requirements(kinds):
    assert get_posting_vector(kinds, np.eye(4)[:len(kinds)]) is None


# 공고를 분석하면 저장 함수의 네 번째 값으로 가중 평균 벡터가 전달된다.
def test_posting_is_saved_with_weighted_vector(monkeypatch):
    saved = []
    requirements = [
        Service.Requirement(kind=kind, content=content, keyword="", source_text=content)
        for kind, content in [("TALENT", "소통을 잘하는 분"), ("REQUIRED", "Java 개발 경험"), ("PREFERRED", "AWS 배포 경험")]
    ]
    monkeypatch.setattr(Service, "load_posting_snapshot", lambda posting_id: (1, "본문"))
    monkeypatch.setattr(Service, "save_posting", lambda *args: saved.append(args))
    monkeypatch.setattr(gemini, "generate", lambda *args, **kwargs: SimpleNamespace(parsed=requirements))
    Service.ingest_posting(None, 1)

    java, aws = model.encode_query(["Java 개발 경험", "AWS 배포 경험"])
    expected = 2 * java + aws
    assert saved[0][3] == pytest.approx(expected / np.linalg.norm(expected), abs=1e-6)
