import base64

import pytest

from core import file_crypto as fc

# 테스트 전용 키 (Spring FileCipherTest와 같은 값, 실제 서버 키 아님)
KEY_1 = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
KEY_2 = "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA="
KEYS = fc.parse_keys(f"1:{KEY_1},2:{KEY_2}")

# Spring FileCipher가 2번 키로 암호화한 결과 — Java가 만든 파일을 파이썬이 푸는지 확인한다.
JAVA_VECTOR = (
    "UFJGRQECx+IkC+WYu7MwIGwy0CedvgC87/RCQ0wjGbNQfrgizSkNbkr/jg3TPfSlw5JsIkbNivedO6MCEL24H9VnimK0"
    "DTc53PR8+Ls1xi0ZcVIC/gI+BSFNiJ3BkMgw0oI8tJSGwmPq3rFTYu35FbZ13rucPrJAHW2Q4Yfd8g=="
)


def test_java_encrypted_file_decrypts():
    plain = fc.decrypt(base64.b64decode(JAVA_VECTOR), KEYS)

    assert plain.decode("utf-8") == "Java가 암호화한 파일 PROOF"


def test_round_trip_and_overhead():
    plain = "이력서 PDF 내용".encode()

    encrypted = fc.encrypt(plain, KEYS, 1)

    assert fc.is_encrypted(encrypted)
    assert len(encrypted) == len(plain) + fc.OVERHEAD
    assert b"PDF" not in encrypted
    assert fc.decrypt(encrypted, KEYS) == plain


def test_legacy_plain_file_passes_through():
    legacy = b"%PDF-1.7 old file"

    assert fc.decrypt(legacy, KEYS) is legacy


@pytest.mark.parametrize("index", [5, 10, 70, -1])
def test_tampered_file_fails(index):
    encrypted = bytearray(fc.encrypt(b"original", KEYS, 1))
    encrypted[index] ^= 1

    with pytest.raises(fc.FileCryptoError):
        fc.decrypt(bytes(encrypted), KEYS)


def test_missing_key_id_is_reported():
    encrypted = fc.encrypt(b"x", KEYS, 2)

    with pytest.raises(fc.FileCryptoError, match="2번 파일 암호화 키가 없어"):
        fc.decrypt(encrypted, fc.parse_keys(f"1:{KEY_1}"))


def test_bad_key_config_is_rejected():
    short = base64.b64encode(bytes(16)).decode()

    with pytest.raises(fc.FileCryptoError, match="32바이트"):
        fc.parse_keys(f"1:{short}")
    with pytest.raises(fc.FileCryptoError, match="형식"):
        fc.parse_keys("abc")
    with pytest.raises(fc.FileCryptoError, match="두 번"):
        fc.parse_keys(f"1:{KEY_1},1:{KEY_2}")


def test_read_file_decrypts_with_env_keys(tmp_path, monkeypatch):
    try:
        from embedding.service import Service
    except FileNotFoundError:
        pytest.skip("임베딩 모델 파일이 없어 Service를 불러올 수 없음 (서버 · 모델 받은 PC에서 확인)")

    monkeypatch.setattr(fc, "env_keys", lambda: KEYS)
    path = tmp_path / "resume.md"
    path.write_bytes(fc.encrypt("# README".encode(), KEYS, 1))

    assert Service.read_file(str(path)) == b"# README"
