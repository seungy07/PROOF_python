"""업로드 파일 복호화 (Spring global/file/crypto/FileCipher와 같은 형식).

Spring이 저장한 파일은 AES-256-GCM 봉투 암호화로 저장돼 있다.
형식: "PRFE"(4) | 형식 버전(1) | 키 번호(1) | 감싼 DEK = IV(12) + 암호문(32) + 태그(16) | 파일 IV(12) | 암호문 + 태그(16)
앞 6바이트는 AAD. 앞이 "PRFE"가 아니면 암호화 전에 올라간 평문 파일이라 그대로 쓴다.

키는 Spring과 같은 환경변수를 읽는다.
    FILE_ENCRYPTION_KEYS=1:<base64 32바이트>[,2:...]
    FILE_ENCRYPTION_ACTIVE_KEY=1   (encrypt에서만 사용 — 기존 파일 변환 스크립트 · 테스트용)
"""

from __future__ import annotations

import base64
import os
from functools import lru_cache

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from dotenv import load_dotenv

load_dotenv()

MAGIC = b"PRFE"
FORMAT_VERSION = 1
PREFIX_LENGTH = 6
KEY_LENGTH = 32
IV_LENGTH = 12
TAG_LENGTH = 16
WRAPPED_KEY_LENGTH = IV_LENGTH + KEY_LENGTH + TAG_LENGTH  # 60
HEADER_LENGTH = PREFIX_LENGTH + WRAPPED_KEY_LENGTH + IV_LENGTH
OVERHEAD = HEADER_LENGTH + TAG_LENGTH  # 94


class FileCryptoError(RuntimeError):
    """복호화 실패 (키 없음 · 파일 변조 · 형식 오류)."""


def parse_keys(value: str | None) -> dict[int, bytes]:
    keys: dict[int, bytes] = {}
    for entry in (value or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        key_id, sep, encoded = entry.partition(":")
        if not sep or not key_id.isdigit() or not 1 <= int(key_id) <= 255:
            raise FileCryptoError("FILE_ENCRYPTION_KEYS 형식은 '번호(1~255):base64키'입니다.")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError as error:
            raise FileCryptoError(f"{key_id}번 파일 암호화 키가 base64가 아닙니다.") from error
        if len(raw) != KEY_LENGTH:
            # 키 값은 메시지에 넣지 않는다
            raise FileCryptoError(f"{key_id}번 파일 암호화 키는 32바이트여야 합니다.")
        if int(key_id) in keys:
            raise FileCryptoError(f"FILE_ENCRYPTION_KEYS에 {key_id}번 키가 두 번 있습니다.")
        keys[int(key_id)] = raw
    return keys


@lru_cache
def env_keys() -> dict[int, bytes]:
    return parse_keys(os.getenv("FILE_ENCRYPTION_KEYS"))


def is_encrypted(data: bytes) -> bool:
    return data[: len(MAGIC)] == MAGIC


def decrypt(data: bytes, keys: dict[int, bytes] | None = None) -> bytes:
    """암호화된 파일이면 복호화하고, 기존 평문 파일이면 그대로 돌려준다."""
    if not is_encrypted(data):
        return data
    if len(data) < OVERHEAD:
        raise FileCryptoError("암호화된 파일이 손상됐습니다 (길이 부족).")
    if data[4] != FORMAT_VERSION:
        raise FileCryptoError(f"지원하지 않는 암호화 형식 버전입니다: {data[4]}")

    keys = env_keys() if keys is None else keys
    key_id = data[5]
    kek = keys.get(key_id)
    if kek is None:
        raise FileCryptoError(f"{key_id}번 파일 암호화 키가 없어 파일을 열 수 없습니다.")

    prefix = data[:PREFIX_LENGTH]
    pos = PREFIX_LENGTH
    key_iv = data[pos : pos + IV_LENGTH]
    pos += IV_LENGTH
    wrapped_dek = data[pos : pos + KEY_LENGTH + TAG_LENGTH]
    pos += KEY_LENGTH + TAG_LENGTH
    file_iv = data[pos : pos + IV_LENGTH]
    pos += IV_LENGTH

    try:
        dek = AESGCM(kek).decrypt(key_iv, wrapped_dek, prefix)
        return AESGCM(dek).decrypt(file_iv, data[pos:], prefix)
    except Exception as error:  # InvalidTag — 파일이 바뀌었거나 키가 다름
        raise FileCryptoError("파일 복호화 실패 (파일 변조 또는 키 불일치)") from error


def encrypt(
    plain: bytes,
    keys: dict[int, bytes] | None = None,
    active_key: int | None = None,
    *,
    _dek: bytes | None = None,
    _key_iv: bytes | None = None,
    _file_iv: bytes | None = None,
) -> bytes:
    """Spring과 같은 형식으로 암호화한다 (기존 파일 변환 스크립트 · 테스트용).

    _dek · _key_iv · _file_iv는 교차 확인 테스트 벡터를 만들 때만 쓴다. 실제로는 항상 무작위.
    """
    keys = env_keys() if keys is None else keys
    if active_key is None:
        active_key = int(os.getenv("FILE_ENCRYPTION_ACTIVE_KEY") or 1)
    kek = keys.get(active_key)
    if kek is None:
        raise FileCryptoError(f"{active_key}번 파일 암호화 키가 없습니다.")

    prefix = MAGIC + bytes([FORMAT_VERSION, active_key])
    dek = _dek or os.urandom(KEY_LENGTH)
    key_iv = _key_iv or os.urandom(IV_LENGTH)
    file_iv = _file_iv or os.urandom(IV_LENGTH)

    wrapped_dek = AESGCM(kek).encrypt(key_iv, dek, prefix)
    body = AESGCM(dek).encrypt(file_iv, plain, prefix)
    return prefix + key_iv + wrapped_dek + file_iv + body
