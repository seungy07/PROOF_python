"""모의 면접 음성 — 질문 읽어 주기(TTS)와 답변 받아쓰기(STT). 음성은 저장하지 않는다."""

import asyncio

from google.genai import types

from core.gemini import GeminiError, generate
from interview import Repository

# 앞의 모델이 막히면 다음 모델을 쓴다.
SPEECH_MODELS = ["gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"]
TRANSCRIBE_MODELS = ["gemini-transcribe-1", "gemini-3.5-transcribe"]
VOICE = "Kore"

# 음성 모델은 v1beta에서만 된다. SDK 기본값(v1)으로 부르면 400이나 404가 난다.
HTTP_OPTIONS = types.HttpOptions(api_version="v1beta")
TIMEOUT = 60  # 지원자가 화면에서 기다리므로 Spring의 대기 시간 120초보다 짧게 둔다.
VOCABULARY_MAX = 1000  # Gemini가 받는 용어 수 한도


async def speak(text: str) -> bytes:
    """질문을 읽은 WAV 음성을 돌려준다."""
    config = types.GenerateContentConfig(
        http_options=HTTP_OPTIONS,
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE))
        ),
    )
    response = await asyncio.to_thread(generate, text, config, models=SPEECH_MODELS, timeout=TIMEOUT)
    for part in _parts(response):
        if part.inline_data and part.inline_data.data and part.inline_data.mime_type == "audio/wav":
            return part.inline_data.data
    raise GeminiError("Gemini가 음성을 만들지 못했어요.")


async def transcribe(audio: bytes, mime_type: str) -> str:
    """녹음한 답변을 글로 돌려준다. 말소리가 없으면 빈 글."""
    config = types.GenerateContentConfig(
        http_options=HTTP_OPTIONS,
        audio_transcription_config=types.AudioTranscriptionConfig(
            language_codes=["ko-KR"],
            custom_vocabulary=await asyncio.to_thread(_vocabulary),
        ),
    )
    response = await asyncio.to_thread(
        generate,
        [types.Part.from_bytes(data=audio, mime_type=mime_type)],
        config,
        models=TRANSCRIBE_MODELS,
        timeout=TIMEOUT,
    )
    return "".join(part.text or "" for part in _parts(response)).strip()


# 'fetch join'을 '패치 조인'으로 적지 않게 기술 이름과 용어를 알려 준다.
# 지금 질문의 정답만 골라 넣으면 틀린 답도 맞게 적힐 수 있어서 모든 질문의 용어를 똑같이 넣는다.
def _vocabulary() -> list[str]:
    return [*Repository.load_technologies(), *Repository.load_terms()][:VOCABULARY_MAX]


def _parts(response: types.GenerateContentResponse) -> list[types.Part]:
    content = response.candidates[0].content if response.candidates else None
    return (content.parts if content else None) or []
