"""Text-to-speech engines.

Providers (env TTS_PROVIDER):
    openai  OpenAI TTS (default, previous behaviour).
    google  Google Cloud Text-to-Speech through a regional endpoint
            (GOOGLE_TTS_LOCATION, default "eu").
"""

from abc import ABC, abstractmethod
from typing import Optional
import os


class TextToSpeechBase(ABC):
    """Base class for text-to-speech implementations"""

    @abstractmethod
    def text_to_speech(self, text: str, output_path: Optional[str] = None) -> str:
        """Convert text to speech, save it as MP3 and return the file path"""


def _default_output_path(text: str) -> str:
    return f"{os.getenv('DATA_DIR', 'data')}/temp_audio_{hash(text)}.mp3"


def _write(output_path: str, data: bytes) -> str:
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'wb') as f:
        f.write(data)
    return output_path


class OpenAITTS(TextToSpeechBase):
    """OpenAI's text-to-speech implementation"""

    def __init__(self, voice: str = "alloy"):
        """
        Args:
            voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer)
        """
        from openai import OpenAI
        self.client = OpenAI()  # honours OPENAI_BASE_URL
        self.voice = voice

    def text_to_speech(self, text: str, output_path: Optional[str] = None) -> str:
        output_path = output_path or _default_output_path(text)
        response = self.client.audio.speech.create(
            model=os.getenv("OPENAI_TTS_MODEL", "tts-1"),
            voice=self.voice,
            input=text
        )
        return _write(output_path, response.content)


# Google limits a synthesis request to 5,000 bytes of input.
_GOOGLE_MAX_INPUT_BYTES = 4800


def _split_text(text: str, max_bytes: int = _GOOGLE_MAX_INPUT_BYTES):
    """Split on sentence ends, then on spaces, so each part fits one request."""
    import re
    sentences = re.split(r'(?<=[.!?…])\s+', text.strip())
    parts, current = [], ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate.encode("utf-8")) <= max_bytes:
            current = candidate
            continue
        if current:
            parts.append(current)
        current = ""
        for word in sentence.split():
            candidate = f"{current} {word}".strip()
            if len(candidate.encode("utf-8")) > max_bytes and current:
                parts.append(current)
                current = word
            else:
                current = candidate
    if current:
        parts.append(current)
    return parts


class GoogleTTS(TextToSpeechBase):
    """Google Cloud Text-to-Speech through a regional endpoint."""

    def __init__(self, voice: Optional[str] = None, language: Optional[str] = None,
                 location: Optional[str] = None, client=None):
        from src.utils.speech.speech_to_text import interview_language
        self.language = language or interview_language()
        # The OpenAI voice names (alloy...) mean nothing here: ignore them.
        self.voice = voice if voice and "-" in voice else os.getenv("GOOGLE_TTS_VOICE") or None
        self.location = location or os.getenv("GOOGLE_TTS_LOCATION", "eu")
        if client is None:
            from google.api_core.client_options import ClientOptions
            from google.cloud import texttospeech
            endpoint = None if self.location == "global" else f"{self.location}-texttospeech.googleapis.com"
            client = texttospeech.TextToSpeechClient(
                client_options=ClientOptions(api_endpoint=endpoint) if endpoint else None)
        self.client = client

    def text_to_speech(self, text: str, output_path: Optional[str] = None) -> str:
        from google.cloud import texttospeech

        output_path = output_path or _default_output_path(text)
        voice = texttospeech.VoiceSelectionParams(language_code=self.language, name=self.voice)
        audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3)
        audio = b""
        for part in _split_text(text):
            response = self.client.synthesize_speech(
                input=texttospeech.SynthesisInput(text=part),
                voice=voice,
                audio_config=audio_config,
            )
            # MP3 frames can be concatenated.
            audio += response.audio_content
        return _write(output_path, audio)


def create_tts_engine(provider: str = "openai", **kwargs) -> TextToSpeechBase:
    """Factory function to create TTS engine"""
    providers = {
        "openai": OpenAITTS,
        "google": GoogleTTS
    }

    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}. Available providers: {list(providers.keys())}")

    return providers[provider](**kwargs)
