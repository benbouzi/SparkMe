import shutil
import subprocess
from types import SimpleNamespace

import pytest

pytest.importorskip("google.cloud.speech_v2")
pytest.importorskip("google.cloud.texttospeech")

from src.utils.speech.speech_to_text import GoogleSTT, convert_to_linear16_segments
from src.utils.speech.text_to_speech import GoogleTTS, _split_text

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")


def _browser_like_recording(path, seconds):
    """A WebM/Opus file, the format Chrome's MediaRecorder produces."""
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
         f"sine=frequency=440:duration={seconds}", "-c:a", "libopus", str(path)],
        check=True)


class FakeSpeechClient:
    def __init__(self):
        self.requests = []

    def recognize(self, request):
        self.requests.append(request)
        n = len(self.requests)
        alt = SimpleNamespace(transcript=f" part{n} ")
        return SimpleNamespace(results=[SimpleNamespace(alternatives=[alt])])


@needs_ffmpeg
def test_long_recording_is_split_under_the_60s_limit(tmp_path):
    audio = tmp_path / "answer.webm"
    _browser_like_recording(audio, 130)
    segments = convert_to_linear16_segments(str(audio))
    assert len(segments) == 3
    assert all(len(s) <= 55 * 16000 * 2 for s in segments)


@needs_ffmpeg
def test_google_stt_uses_eu_recognizer_and_joins_segments(tmp_path):
    audio = tmp_path / "answer.webm"
    _browser_like_recording(audio, 70)
    client = FakeSpeechClient()
    stt = GoogleSTT(project="my-project", language="fr-FR", client=client)

    assert stt.transcribe(str(audio)) == "part1 part2"
    first = client.requests[0]
    assert first.recognizer == "projects/my-project/locations/eu/recognizers/_"
    assert list(first.config.language_codes) == ["fr-FR"]


def test_google_stt_requires_a_project(monkeypatch):
    monkeypatch.delenv("GCP_PROJECT", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(ValueError):
        GoogleSTT(client=FakeSpeechClient())


class FakeTTSClient:
    def __init__(self):
        self.inputs = []

    def synthesize_speech(self, input, voice, audio_config):
        self.inputs.append((input.text, voice.language_code, voice.name))
        return SimpleNamespace(audio_content=b"ID3mp3")


def test_google_tts_writes_mp3_and_ignores_openai_voice_names(tmp_path):
    client = FakeTTSClient()
    tts = GoogleTTS(voice="alloy", language="fr-FR", client=client)
    out = tts.text_to_speech("Bonjour. Parlez-moi de votre métier.", str(tmp_path / "q.mp3"))
    assert open(out, "rb").read() == b"ID3mp3"
    assert len(client.inputs) == 1
    text, language, voice_name = client.inputs[0]
    assert (text, language) == ("Bonjour. Parlez-moi de votre métier.", "fr-FR")
    assert not voice_name  # Google picks its default voice for the language


def test_long_text_is_split_below_google_limit():
    text = ("Une phrase assez longue pour remplir la requête. " * 300).strip()
    parts = _split_text(text)
    assert len(parts) > 1
    assert all(len(p.encode("utf-8")) <= 4800 for p in parts)
    assert " ".join(parts) == text
