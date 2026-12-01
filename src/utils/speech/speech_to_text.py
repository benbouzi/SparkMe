"""Speech-to-text engines.

Providers (env STT_PROVIDER):
    openai  Whisper through the OpenAI API (default, previous behaviour).
            OPENAI_BASE_URL can point to a regional endpoint.
    google  Google Cloud Speech-to-Text V2 in a regional location
            (GOOGLE_SPEECH_LOCATION, default "eu"), so that participants'
            audio is processed in the European Union.

The web server only needs ``transcribe``; recording from a local microphone
(terminal mode) needs PyAudio.
"""

from abc import ABC, abstractmethod
import os
import subprocess
import tempfile
import threading
import wave
from typing import List, Optional

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False


def interview_language() -> str:
    """BCP-47 language of the interview, shared by speech input and output."""
    return os.getenv("INTERVIEW_LANGUAGE", "en-US")


class SpeechToTextBase(ABC):
    """Base class for speech-to-text implementations"""

    chunk = 1024
    channels = 1
    rate = 44100

    def __init__(self):
        self.recording = False
        self.audio_available = PYAUDIO_AVAILABLE
        if self.audio_available:
            self.format = pyaudio.paInt16
            self.p = pyaudio.PyAudio()

    @abstractmethod
    def transcribe(self, audio_path: str) -> str:
        """Convert speech to text"""

    def record_audio(self, output_path: str, duration: Optional[int] = None):
        """Record audio from the local microphone (terminal mode).

        Args:
            output_path: Path to save the recorded audio
            duration: Recording duration in seconds. If None, records until
                Enter is pressed.
        """
        if not self.audio_available:
            print("Error: Voice input unavailable - PyAudio not installed")
            return None

        stream = self.p.open(
            format=self.format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk
        )

        print("\n🎤 Recording... Press Enter in a new line to stop.")
        frames = []
        self.recording = True

        def stop_recording():
            input()  # Wait for Enter key
            self.recording = False
            print("\n⏹️ Recording stopped.")

        stop_thread = threading.Thread(target=stop_recording)
        stop_thread.daemon = True
        stop_thread.start()

        while self.recording:
            try:
                data = stream.read(self.chunk)
                frames.append(data)
                if duration and len(frames) > int(duration * self.rate / self.chunk):
                    self.recording = False
                    print("\n⏹️ Recording stopped (duration reached).")
                    break
            except Exception as e:
                print(f"\nError during recording: {e}")
                break

        stream.stop_stream()
        stream.close()

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        wf = wave.open(output_path, 'wb')
        wf.setnchannels(self.channels)
        wf.setsampwidth(self.p.get_sample_size(self.format))
        wf.setframerate(self.rate)
        wf.writeframes(b''.join(frames))
        wf.close()


class OpenAISTT(SpeechToTextBase):
    """OpenAI's speech-to-text implementation using Whisper"""

    def __init__(self):
        super().__init__()
        from openai import OpenAI
        self.client = OpenAI()  # honours OPENAI_BASE_URL

    def transcribe(self, audio_path: str) -> str:
        with open(audio_path, "rb") as audio_file:
            transcript = self.client.audio.transcriptions.create(
                model=os.getenv("OPENAI_STT_MODEL", "whisper-1"),
                file=audio_file
            )
        return transcript.text


# Synchronous recognition accepts at most 60 s of audio per request.
_GOOGLE_SEGMENT_SECONDS = 55
_GOOGLE_SAMPLE_RATE = 16000


def convert_to_linear16_segments(audio_path: str,
                                 segment_seconds: int = _GOOGLE_SEGMENT_SECONDS,
                                 sample_rate: int = _GOOGLE_SAMPLE_RATE) -> List[bytes]:
    """Decode any browser recording (WebM/Opus, MP4/AAC, WAV...) with ffmpeg
    into 16 kHz mono 16-bit PCM, split into segments short enough for a
    synchronous recognition request."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", audio_path,
         "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-acodec", "pcm_s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode the audio: {result.stderr.decode(errors='ignore')[:300]}")
    pcm = result.stdout
    step = segment_seconds * sample_rate * 2  # 2 bytes per sample
    return [pcm[i:i + step] for i in range(0, len(pcm), step) if pcm[i:i + step]]


class GoogleSTT(SpeechToTextBase):
    """Google Cloud Speech-to-Text V2, processed in a regional location."""

    def __init__(self, project: Optional[str] = None, location: Optional[str] = None,
                 model: Optional[str] = None, language: Optional[str] = None,
                 client=None):
        super().__init__()
        self.project = project or os.getenv("GCP_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
        if not self.project:
            raise ValueError("GCP_PROJECT must be set to use Google speech-to-text")
        self.location = location or os.getenv("GOOGLE_SPEECH_LOCATION", "eu")
        self.model = model or os.getenv("GOOGLE_STT_MODEL", "long")
        self.language = language or interview_language()
        if client is None:
            from google.api_core.client_options import ClientOptions
            from google.cloud.speech_v2 import SpeechClient
            endpoint = None if self.location == "global" else f"{self.location}-speech.googleapis.com"
            client = SpeechClient(client_options=ClientOptions(api_endpoint=endpoint) if endpoint else None)
        self.client = client

    @property
    def recognizer(self) -> str:
        return f"projects/{self.project}/locations/{self.location}/recognizers/_"

    def transcribe(self, audio_path: str) -> str:
        from google.cloud.speech_v2.types import cloud_speech

        config = cloud_speech.RecognitionConfig(
            explicit_decoding_config=cloud_speech.ExplicitDecodingConfig(
                encoding=cloud_speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=_GOOGLE_SAMPLE_RATE,
                audio_channel_count=1,
            ),
            language_codes=[self.language],
            model=self.model,
            features=cloud_speech.RecognitionFeatures(enable_automatic_punctuation=True),
        )
        parts = []
        for segment in convert_to_linear16_segments(audio_path):
            response = self.client.recognize(request=cloud_speech.RecognizeRequest(
                recognizer=self.recognizer, config=config, content=segment))
            for result in response.results:
                if result.alternatives:
                    parts.append(result.alternatives[0].transcript.strip())
        return " ".join(p for p in parts if p)


def create_stt_engine(require_microphone: bool = True,
                      provider: Optional[str] = None) -> Optional[SpeechToTextBase]:
    """Create the configured STT engine.

    Args:
        require_microphone: True in terminal mode, where audio is recorded
            locally with PyAudio. The web server receives audio files from
            the browser and passes False.
        provider: "openai" or "google"; defaults to env STT_PROVIDER.
    """
    if require_microphone and not PYAUDIO_AVAILABLE:
        print("Warning: Voice features unavailable - PyAudio not installed.")
        print("To install PyAudio, follow the instructions in the readme:")
        print("For macOS:")
        print("1. brew install portaudio")
        print("2. pip install --global-option='build_ext' --global-option='-I/opt/homebrew/include' --global-option='-L/opt/homebrew/lib' pyaudio")
        return None
    provider = (provider or os.getenv("STT_PROVIDER", "openai")).lower()
    if provider == "openai":
        return OpenAISTT()
    if provider == "google":
        return GoogleSTT()
    raise ValueError(f"Unknown STT provider: {provider}. Available providers: ['openai', 'google']")
