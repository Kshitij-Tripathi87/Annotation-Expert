"""Local speech to text. Nothing leaves the machine. Needs: faster-whisper, sounddevice, numpy.
Untested in the build sandbox (no audio device, no GPU)."""
from __future__ import annotations

import numpy as np


class VoiceInput:
    def __init__(self, model_size: str = "small", device: str = "auto", language: str | None = "en",
                 sample_rate: int = 16000):
        from importlib import import_module

        whisper = import_module("faster_whisper")
        self.model = whisper.WhisperModel(model_size, device=device)
        self.language, self.sr = language, sample_rate

    def record(self, max_seconds: float = 10.0, silence_seconds: float = 1.0, threshold: float = 0.01) -> np.ndarray:
        """Records until silence after speech, or max_seconds."""
        import sounddevice as sd
        block = int(self.sr * 0.1)
        chunks, quiet, spoke = [], 0, False
        with sd.InputStream(samplerate=self.sr, channels=1, dtype="float32") as stream:
            for _ in range(int(max_seconds * 10)):
                data, _ = stream.read(block)
                level = float(np.abs(data).mean())
                chunks.append(data[:, 0])
                if level > threshold:
                    spoke, quiet = True, 0
                elif spoke:
                    quiet += 1
                    if quiet >= int(silence_seconds * 10):
                        break
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        segments, _ = self.model.transcribe(audio, language=self.language, vad_filter=True)
        return " ".join(s.text.strip() for s in segments).strip()

    def listen(self, **kw) -> str:
        return self.transcribe(self.record(**kw))
