"""本地 Whisper ASR：接收浏览器的 16 kHz 单声道 PCM，输出字幕事件。"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import AsyncIterator

import numpy as np


logger = logging.getLogger(__name__)
MODEL_DIR = Path(__file__).resolve().parents[2] / ".models"


@lru_cache(maxsize=2)
def _load_model(name: str):
    from faster_whisper import WhisperModel

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        name, device="cpu", compute_type="int8", download_root=str(MODEL_DIR)
    )


@dataclass
class ASREvent:
    type: str  # partial | final | error
    text: str
    ts: float


class WhisperASRClient:
    """一会话一实例；模型在进程内共享，推理在工作线程中运行。"""

    SAMPLE_RATE = 16000
    SILENCE_SECONDS = 0.7
    MIN_SPEECH_SECONDS = 0.35
    PREVIEW_SECONDS = 2.5
    MAX_SEGMENT_SECONDS = 8.0

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.model_name = str(cfg.get("model", "base"))
        self.language = cfg.get("language", "zh") or None
        self.voice_threshold = float(cfg.get("voice_threshold", 0.012))
        self._events: asyncio.Queue[ASREvent] = asyncio.Queue()
        self._jobs: asyncio.Queue[tuple[str, int, bytes]] = asyncio.Queue()
        self._worker_task: asyncio.Task | None = None
        self._closed = False
        self._failed = False
        self._preroll: deque[bytes] = deque(maxlen=2)
        self._active_audio = bytearray()
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0
        self._last_preview_seconds = 0.0
        self._segment_id = 0

    async def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._run())

    async def feed_pcm(self, frame: bytes) -> None:
        if self._closed or self._failed or not frame or len(frame) % 2:
            return
        samples = np.frombuffer(frame, dtype="<i2")
        duration = len(samples) / self.SAMPLE_RATE
        voiced = float(np.mean(np.abs(samples.astype(np.float32)))) / 32768 >= self.voice_threshold

        if not self._active_audio:
            self._preroll.append(frame)
            if not voiced:
                return
            self._active_audio.extend(b"".join(self._preroll))
            self._preroll.clear()
            self._speech_seconds = duration
            self._silence_seconds = 0.0
        else:
            self._active_audio.extend(frame)
            if voiced:
                self._speech_seconds += duration
                self._silence_seconds = 0.0
            else:
                self._silence_seconds += duration

        audio_seconds = len(self._active_audio) / (self.SAMPLE_RATE * 2)
        if self._silence_seconds >= self.SILENCE_SECONDS or audio_seconds >= self.MAX_SEGMENT_SECONDS:
            if self._speech_seconds >= self.MIN_SPEECH_SECONDS:
                self._jobs.put_nowait(("final", self._segment_id, bytes(self._active_audio)))
            self._segment_id += 1
            self._active_audio.clear()
            self._speech_seconds = 0.0
            self._silence_seconds = 0.0
            self._last_preview_seconds = 0.0
            return

        if (
            self._speech_seconds >= self.MIN_SPEECH_SECONDS
            and audio_seconds - self._last_preview_seconds >= self.PREVIEW_SECONDS
            and self._jobs.qsize() < 2
        ):
            self._jobs.put_nowait(("partial", self._segment_id, bytes(self._active_audio)))
            self._last_preview_seconds = audio_seconds

    async def stream_results(self) -> AsyncIterator[ASREvent]:
        while not self._closed:
            yield await self._events.get()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def _run(self) -> None:
        while True:
            kind, segment_id, audio = await self._jobs.get()
            try:
                result = await asyncio.to_thread(self._transcribe_audio, audio)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("local Whisper transcription failed")
                self._failed = True
                await self._events.put(
                    ASREvent("error", f"本地语音识别启动失败：{exc}", time.time())
                )
                return
            if result and (kind == "final" or segment_id == self._segment_id):
                await self._events.put(ASREvent(kind, result, time.time()))

    def _transcribe_audio(self, pcm: bytes) -> str:
        audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        model = _load_model(self.model_name)
        segments, _ = model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return "".join(segment.text for segment in segments).strip()
