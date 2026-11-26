"""本机 Whisper 接收实时 16 kHz PCM，并产出会话字幕。"""

import asyncio

import numpy as np
import pytest

from app.asr.whisper import WhisperASRClient


def pcm_frame(amplitude: float) -> bytes:
    samples = np.full(1600, int(amplitude * 32767), dtype="<i2")
    return samples.tobytes()


@pytest.mark.asyncio
async def test_spoken_audio_produces_final_transcript(monkeypatch):
    monkeypatch.setattr(
        WhisperASRClient, "_transcribe_audio", lambda self, audio: "你好，面试官。"
    )
    client = WhisperASRClient({})
    await client.start()
    try:
        for _ in range(15):
            await client.feed_pcm(pcm_frame(0.12))
        for _ in range(8):
            await client.feed_pcm(pcm_frame(0))

        event = await asyncio.wait_for(anext(client.stream_results()), timeout=3)
        assert event.type == "final"
        assert event.text == "你好，面试官。"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_silence_does_not_create_transcript(monkeypatch):
    def unexpected_transcription(self, audio):
        raise AssertionError("silence should not reach Whisper")

    monkeypatch.setattr(WhisperASRClient, "_transcribe_audio", unexpected_transcription)
    client = WhisperASRClient({})
    await client.start()
    try:
        for _ in range(30):
            await client.feed_pcm(pcm_frame(0))
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(anext(client.stream_results()), timeout=0.1)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_sustained_speech_shows_partial_before_pause(monkeypatch):
    monkeypatch.setattr(
        WhisperASRClient, "_transcribe_audio", lambda self, audio: "正在说话"
    )
    client = WhisperASRClient({})
    await client.start()
    try:
        for _ in range(26):
            await client.feed_pcm(pcm_frame(0.12))

        event = await asyncio.wait_for(anext(client.stream_results()), timeout=3)
        assert event.type == "partial"
        assert event.text == "正在说话"
    finally:
        await client.close()
