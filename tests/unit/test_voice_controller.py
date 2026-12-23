"""Unit tests for VoiceTurnController EOS hangover, barge-in debounce, and fencing."""

from __future__ import annotations

import pytest

from voxscholar.config import CANONICAL_FRAME_BYTES
from voxscholar.voice.audio_codec import AudioFrameCodec
from voxscholar.voice.session import VoiceTurnController


class _ScriptedVAD:
    """Deterministic VAD returning a configured probability per frame."""

    def __init__(self, prob: float = 0.0) -> None:
        self.prob = prob

    def speech_probability(self, pcm_bytes: bytes) -> float:
        _ = pcm_bytes
        return self.prob


def _frame() -> bytes:
    return b"\x00" * CANONICAL_FRAME_BYTES


@pytest.mark.unit
def test_eos_turn_finalization_after_silence_hangover() -> None:
    vad = _ScriptedVAD(prob=0.9)
    ctrl = VoiceTurnController(vad=vad, frame_duration_ms=32, eos_silence_ms=128)

    r1 = ctrl.ingest_audio_frame(_frame())
    assert r1.event == "speech_start"
    assert ctrl.state == "listening"

    # Continue speaking — no speech_end yet
    r2 = ctrl.ingest_audio_frame(_frame())
    assert r2.event is None

    # Drop to silence for 3 frames (96 ms < 128 ms)
    vad.prob = 0.05
    for _ in range(3):
        step = ctrl.ingest_audio_frame(_frame())
        assert step.event is None

    # 4th silent frame hits 128 ms hangover -> speech_end with accumulated audio
    r_end = ctrl.ingest_audio_frame(_frame())
    assert r_end.event == "speech_end"
    assert r_end.finalized_audio is not None
    assert len(r_end.finalized_audio) == 6 * CANONICAL_FRAME_BYTES
    assert ctrl.state == "idle"


@pytest.mark.unit
def test_sustained_barge_in_debounce_triggers_at_threshold() -> None:
    vad = _ScriptedVAD(prob=0.9)
    ctrl = VoiceTurnController(
        vad=vad,
        frame_duration_ms=32,
        barge_in_threshold=0.75,
        barge_in_min_speech_ms=160,  # >= 150 ms debounce -> 5 frames of 32 ms
    )
    turn_id, gen_id = ctrl.start_turn()
    ctrl.begin_speaking()

    # First 4 frames (128 ms) must NOT trigger cancel
    for _ in range(4):
        step = ctrl.ingest_audio_frame(_frame())
        assert step.event is None
        assert ctrl.state == "speaking"
        assert ctrl.is_generation_valid(gen_id) is True

    # 5th frame (160 ms >= 150 ms) fires barge-in cancel and bumps generation_id
    step = ctrl.ingest_audio_frame(_frame())
    assert step.event == "barge_in_detected"
    assert step.cancel is not None
    assert step.cancel.did_cancel is True
    assert step.cancel.cancelled_turn_id == turn_id
    assert step.cancel.cancelled_generation_id == gen_id
    assert step.cancel.min_valid_generation_id > gen_id
    assert ctrl.is_generation_valid(gen_id) is False
    assert ctrl.state == "listening"


@pytest.mark.unit
def test_brief_cough_or_backchannel_does_not_trigger_barge_in() -> None:
    vad = _ScriptedVAD(prob=0.92)
    ctrl = VoiceTurnController(
        vad=vad,
        frame_duration_ms=32,
        barge_in_threshold=0.75,
        barge_in_min_speech_ms=180,
    )
    _turn_id, gen_id = ctrl.start_turn()
    ctrl.begin_speaking()

    # Short 3-frame burst (96 ms) followed by silence resets debounce counter
    for _ in range(3):
        assert ctrl.ingest_audio_frame(_frame()).event is None
    vad.prob = 0.0
    assert ctrl.ingest_audio_frame(_frame()).event is None

    # Another short 3-frame burst (96 ms) still must NOT cancel
    vad.prob = 0.92
    for _ in range(3):
        assert ctrl.ingest_audio_frame(_frame()).event is None

    assert ctrl.state == "speaking"
    assert ctrl.is_generation_valid(gen_id) is True


@pytest.mark.unit
def test_generation_id_fences_stale_tts_frames() -> None:
    ctrl = VoiceTurnController()
    turn_id, gen_id = ctrl.start_turn()
    ctrl.begin_speaking()

    frame0 = ctrl.pack_tts_frame(gen_id, _frame())
    frame1 = ctrl.pack_tts_frame(gen_id, _frame())
    assert frame0 is not None and frame1 is not None
    assert AudioFrameCodec.decode(frame0).seq == 0
    assert AudioFrameCodec.decode(frame1).seq == 1
    assert AudioFrameCodec.decode(frame0).turn_id == turn_id

    cancel = ctrl.cancel(reason="user_interrupt")
    assert cancel.did_cancel is True
    assert cancel.min_valid_generation_id == gen_id + 1

    # Stale generation frames are silently dropped (return None)
    assert ctrl.pack_tts_frame(gen_id, _frame()) is None
    assert ctrl.pack_tts_frame(gen_id - 1, _frame()) is None


@pytest.mark.unit
def test_cancel_when_idle_is_safe_idempotent_noop() -> None:
    ctrl = VoiceTurnController()
    assert ctrl.state == "idle"
    res = ctrl.cancel(reason="user_interrupt")
    assert res.did_cancel is False
    assert res.cancelled_turn_id == 0
    assert res.cancelled_generation_id == 0
    assert res.min_valid_generation_id == 0
    assert ctrl.state == "idle"
