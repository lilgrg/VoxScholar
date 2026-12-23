"""Stateful voice turn controller enforcing EOS hangover and barge-in fencing.

Key invariants (Ousterhout: pull complexity downwards, define errors out of existence):
    - ``turn_id`` and ``generation_id`` increase monotonically across a session.
    - Sustained speech >= ``barge_in_min_speech_ms`` while TTS is speaking fires
      a hard cancel that bumps ``generation_id`` and fences stale downlink frames.
    - Calling ``cancel()`` when no turn is active is a safe, idempotent no-op.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from voxscholar.config import CANONICAL_FRAME_DURATION_MS
from voxscholar.voice.audio_codec import AudioFrameCodec
from voxscholar.voice.vad import EnergyVAD, VADDetector

TurnState = Literal["idle", "listening", "thinking", "speaking"]


@dataclass(slots=True)
class CancelResult:
    """Outcome of a barge-in or explicit turn cancellation."""

    did_cancel: bool
    cancelled_turn_id: int
    cancelled_generation_id: int
    min_valid_generation_id: int
    reason: str


@dataclass(slots=True)
class VADStepResult:
    """Events emitted after processing a single uplink PCM frame."""

    probability: float
    event: Literal["speech_start", "speech_end", "barge_in_detected"] | None = None
    finalized_audio: bytes | None = None
    cancel: CancelResult | None = None


@dataclass(slots=True)
class VoiceTurnController:
    """Manages per-session voice turn lifecycle, EOS hangover, and frame fencing."""

    vad: VADDetector = field(default_factory=EnergyVAD)
    frame_duration_ms: int = CANONICAL_FRAME_DURATION_MS
    eos_silence_ms: int = 550
    speech_start_threshold: float = 0.55
    barge_in_threshold: float = 0.75
    barge_in_min_speech_ms: int = 180

    state: TurnState = "idle"
    turn_id: int = 0
    generation_id: int = 0
    _seq: int = 0
    _silence_ms: int = 0
    _barge_in_speech_ms: int = 0
    _utterance_buf: bytearray = field(default_factory=bytearray)

    def start_turn(self) -> tuple[int, int]:
        """Advance to a new ``(turn_id, generation_id)`` and reset frame sequence."""
        self.turn_id += 1
        self.generation_id += 1
        self._seq = 0
        self._barge_in_speech_ms = 0
        self.state = "thinking"
        return self.turn_id, self.generation_id

    def begin_speaking(self) -> None:
        """Transition controller into active TTS playback mode."""
        self.state = "speaking"
        self._barge_in_speech_ms = 0

    def finish_speaking(self) -> None:
        """Return to idle when TTS playback completes without interruption."""
        if self.state == "speaking":
            self.state = "idle"
            self._barge_in_speech_ms = 0

    def is_generation_valid(self, generation_id: int) -> bool:
        """Return True iff ``generation_id`` has not been fenced by a cancel."""
        return generation_id == self.generation_id

    def pack_tts_frame(self, generation_id: int, pcm_bytes: bytes) -> bytes | None:
        """Pack PCM with the canonical 12-byte ``>III`` header if generation is live.

        Returns ``None`` if the generation was already cancelled, silently
        dropping stale audio chunks instead of raising.
        """
        if not self.is_generation_valid(generation_id):
            return None
        frame = AudioFrameCodec.encode(self.turn_id, generation_id, self._seq, pcm_bytes)
        self._seq += 1
        return frame

    def cancel(self, *, reason: str = "barge_in") -> CancelResult:
        """Cancel active thinking/speaking turn and fence stale generations.

        Idempotent no-op if the controller is already idle.
        """
        if self.state == "idle":
            return CancelResult(
                did_cancel=False,
                cancelled_turn_id=self.turn_id,
                cancelled_generation_id=self.generation_id,
                min_valid_generation_id=self.generation_id,
                reason=reason,
            )
        cancelled_turn = self.turn_id
        cancelled_gen = self.generation_id
        self.generation_id += 1
        self._seq = 0
        self._barge_in_speech_ms = 0
        self.state = "idle"
        return CancelResult(
            did_cancel=True,
            cancelled_turn_id=cancelled_turn,
            cancelled_generation_id=cancelled_gen,
            min_valid_generation_id=self.generation_id,
            reason=reason,
        )

    def ingest_audio_frame(self, pcm_bytes: bytes) -> VADStepResult:
        """Feed one canonical 16 kHz ``s16le`` PCM frame through VAD state machine."""
        prob = self.vad.speech_probability(pcm_bytes)

        # Sustained barge-in detection while assistant is speaking or thinking.
        if self.state in {"speaking", "thinking"}:
            if prob >= self.barge_in_threshold:
                self._barge_in_speech_ms += self.frame_duration_ms
                if self._barge_in_speech_ms >= self.barge_in_min_speech_ms:
                    cancel = self.cancel(reason="barge_in")
                    self._utterance_buf.clear()
                    self._utterance_buf.extend(pcm_bytes)
                    self._silence_ms = 0
                    self.state = "listening"
                    return VADStepResult(
                        probability=prob,
                        event="barge_in_detected",
                        cancel=cancel,
                    )
            else:
                self._barge_in_speech_ms = 0
            return VADStepResult(probability=prob)

        # Idle -> speech_start
        if self.state == "idle":
            if prob >= self.speech_start_threshold:
                self._utterance_buf.clear()
                self._utterance_buf.extend(pcm_bytes)
                self._silence_ms = 0
                self.state = "listening"
                return VADStepResult(probability=prob, event="speech_start")
            return VADStepResult(probability=prob)

        # Listening -> accumulate audio and check EOS hangover
        self._utterance_buf.extend(pcm_bytes)
        if prob >= self.speech_start_threshold:
            self._silence_ms = 0
            return VADStepResult(probability=prob)

        self._silence_ms += self.frame_duration_ms
        if self._silence_ms >= self.eos_silence_ms:
            audio = bytes(self._utterance_buf)
            self._utterance_buf.clear()
            self._silence_ms = 0
            self.state = "idle"
            return VADStepResult(
                probability=prob,
                event="speech_end",
                finalized_audio=audio,
            )
        return VADStepResult(probability=prob)
