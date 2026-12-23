"""Integration tests for the /ws/voice WebSocket protocol lifecycle."""

from __future__ import annotations

import json
import struct
import time

import pytest
from fastapi.testclient import TestClient

from voxscholar.voice.audio_codec import AudioFrameCodec
from voxscholar.voice.speech_sanitizer import validate_tts_buffer


def _now_ms() -> int:
    return int(time.time() * 1000)


@pytest.mark.integration
def test_ws_voice_full_lifecycle_text_fallback_and_binary_frames(client: TestClient) -> None:
    # Seed a document so research produces grounded citations and memo.
    ingest_res = client.post(
        "/api/v1/documents/ingest",
        files={
            "file": (
                "rag_pipeline_rfc.md",
                b"# Chunking\nChild chunks target 384 tokens with overlap capped at 64 tokens.\n",
                "text/markdown",
            )
        },
    )
    assert ingest_res.status_code == 200

    with client.websocket_connect("/ws/voice") as ws:
        # 1. session_start -> session_ack
        ws.send_text(
            json.dumps(
                {
                    "type": "session_start",
                    "protocol_version": "1.0",
                    "options": {"enable_external_search": False, "emit_thinking_ack": True},
                    "ts": _now_ms(),
                }
            )
        )
        ack = json.loads(ws.receive_text())
        assert ack["type"] == "session_ack"
        assert ack["server_audio_format"]["downlink_header_bytes"] == 12
        assert ack["server_audio_format"]["sample_rate"] == 16000

        # 2. ping -> pong
        ws.send_text(json.dumps({"type": "ping", "seq": 7, "ts": _now_ms()}))
        pong = json.loads(ws.receive_text())
        assert pong["type"] == "pong"
        assert pong["seq"] == 7

        # 3. barge_in while idle -> safe no-op tts_cancel (generation not bumped)
        ws.send_text(json.dumps({"type": "barge_in", "reason": "test_idle", "ts": _now_ms()}))
        idle_cancel = json.loads(ws.receive_text())
        assert idle_cancel["type"] == "tts_cancel"
        assert idle_cancel["cancelled_generation_id"] == idle_cancel["min_valid_generation_id"]

        # 4. user_text_fallback -> memo_update, brief_sentence, binary TTS frames, turn_complete
        ws.send_text(
            json.dumps(
                {
                    "type": "user_text_fallback",
                    "text": "What is the child chunk overlap token count?",
                    "ts": _now_ms(),
                }
            )
        )

        json_events: list[dict[str, object]] = []
        binary_frames: list[bytes] = []
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                binary_frames.append(msg["bytes"])
            elif msg.get("text") is not None:
                event = json.loads(msg["text"])
                json_events.append(event)
                if event["type"] == "turn_complete":
                    break

        event_types = [e["type"] for e in json_events]
        assert "transcript" in event_types
        assert "memo_update" in event_types
        assert "brief_sentence" in event_types
        assert "tts_start" in event_types
        assert "tts_end" in event_types
        assert "turn_complete" in event_types

        # Every brief_sentence must be TTS-safe (zero Markdown/forbidden chars)
        for ev in json_events:
            if ev["type"] == "brief_sentence":
                assert validate_tts_buffer(str(ev["text"])) == (True, [])

        # Every binary frame must carry a valid 12-byte >III header with monotonic seq
        assert len(binary_frames) > 0
        prev_seq = -1
        for raw_frame in binary_frames:
            assert len(raw_frame) >= 12
            turn_id, gen_id, seq = struct.unpack(">III", raw_frame[:12])
            decoded = AudioFrameCodec.decode(raw_frame)
            assert (decoded.turn_id, decoded.generation_id, decoded.seq) == (turn_id, gen_id, seq)
            assert turn_id >= 1
            assert gen_id >= 1
            assert seq == prev_seq + 1
            prev_seq = seq
            assert len(decoded.pcm_bytes) % 2 == 0
