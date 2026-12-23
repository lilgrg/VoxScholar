"""Concurrency load test: 10 simultaneous /ws/voice sessions with zero corruption."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from voxscholar.voice.audio_codec import AudioFrameCodec


def _run_single_session(client: TestClient, idx: int) -> tuple[int, int, bool]:
    ts = int(time.time() * 1000)
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_text(
            json.dumps(
                {
                    "type": "session_start",
                    "protocol_version": "1.0",
                    "options": {"enable_external_search": False, "emit_thinking_ack": False},
                    "ts": ts,
                }
            )
        )
        ack = json.loads(ws.receive_text())
        assert ack["type"] == "session_ack"

        ws.send_text(
            json.dumps(
                {
                    "type": "user_text_fallback",
                    "text": f"Session {idx}: what is the child chunk overlap token count?",
                    "ts": ts,
                }
            )
        )

        frames = 0
        saw_memo = False
        saw_complete = False
        prev_seq = -1
        while True:
            msg = ws.receive()
            if msg.get("bytes") is not None:
                decoded = AudioFrameCodec.decode(msg["bytes"])
                assert decoded.turn_id >= 1
                assert decoded.generation_id >= 1
                assert decoded.seq == prev_seq + 1
                assert len(decoded.pcm_bytes) > 0
                assert len(decoded.pcm_bytes) % 2 == 0
                prev_seq = decoded.seq
                frames += 1
            elif msg.get("text") is not None:
                event = json.loads(msg["text"])
                if event["type"] == "memo_update":
                    saw_memo = True
                elif event["type"] == "turn_complete":
                    saw_complete = True
                    break

        return idx, frames, (saw_memo and saw_complete)


@pytest.mark.load
def test_ten_concurrent_ws_voice_sessions(client: TestClient) -> None:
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

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda i: _run_single_session(client, i), range(10)))

    assert len(results) == 10
    for _idx, frame_count, ok in results:
        assert ok is True
        assert frame_count > 0
