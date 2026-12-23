"""Full-duplex ``/ws/voice`` WebSocket handler implementing v1.0 wire contract.

Binary downlink frames strictly use the 12-byte big-endian ``>III`` fencing
header ``(turn_id, generation_id, seq)`` followed by 16 kHz ``s16le`` mono PCM.
Cancellation always emits ``tts_cancel`` and bumps ``generation_id`` so stale
audio frames are dropped cleanly.
"""

from __future__ import annotations

import asyncio
import json
import time
from uuid import UUID, uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from voxscholar.agent.engine import ResearchEngine
from voxscholar.api.schemas import (
    CitationSchema,
    WSServerAckStarted,
    WSServerAudioFormat,
    WSServerBriefSentence,
    WSServerError,
    WSServerMemoUpdate,
    WSServerPong,
    WSServerSessionAck,
    WSServerTranscript,
    WSServerTTSCancel,
    WSServerTTSEnd,
    WSServerTTSStart,
    WSServerTurnComplete,
    WSServerVADEvent,
    WSTurnMetrics,
)
from voxscholar.config import CANONICAL_SAMPLE_RATE_HZ
from voxscholar.observability.logging import get_logger
from voxscholar.observability.tracing import new_trace_id, start_span
from voxscholar.providers.base import STTProvider, TTSProvider
from voxscholar.storage.models import TurnRecord
from voxscholar.storage.repository import DocumentStore
from voxscholar.voice.router_ack import classify_query
from voxscholar.voice.session import CancelResult, VoiceTurnController
from voxscholar.voice.speech_sanitizer import sanitize_for_tts, split_into_sentences

_logger = get_logger("voxscholar.ws")

router = APIRouter(tags=["voice"])


def _now_ms() -> int:
    return int(time.time() * 1000)


async def _send_json(ws: WebSocket, model: object) -> None:
    if hasattr(model, "model_dump_json"):
        await ws.send_text(model.model_dump_json())  # type: ignore[attr-defined]
    else:
        await ws.send_text(json.dumps(model))


@router.websocket("/ws/voice")
async def voice_websocket(ws: WebSocket) -> None:
    """Bidirectional voice + structured memo WebSocket session."""
    await ws.accept()
    app_state = ws.app.state
    settings = app_state.settings
    providers = app_state.providers
    store: DocumentStore = app_state.store
    engine: ResearchEngine = app_state.engine
    stt: STTProvider = providers.stt
    tts: TTSProvider = providers.tts

    session_id: UUID = uuid4()
    voice_name: str = settings.TTS_VOICE
    doc_ids: list[UUID] | None = None
    enable_external_search: bool = True
    emit_thinking_ack: bool = True

    controller = VoiceTurnController(
        eos_silence_ms=settings.VAD_EOS_SILENCE_MS,
        barge_in_threshold=settings.VAD_BARGE_IN_THRESHOLD,
        barge_in_min_speech_ms=settings.VAD_BARGE_IN_MIN_SPEECH_MS,
    )
    active_task: asyncio.Task[None] | None = None
    send_lock = asyncio.Lock()

    async def safe_send_json(model: object) -> None:
        async with send_lock:
            await _send_json(ws, model)

    async def safe_send_bytes(payload: bytes) -> None:
        async with send_lock:
            await ws.send_bytes(payload)

    async def emit_cancel(cancel: CancelResult) -> None:
        nonlocal active_task
        if active_task is not None and not active_task.done():
            active_task.cancel()
        await safe_send_json(
            WSServerTTSCancel(
                cancelled_turn_id=cancel.cancelled_turn_id,
                cancelled_generation_id=cancel.cancelled_generation_id,
                min_valid_generation_id=cancel.min_valid_generation_id,
                reason=cancel.reason,
                ts=_now_ms(),
            )
        )

    async def stream_tts_segment(
        *,
        turn_id: int,
        generation_id: int,
        segment: str,
        text: str,
        sentence_index: int = 0,
    ) -> tuple[bool, int]:
        """Stream sanitized text as fenced binary PCM frames. Returns ``(completed, bytes_sent)``."""
        clean = sanitize_for_tts(text)
        if not clean or not controller.is_generation_valid(generation_id):
            return False, 0

        await safe_send_json(
            WSServerTTSStart(
                turn_id=turn_id,
                generation_id=generation_id,
                segment="ack" if segment == "ack" else "brief",
                sentence_index=sentence_index,
                sample_rate=tts.sample_rate_hz or CANONICAL_SAMPLE_RATE_HZ,
                ts=_now_ms(),
            )
        )

        total_bytes = 0
        with start_span("tts", attributes={"segment": segment, "turn_id": turn_id}):
            async for chunk in tts.synthesize_stream(clean, voice=voice_name):
                if not controller.is_generation_valid(generation_id):
                    return False, total_bytes
                frame = controller.pack_tts_frame(generation_id, chunk.pcm_bytes)
                if frame is None:
                    return False, total_bytes
                await safe_send_bytes(frame)
                total_bytes += len(chunk.pcm_bytes)

        await safe_send_json(
            WSServerTTSEnd(
                turn_id=turn_id,
                generation_id=generation_id,
                segment="ack" if segment == "ack" else "brief",
                total_bytes=total_bytes,
                duration_ms=int((total_bytes / 2) / tts.sample_rate_hz * 1000)
                if total_bytes
                else 0,
                ts=_now_ms(),
            )
        )
        return True, total_bytes

    async def run_turn(user_text: str, *, modality: str, vad_to_stt_ms: int = 0) -> None:
        turn_id, gen_id = controller.start_turn()
        trace_id = new_trace_id()
        turn_start = time.perf_counter()
        ttfa_ms = 0
        interrupted = False

        try:
            with start_span(
                "turn", trace_id=trace_id, attributes={"modality": modality, "turn_id": turn_id}
            ):
                await safe_send_json(
                    WSServerTranscript(
                        turn_id=turn_id,
                        is_final=True,
                        text=user_text,
                        language=settings.STT_LANGUAGE,
                        confidence=1.0,
                        stt_ms=vad_to_stt_ms,
                        ts=_now_ms(),
                    )
                )

                # Overlap deep-research execution with the spoken ack so ack audio
                # masks retrieval/planner latency rather than stacking sequentially.
                research_task = asyncio.create_task(
                    engine.run(
                        user_text,
                        doc_ids=doc_ids,
                        enable_external_search=enable_external_search,
                        max_critic_loops=settings.MAX_CRITIC_LOOPS,
                    )
                )
                try:
                    decision = classify_query(user_text)
                    if emit_thinking_ack and decision.ack_text:
                        controller.begin_speaking()
                        await safe_send_json(
                            WSServerAckStarted(
                                turn_id=turn_id,
                                generation_id=gen_id,
                                text=decision.ack_text,
                                ts=_now_ms(),
                            )
                        )
                        completed_ack, ack_bytes = await stream_tts_segment(
                            turn_id=turn_id,
                            generation_id=gen_id,
                            segment="ack",
                            text=decision.ack_text,
                        )
                        if ack_bytes > 0 and ttfa_ms == 0:
                            ttfa_ms = int((time.perf_counter() - turn_start) * 1000)
                        if not completed_ack:
                            research_task.cancel()
                            interrupted = True
                            return

                    result = await research_task
                except BaseException:
                    if not research_task.done():
                        research_task.cancel()
                    raise
                if not controller.is_generation_valid(gen_id):
                    interrupted = True
                    return

                citation_models = [
                    CitationSchema(
                        citation_id=c.citation_id,
                        source_type=c.source_type,
                        doc_id=c.doc_id,
                        filename=c.filename,
                        page_number=c.page_number,
                        section_title=c.section_title,
                        chunk_id=c.chunk_id,
                        url=c.url,
                        snippet=c.snippet,
                    )
                    for c in result.citations
                ]

                await safe_send_json(
                    WSServerMemoUpdate(
                        turn_id=turn_id,
                        generation_id=gen_id,
                        revision=1,
                        status="final",
                        markdown=result.research_memo,
                        citations=citation_models,
                        ts=_now_ms(),
                    )
                )

                controller.begin_speaking()
                sentences = split_into_sentences(result.spoken_brief)
                for idx, sentence in enumerate(sentences):
                    if not controller.is_generation_valid(gen_id):
                        interrupted = True
                        return
                    await safe_send_json(
                        WSServerBriefSentence(
                            turn_id=turn_id,
                            generation_id=gen_id,
                            sentence_index=idx,
                            text=sentence,
                            ts=_now_ms(),
                        )
                    )
                    ok, sent_bytes = await stream_tts_segment(
                        turn_id=turn_id,
                        generation_id=gen_id,
                        segment="brief",
                        text=sentence,
                        sentence_index=idx,
                    )
                    if sent_bytes > 0 and ttfa_ms == 0:
                        ttfa_ms = int((time.perf_counter() - turn_start) * 1000)
                    if not ok:
                        interrupted = True
                        return

                controller.finish_speaking()
                total_ms = int((time.perf_counter() - turn_start) * 1000)
                await store.save_turn(
                    TurnRecord(
                        session_id=session_id,
                        turn_id=turn_id,
                        input_modality="voice" if modality == "voice" else "text",
                        user_transcript=user_text,
                        spoken_brief=result.spoken_brief,
                        research_memo=result.research_memo,
                        citations=[c.model_dump(mode="json") for c in citation_models],
                        interrupted=interrupted,
                        ttfa_ms=ttfa_ms,
                        total_ms=total_ms,
                        trace_id=trace_id,
                    )
                )
                await safe_send_json(
                    WSServerTurnComplete(
                        turn_id=turn_id,
                        generation_id=gen_id,
                        interrupted=interrupted,
                        answerability=result.answerability,
                        metrics=WSTurnMetrics(
                            vad_to_stt_ms=vad_to_stt_ms,
                            ttfa_ms=ttfa_ms,
                            agent_total_ms=result.latency_ms.total,
                            total_turn_ms=total_ms,
                        ),
                        trace_id=trace_id,
                        ts=_now_ms(),
                    )
                )
        except asyncio.CancelledError:
            _logger.info("voice_turn_cancelled", session_id=str(session_id), turn_id=turn_id)
        except Exception as exc:
            _logger.error("voice_turn_error", error=str(exc), session_id=str(session_id))
            await safe_send_json(
                WSServerError(
                    code="TURN_EXECUTION_ERROR",
                    message=str(exc),
                    fatal=False,
                    retryable=True,
                    turn_id=turn_id,
                    trace_id=trace_id,
                    ts=_now_ms(),
                )
            )
            if controller.state == "speaking":
                controller.finish_speaking()
            else:
                controller.cancel(reason="turn_error")

    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                pcm_frame: bytes = message["bytes"]
                with start_span("vad"):
                    step = controller.ingest_audio_frame(pcm_frame)

                if step.event == "speech_start":
                    await safe_send_json(
                        WSServerVADEvent(
                            state="speech_start",
                            turn_id=controller.turn_id,
                            probability=step.probability,
                            ts=_now_ms(),
                        )
                    )
                elif step.event == "barge_in_detected" and step.cancel is not None:
                    await safe_send_json(
                        WSServerVADEvent(
                            state="barge_in_detected",
                            turn_id=step.cancel.cancelled_turn_id,
                            probability=step.probability,
                            ts=_now_ms(),
                        )
                    )
                    await emit_cancel(step.cancel)
                elif step.event == "speech_end" and step.finalized_audio:
                    await safe_send_json(
                        WSServerVADEvent(
                            state="speech_end",
                            turn_id=controller.turn_id,
                            probability=step.probability,
                            ts=_now_ms(),
                        )
                    )
                    with start_span("stt"):
                        transcript = await stt.transcribe(
                            step.finalized_audio,
                            sample_rate_hz=CANONICAL_SAMPLE_RATE_HZ,
                            language=settings.STT_LANGUAGE,
                        )
                    if transcript.text.strip():
                        if active_task is not None and not active_task.done():
                            cancel_ev = controller.cancel(reason="superseded_by_new_utterance")
                            active_task.cancel()
                            if cancel_ev is not None:
                                await emit_cancel(cancel_ev)
                        active_task = asyncio.create_task(
                            run_turn(
                                transcript.text.strip(),
                                modality="voice",
                                vad_to_stt_ms=transcript.duration_ms,
                            )
                        )
                continue

            raw_text = message.get("text")
            if raw_text is None:
                continue
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                await safe_send_json(
                    WSServerError(
                        code="INVALID_JSON",
                        message="Expected valid JSON control frame.",
                        fatal=False,
                        ts=_now_ms(),
                    )
                )
                continue

            msg_type = data.get("type")
            if msg_type == "session_start":
                if data.get("session_id"):
                    try:
                        session_id = UUID(str(data["session_id"]))
                    except ValueError:
                        session_id = uuid4()
                opts = data.get("options") or {}
                voice_name = str(opts.get("voice") or voice_name)
                if isinstance(opts.get("doc_ids"), list):
                    doc_ids = [UUID(str(d)) for d in opts["doc_ids"]]
                enable_external_search = bool(opts.get("enable_external_search", True))
                emit_thinking_ack = bool(opts.get("emit_thinking_ack", True))
                await safe_send_json(
                    WSServerSessionAck(
                        session_id=session_id,
                        server_audio_format=WSServerAudioFormat(
                            sample_rate=CANONICAL_SAMPLE_RATE_HZ,
                            encoding="s16le",
                            channels=1,
                            frame_duration_ms=32,
                            downlink_header_bytes=12,
                        ),
                        active_providers=dict(providers.names),
                        ts=_now_ms(),
                    )
                )
            elif msg_type == "ping":
                await safe_send_json(WSServerPong(seq=int(data.get("seq", 0)), ts=_now_ms()))
            elif msg_type == "barge_in":
                cancel = controller.cancel(reason=str(data.get("reason", "user_interrupt")))
                await emit_cancel(cancel)
            elif msg_type == "user_text_fallback":
                text = str(data.get("text", "")).strip()
                if not text:
                    await safe_send_json(
                        WSServerError(
                            code="EMPTY_TEXT",
                            message="Text query cannot be blank.",
                            fatal=False,
                            ts=_now_ms(),
                        )
                    )
                    continue
                if active_task is not None and not active_task.done():
                    cancel = controller.cancel(reason="superseded_by_text")
                    await emit_cancel(cancel)
                active_task = asyncio.create_task(run_turn(text, modality="text"))
            else:
                await safe_send_json(
                    WSServerError(
                        code="UNKNOWN_FRAME_TYPE",
                        message=f"Unsupported control frame type: {msg_type!r}",
                        fatal=False,
                        ts=_now_ms(),
                    )
                )
    except WebSocketDisconnect:
        _logger.info("ws_disconnected", session_id=str(session_id))
    finally:
        if active_task is not None and not active_task.done():
            active_task.cancel()
