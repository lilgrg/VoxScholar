/**
 * VoxScholar zero-framework WebSocket voice client.
 *
 * Canonical wire contracts:
 *   - Uplink binary frames: raw 16 kHz, 16-bit signed LE mono PCM (512 samples / 32 ms)
 *   - Downlink binary frames: 12-byte big-endian header (>III: turn_id, generation_id, seq)
 *     followed by 16 kHz s16le mono PCM payload.
 *   - Barge-in fencing: `tts_cancel` immediately clears the playback ring buffer and
 *     advances `minValidGenerationId` so late audio frames are dropped in O(1).
 */

const SAMPLE_RATE_HZ = 16000;
const BINARY_HEADER_BYTES = 12;

class PlaybackRingBuffer {
  constructor(audioCtx) {
    this.audioCtx = audioCtx;
    this.nextStartTime = 0;
    this.activeSources = new Set();
    this.pendingBytes = 0;
    this.maxBufferSeconds = 1.0;
  }

  enqueue(pcmBytes) {
    const sampleCount = Math.floor(pcmBytes.byteLength / 2);
    if (sampleCount === 0) return;

    const now = this.audioCtx.currentTime;
    const queuedSeconds = Math.max(0, this.nextStartTime - now);
    if (queuedSeconds > this.maxBufferSeconds) {
      return; // Bound latency by dropping overflow frames
    }

    const view = new DataView(pcmBytes.buffer, pcmBytes.byteOffset, sampleCount * 2);
    const buffer = this.audioCtx.createBuffer(1, sampleCount, SAMPLE_RATE_HZ);
    const channelData = buffer.getChannelData(0);
    for (let i = 0; i < sampleCount; i += 1) {
      channelData[i] = view.getInt16(i * 2, true) / 0x8000;
    }

    const source = this.audioCtx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.audioCtx.destination);
    const startAt = Math.max(now + 0.064, this.nextStartTime);
    source.start(startAt);
    this.nextStartTime = startAt + buffer.duration;
    this.pendingBytes += pcmBytes.byteLength;
    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
      this.pendingBytes = Math.max(0, this.pendingBytes - pcmBytes.byteLength);
    };
  }

  clear() {
    for (const source of this.activeSources) {
      try {
        source.stop();
        source.disconnect();
      } catch {
        // Already ended
      }
    }
    this.activeSources.clear();
    this.nextStartTime = 0;
    this.pendingBytes = 0;
  }
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(markdown) {
  const escaped = escapeHtml(markdown || "");
  const lines = escaped.split(/\r?\n/);
  const out = [];
  let inList = false;

  const formatInline = (line) =>
    line
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    if (/^###\s+/.test(line)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h3>${formatInline(line.replace(/^###\s+/, ""))}</h3>`);
    } else if (/^##\s+/.test(line)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h2>${formatInline(line.replace(/^##\s+/, ""))}</h2>`);
    } else if (/^#\s+/.test(line)) {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<h1>${formatInline(line.replace(/^#\s+/, ""))}</h1>`);
    } else if (/^[-*]\s+/.test(line)) {
      if (!inList) { out.push("<ul>"); inList = true; }
      out.push(`<li>${formatInline(line.replace(/^[-*]\s+/, ""))}</li>`);
    } else if (line.trim() === "") {
      if (inList) { out.push("</ul>"); inList = false; }
    } else {
      if (inList) { out.push("</ul>"); inList = false; }
      out.push(`<p>${formatInline(line)}</p>`);
    }
  }
  if (inList) out.push("</ul>");
  return out.join("\n") || '<p class="placeholder">No memo content yet.</p>';
}

class VoxScholarClient {
  constructor() {
    this.ws = null;
    this.audioCtx = null;
    this.playback = null;
    this.micStream = null;
    this.workletNode = null;
    this.sessionId = null;

    // Monotonic fencing state mirroring server (turn_id, generation_id)
    this.activeTurnId = 0;
    this.activeGenerationId = 0;
    this.minValidGenerationId = 0;
    this.memoBuffer = "";

    this.els = {
      connectBtn: document.getElementById("connect-btn"),
      micBtn: document.getElementById("mic-btn"),
      bargeInBtn: document.getElementById("bargein-btn"),
      connBadge: document.getElementById("connection-badge"),
      stateBadge: document.getElementById("state-badge"),
      fenceBadge: document.getElementById("fence-badge"),
      latencyBadge: document.getElementById("latency-badge"),
      transcriptLog: document.getElementById("transcript-log"),
      memoContent: document.getElementById("memo-content"),
      memoStatus: document.getElementById("memo-status"),
      citationsList: document.getElementById("citations-list"),
      textForm: document.getElementById("text-form"),
      textInput: document.getElementById("text-input"),
      sendTextBtn: document.getElementById("send-text-btn"),
      dropZone: document.getElementById("drop-zone"),
      fileInput: document.getElementById("file-input"),
      uploadList: document.getElementById("upload-list"),
    };

    this.bindEvents();
  }

  bindEvents() {
    this.els.connectBtn.addEventListener("click", () => this.toggleConnection());
    this.els.micBtn.addEventListener("click", () => this.toggleMic());
    this.els.bargeInBtn.addEventListener("click", () => this.sendBargeIn());
    this.els.textForm.addEventListener("submit", (e) => {
      e.preventDefault();
      this.sendTextFallback();
    });

    this.els.dropZone.addEventListener("click", () => this.els.fileInput.click());
    this.els.fileInput.addEventListener("change", (e) => {
      if (e.target.files) this.uploadFiles(e.target.files);
      e.target.value = "";
    });
    this.els.dropZone.addEventListener("dragover", (e) => {
      e.preventDefault();
      this.els.dropZone.classList.add("dragover");
    });
    this.els.dropZone.addEventListener("dragleave", () => {
      this.els.dropZone.classList.remove("dragover");
    });
    this.els.dropZone.addEventListener("drop", (e) => {
      e.preventDefault();
      this.els.dropZone.classList.remove("dragover");
      if (e.dataTransfer?.files) this.uploadFiles(e.dataTransfer.files);
    });
  }

  setTurnState(state) {
    this.els.stateBadge.textContent = state;
    this.els.stateBadge.className = `badge badge-${state}`;
  }

  updateFenceBadge() {
    this.els.fenceBadge.textContent = `turn ${this.activeTurnId} · gen ${this.activeGenerationId}`;
  }

  appendTranscriptEntry(roleClass, label, text) {
    const placeholder = this.els.transcriptLog.querySelector(".placeholder");
    if (placeholder) placeholder.remove();
    const div = document.createElement("div");
    div.className = `entry ${roleClass}`;
    div.innerHTML = `<span class="entry-label">${escapeHtml(label)}</span>${escapeHtml(text)}`;
    this.els.transcriptLog.appendChild(div);
    this.els.transcriptLog.scrollTop = this.els.transcriptLog.scrollHeight;
  }

  async ensureAudioContext() {
    if (!this.audioCtx) {
      this.audioCtx = new AudioContext({ sampleRate: SAMPLE_RATE_HZ });
      this.playback = new PlaybackRingBuffer(this.audioCtx);
    }
    if (this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }
  }

  toggleConnection() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.stopMic();
      this.ws.close();
      return;
    }
    this.connect();
  }

  async connect() {
    await this.ensureAudioContext();
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const host = window.location.host || "localhost:8000";
    this.ws = new WebSocket(`${proto}://${host}/ws/voice`);
    this.ws.binaryType = "arraybuffer";

    this.ws.onopen = () => {
      this.els.connBadge.textContent = "Connected";
      this.els.connBadge.className = "badge badge-connected";
      this.els.connectBtn.textContent = "Disconnect";
      this.els.micBtn.disabled = false;
      this.els.bargeInBtn.disabled = false;
      this.els.sendTextBtn.disabled = false;

      this.ws.send(JSON.stringify({
        type: "session_start",
        protocol_version: "1.0",
        session_id: this.sessionId,
        audio_format: {
          input_sample_rate: SAMPLE_RATE_HZ,
          output_sample_rate: SAMPLE_RATE_HZ,
          encoding: "s16le",
          channels: 1,
          frame_duration_ms: 32,
        },
        options: {
          voice: "af_heart",
          doc_ids: null,
          enable_external_search: true,
          emit_thinking_ack: true,
        },
        ts: Date.now(),
      }));
    };

    this.ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        this.handleBinaryFrame(event.data);
      } else {
        this.handleJsonFrame(JSON.parse(event.data));
      }
    };

    this.ws.onclose = () => {
      this.stopMic();
      this.playback?.clear();
      this.els.connBadge.textContent = "Disconnected";
      this.els.connBadge.className = "badge badge-muted";
      this.els.connectBtn.textContent = "Connect";
      this.els.micBtn.disabled = true;
      this.els.bargeInBtn.disabled = true;
      this.els.sendTextBtn.disabled = true;
      this.setTurnState("idle");
    };
  }

  handleBinaryFrame(arrayBuffer) {
    if (arrayBuffer.byteLength <= BINARY_HEADER_BYTES || !this.playback) return;
    const view = new DataView(arrayBuffer);
    // 12-byte big-endian fencing header: >III (turn_id, generation_id, seq)
    const turnId = view.getUint32(0, false);
    const generationId = view.getUint32(4, false);
    const _seq = view.getUint32(8, false);

    // Deterministic O(1) stale-frame drop fence
    if (generationId < this.minValidGenerationId || turnId < this.activeTurnId) {
      return;
    }

    const pcmBytes = new Uint8Array(arrayBuffer, BINARY_HEADER_BYTES);
    this.playback.enqueue(pcmBytes);
  }

  handleJsonFrame(msg) {
    switch (msg.type) {
      case "session_ack":
        this.sessionId = msg.session_id;
        this.setTurnState("idle");
        break;
      case "vad_event":
        if (msg.state === "speech_start") this.setTurnState("listening");
        if (msg.state === "barge_in_detected") this.setTurnState("cancelling");
        break;
      case "transcript":
        this.activeTurnId = Math.max(this.activeTurnId, msg.turn_id);
        this.updateFenceBadge();
        if (msg.is_final && msg.text) {
          this.appendTranscriptEntry("entry-user", `User (turn ${msg.turn_id})`, msg.text);
          this.setTurnState("processing");
        }
        break;
      case "ack_started":
        this.activeTurnId = Math.max(this.activeTurnId, msg.turn_id);
        this.activeGenerationId = Math.max(this.activeGenerationId, msg.generation_id);
        this.updateFenceBadge();
        this.appendTranscriptEntry("entry-ack", "Ack", msg.text);
        this.setTurnState("speaking");
        break;
      case "brief_sentence":
        if (msg.generation_id < this.minValidGenerationId) return;
        this.appendTranscriptEntry("entry-brief", "VoxScholar", msg.text);
        break;
      case "memo_delta":
        if (msg.generation_id < this.minValidGenerationId) return;
        this.memoBuffer += msg.delta;
        this.els.memoStatus.textContent = "streaming";
        this.els.memoContent.innerHTML = renderMarkdown(this.memoBuffer);
        break;
      case "memo_update":
        if (msg.generation_id < this.minValidGenerationId) return;
        this.memoBuffer = msg.markdown;
        this.els.memoStatus.textContent = msg.status;
        this.els.memoContent.innerHTML = renderMarkdown(msg.markdown);
        this.renderCitations(msg.citations || []);
        break;
      case "tts_start":
        this.activeTurnId = Math.max(this.activeTurnId, msg.turn_id);
        this.activeGenerationId = Math.max(this.activeGenerationId, msg.generation_id);
        this.updateFenceBadge();
        this.setTurnState("speaking");
        break;
      case "tts_cancel":
        this.minValidGenerationId = Math.max(this.minValidGenerationId, msg.min_valid_generation_id);
        this.playback?.clear();
        this.setTurnState("cancelling");
        break;
      case "turn_complete":
        if (msg.metrics?.ttfa_ms != null) {
          this.els.latencyBadge.textContent = `TTFA: ${msg.metrics.ttfa_ms} ms`;
        }
        this.setTurnState("idle");
        break;
      case "error":
        this.appendTranscriptEntry("entry-ack", `Error (${msg.code})`, msg.message);
        break;
      default:
        break;
    }
  }

  renderCitations(citations) {
    this.els.citationsList.innerHTML = "";
    for (const c of citations) {
      const li = document.createElement("li");
      li.className = "citation-chip";
      li.textContent = `[${c.filename}, p. ${c.page_number}]`;
      if (c.section_title) li.title = c.section_title;
      this.els.citationsList.appendChild(li);
    }
  }

  async toggleMic() {
    if (this.micStream) {
      this.stopMic();
      return;
    }
    await this.ensureAudioContext();
    await this.audioCtx.audioWorklet.addModule("./pcm-worklet.js");
    this.micStream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    const source = this.audioCtx.createMediaStreamSource(this.micStream);
    this.workletNode = new AudioWorkletNode(this.audioCtx, "pcm-capture-processor");
    this.workletNode.port.onmessage = (event) => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(event.data);
      }
    };
    source.connect(this.workletNode);
    this.els.micBtn.textContent = "Stop Mic";
    this.els.micBtn.classList.add("active");
    this.setTurnState("listening");
  }

  stopMic() {
    if (this.workletNode) {
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.micStream) {
      for (const track of this.micStream.getTracks()) track.stop();
      this.micStream = null;
    }
    this.els.micBtn.textContent = "Start Mic";
    this.els.micBtn.classList.remove("active");
  }

  sendBargeIn() {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.playback?.clear();
    this.setTurnState("cancelling");
    this.ws.send(JSON.stringify({
      type: "barge_in",
      reason: "user_button",
      cancelled_turn_id: this.activeTurnId,
      ts: Date.now(),
    }));
  }

  sendTextFallback() {
    const text = this.els.textInput.value.trim();
    if (!text || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.memoBuffer = "";
    this.els.textInput.value = "";
    this.setTurnState("processing");
    this.appendTranscriptEntry("entry-user", "User (text)", text);
    this.ws.send(JSON.stringify({
      type: "user_text_fallback",
      text,
      ts: Date.now(),
    }));
  }

  async uploadFiles(fileList) {
    for (const file of fileList) {
      const li = document.createElement("li");
      li.className = "upload-item";
      li.innerHTML = `<span>${escapeHtml(file.name)}</span><span>uploading...</span>`;
      this.els.uploadList.prepend(li);

      const form = new FormData();
      form.append("file", file);
      form.append("mode", "sync");

      try {
        const res = await fetch("/api/v1/documents/ingest", { method: "POST", body: form });
        const statusSpan = li.lastElementChild;
        if (res.ok) {
          const data = await res.json();
          statusSpan.textContent = data.status || "indexed";
          statusSpan.style.color = "var(--success)";
        } else {
          statusSpan.textContent = `error ${res.status}`;
          statusSpan.style.color = "var(--danger)";
        }
      } catch {
        const statusSpan = li.lastElementChild;
        statusSpan.textContent = "network error";
        statusSpan.style.color = "var(--danger)";
      }
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new VoxScholarClient();
});
