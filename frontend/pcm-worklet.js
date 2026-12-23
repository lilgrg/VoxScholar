/**
 * AudioWorkletProcessor that resamples browser microphone input (typically
 * 44.1 kHz or 48 kHz float32) down to VoxScholar's canonical wire format:
 *   16,000 Hz, 16-bit signed little-endian mono PCM (s16le), 512 samples/frame (32 ms).
 */
class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 512; // 32 ms @ 16 kHz (matches Silero VAD native window)
    this.resampleBuffer = [];
    this.outFrame = new Int16Array(this.frameSamples);
    this.outIndex = 0;
    this.ratio = sampleRate / this.targetRate;
    this.sourceCursor = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    for (let i = 0; i < channel.length; i += 1) {
      this.resampleBuffer.push(channel[i]);
    }

    // Linear-interpolated downsample to 16 kHz mono s16le.
    while (this.sourceCursor + 1 < this.resampleBuffer.length) {
      const idx = Math.floor(this.sourceCursor);
      const frac = this.sourceCursor - idx;
      const s0 = this.resampleBuffer[idx];
      const s1 = this.resampleBuffer[idx + 1];
      const sample = s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, sample));
      this.outFrame[this.outIndex] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      this.outIndex += 1;
      this.sourceCursor += this.ratio;

      if (this.outIndex >= this.frameSamples) {
        const packet = this.outFrame.buffer.slice(0);
        this.port.postMessage(packet, [packet]);
        this.outIndex = 0;
      }
    }

    const consumed = Math.floor(this.sourceCursor);
    if (consumed > 0) {
      this.resampleBuffer.splice(0, consumed);
      this.sourceCursor -= consumed;
    }

    return true;
  }
}

registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
