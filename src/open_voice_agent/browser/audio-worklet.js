class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new Int16Array(2048);
    this.offset = 0;
    this.running = true;
    this.port.onmessage = (event) => {
      if (event.data?.type === "stop") {
        this.flush();
        this.running = false;
        this.port.postMessage({ type: "stopped" });
      }
    };
  }

  flush() {
    if (this.offset === 0) return;
    const finalChunk = this.chunk.slice(0, this.offset);
    this.port.postMessage(finalChunk.buffer, [finalChunk.buffer]);
    this.offset = 0;
  }

  process(inputs) {
    if (!this.running) return false;
    const input = inputs[0]?.[0];
    if (!input) return true;

    for (let index = 0; index < input.length; index += 1) {
      const sample = Math.max(-1, Math.min(1, input[index]));
      this.chunk[this.offset] = sample < 0 ? sample * 32768 : sample * 32767;
      this.offset += 1;
      if (this.offset === this.chunk.length) {
        const completed = this.chunk;
        this.port.postMessage(completed.buffer, [completed.buffer]);
        this.chunk = new Int16Array(2048);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCaptureProcessor);
