const connDot = document.getElementById("connDot");
const latencyPill = document.getElementById("latencyPill");
const personaSelect = document.getElementById("personaSelect");
const voiceSelect = document.getElementById("voiceSelect");
const speedSelect = document.getElementById("speedSelect");
const clearBtn = document.getElementById("clearBtn");
const orbWrap = document.getElementById("orbWrap");
const statusText = document.getElementById("statusText");
const chatFeed = document.getElementById("chatFeed");
const emptyHint = document.getElementById("emptyHint");
const micBtn = document.getElementById("micBtn");
const micLabel = document.getElementById("micLabel");
const textForm = document.getElementById("textForm");
const textInput = document.getElementById("textInput");
const interruptBtn = document.getElementById("interruptBtn");

const STATE_LABELS = {
  idle: "随时在听，直接开口或输入文字",
  listening: "正在听你说...",
  thinking: "思考中...",
  speaking: "正在回答...",
};

let ws = null;
let ttsSampleRate = 24000;
let activeTurnId = 0;
let cancelledTurnId = 0;

let audioCtx = null;
let micStream = null;
let micSource = null;
let micWorklet = null;
let micActive = false;
let micStarting = false;
let visualLevel = 0;
let playbackSpeed = 1.15;
let playerPlaying = false;
let serverState = "idle";

let workletModulePromise = null;
let playerNode = null;
let playerReady = null;
let playerFailed = false;
let pendingPcm = [];
let fallbackGain = null;
let fallbackSources = [];
let fallbackNextTime = 0;

let liveUserEl = null;
const assistantEls = new Map();

const WORKLET_CODE = `
class Pcm16Downsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.phase = 0;
    this.buf = [];
    this.frameSize = 512;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    let pos = this.phase;
    while (pos < ch.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      let raw;
      if (this.ratio >= 2 && idx > 0 && idx + 1 < ch.length) {
        // Lightweight 3-tap triangular anti-aliasing filter for 48k -> 16k decimation.
        raw = 0.25 * ch[idx - 1] + 0.5 * ch[idx] + 0.25 * ch[idx + 1];
      } else {
        const s0 = ch[idx] || 0;
        const s1 = idx + 1 < ch.length ? ch[idx + 1] : s0;
        raw = s0 + (s1 - s0) * frac;
      }
      const s = Math.max(-1, Math.min(1, raw));
      this.buf.push(s < 0 ? s * 32768 : s * 32767);
      pos += this.ratio;
    }
    this.phase = pos - ch.length;
    while (this.buf.length >= this.frameSize) {
      const slice = this.buf.splice(0, this.frameSize);
      const pcm = new Int16Array(slice);
      let sum = 0;
      for (let i = 0; i < pcm.length; i++) sum += (pcm[i] / 32768) ** 2;
      const rms = Math.sqrt(sum / pcm.length);
      this.port.postMessage({ pcm: pcm.buffer, rms }, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm16-downsampler", Pcm16Downsampler);

class PcmStreamPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.srcRate = 24000;
    this.capacity = 24000 * 120; // 120s buffer so fast-than-realtime TTS never overflows
    this.ring = new Float32Array(this.capacity);
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.frac = 0;
    this.jitterSec = 0.045;
    this.maxJitterSec = 0.095;
    this.fadeSec = 0.006;
    this.dcPrevIn = 0;
    this.dcPrevOut = 0;
    this.drainWaitSec = 0.9; // Survive inter-clause TTS gaps without false fade-outs
    this.streamEnded = false;
    this.mode = "priming";
    this.gain = 0;
    this.lastOut = 0;
    this.tailLeft = 0;
    this.tailTotal = 1;
    this.tailFrom = 0;
    this.sinceWrite = 0;
    this.dropLeft = 0;
    this.flushLeft = 0;
    this.flushTotal = 1;
    this.underruns = 0;
    this.meterCounter = 0;
    this.agcGain = 5.0;
    this.envRms = 0.025;
    this.targetRms = 0.14;
    this.maxAgcGain = 8.0;
    // Pitch-preserving WSOLA time-scale state (24 kHz)
    this.speed = 1.15;
    this.wsolaWin = 768; // 32 ms @ 24 kHz
    this.wsolaHop = 384; // 16 ms (50% Hann overlap)
    this.wsolaSearch = 64;
    this.hann = new Float32Array(this.wsolaWin);
    for (let i = 0; i < this.wsolaWin; i++) {
      this.hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / this.wsolaWin));
    }
    this.tsmIn = new Float32Array(0);
    this.tsmOverlap = new Float32Array(this.wsolaHop);
    this.tsmPrimed = false;
    this.silentRun = 0;
    this.port.onmessage = (ev) => this.onMessage(ev.data);
  }

  resetTsm() {
    this.tsmIn = new Float32Array(0);
    this.tsmOverlap.fill(0);
    this.tsmPrimed = false;
    this.silentRun = 0;
  }

  onMessage(msg) {
    if (!msg || !msg.type) return;
    if (msg.type === "speed") {
      const s = Number(msg.speed);
      if (s >= 0.8 && s <= 1.6) {
        this.speed = s;
        this.resetTsm();
      }
      return;
    }
    if (msg.type === "audio_end") {
      this.streamEnded = true;
      if (this.tsmIn.length > 0) {
        this.pushRaw(this.tsmIn);
        this.resetTsm();
      }
      return;
    }
    if (msg.type === "pcm") {
      if (msg.sampleRate) this.srcRate = msg.sampleRate;
      this.streamEnded = false;
      const samples = msg.samples;
      if (samples && samples.length) {
        this.push(samples);
        this.sinceWrite = 0;
      }
      return;
    }
    if (msg.type === "flush") {
      this.dropLeft = this.available;
      this.tailLeft = 0;
      this.streamEnded = false;
      this.resetTsm();
      if (this.mode === "playing" && Math.abs(this.lastOut) > 0.00001) {
        this.mode = "flushing";
        this.flushTotal = Math.max(1, Math.round(sampleRate * this.fadeSec));
        this.flushLeft = this.flushTotal;
      } else {
        this.finishFlush();
      }
    }
  }

  finishFlush() {
    this.dropFront(this.dropLeft);
    this.dropLeft = 0;
    this.mode = "priming";
    this.gain = 0;
    this.frac = 0;
    this.lastOut = 0;
    this.flushLeft = 0;
    this.streamEnded = false;
  }

  pushRaw(samples) {
    for (let i = 0; i < samples.length; i++) {
      if (this.available >= this.capacity) {
        this.readPos = (this.readPos + 1) % this.capacity;
        this.available--;
        if (this.dropLeft > 0) this.dropLeft--;
      }
      let v = samples[i];
      if (v > 1) v = 1;
      else if (v < -1) v = -1;
      this.ring[this.writePos] = v;
      this.writePos = (this.writePos + 1) % this.capacity;
      this.available++;
    }
  }

  push(samples) {
    // 1. Compress excessive dead silence (>140ms) between clauses while keeping natural breath pauses.
    const maxSilent = Math.round(this.srcRate * 0.14);
    const trimmed = [];
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      if (Math.abs(s) < 0.003) {
        this.silentRun++;
        if (this.silentRun <= maxSilent) trimmed.push(s);
      } else {
        this.silentRun = 0;
        trimmed.push(s);
      }
    }
    if (!trimmed.length) return;
    const clean = new Float32Array(trimmed);

    if (Math.abs(this.speed - 1.0) < 0.02) {
      this.pushRaw(clean);
      return;
    }

    // 2. Pitch-preserving WSOLA time-scale modification (50% Hann overlap-add).
    const combined = new Float32Array(this.tsmIn.length + clean.length);
    combined.set(this.tsmIn, 0);
    combined.set(clean, this.tsmIn.length);

    const W = this.wsolaWin;
    const Hs = this.wsolaHop;
    const Ha = Math.max(1, Math.round(Hs * this.speed));
    const maxSearch = this.wsolaSearch;
    let pos = 0;

    while (pos + W + maxSearch <= combined.length) {
      let bestOffset = 0;
      if (this.tsmPrimed) {
        let bestCorr = -1e18;
        const limit = Math.min(maxSearch, combined.length - (pos + W));
        for (let off = 0; off <= limit; off += 2) {
          let corr = 0;
          for (let k = 0; k < Hs; k += 4) {
            corr += this.tsmOverlap[k] * combined[pos + off + k];
          }
          if (corr > bestCorr) {
            bestCorr = corr;
            bestOffset = off;
          }
        }
      }
      const start = pos + bestOffset;
      const outBlock = new Float32Array(Hs);
      if (!this.tsmPrimed) {
        for (let k = 0; k < Hs; k++) outBlock[k] = combined[start + k];
        for (let k = 0; k < Hs; k++) this.tsmOverlap[k] = combined[start + Hs + k] * this.hann[Hs + k];
        this.tsmPrimed = true;
      } else {
        for (let k = 0; k < Hs; k++) {
          outBlock[k] = this.tsmOverlap[k] + combined[start + k] * this.hann[k];
          this.tsmOverlap[k] = combined[start + Hs + k] * this.hann[Hs + k];
        }
      }
      this.pushRaw(outBlock);
      pos += Ha;
    }

    this.tsmIn = combined.slice(pos);
  }

  dropFront(count) {
    const n = Math.min(Math.max(0, count), this.available);
    this.readPos = (this.readPos + n) % this.capacity;
    this.available -= n;
    this.frac = 0;
  }

  sampleAt(offset) {
    return this.ring[(this.readPos + offset) % this.capacity];
  }

  consumeOneSourceSample() {
    if (this.available <= 0) return;
    this.readPos = (this.readPos + 1) % this.capacity;
    this.available--;
    if (this.dropLeft > 0) this.dropLeft--;
  }

  readInterpolated() {
    const s0 = this.available > 0 ? this.sampleAt(0) : 0;
    const s1 = this.available > 1 ? this.sampleAt(1) : s0;
    const y = s0 + (s1 - s0) * this.frac;
    this.frac += this.srcRate / sampleRate;
    while (this.frac >= 1 && this.available > 1) {
      this.frac -= 1;
      this.consumeOneSourceSample();
    }
    if (this.frac >= 1 && this.available === 1) {
      // Hold the last sample until the next packet or the end-of-stream drain.
      this.frac = 0.999;
    }
    return y;
  }

  startTail() {
    this.tailTotal = Math.max(1, Math.round(sampleRate * this.fadeSec));
    this.tailLeft = this.tailTotal;
    this.tailFrom = this.lastOut;
  }

  removeDc(x) {
    // 1-pole DC blocker (~38 Hz @ 48 kHz) so AGC never amplifies DC offset or rumble.
    const y = x - this.dcPrevIn + 0.995 * this.dcPrevOut;
    this.dcPrevIn = x;
    this.dcPrevOut = y;
    return y;
  }

  applyAgc(raw) {
    const abs = Math.abs(raw);
    // Update speech loudness envelope only on voiced samples (> -48 dBFS) to avoid noise pumping.
    if (abs > 0.004) {
      const alpha = abs > this.envRms ? 0.004 : 0.0005;
      this.envRms += (abs - this.envRms) * alpha;
    }
    const desired = Math.min(this.maxAgcGain, Math.max(1.0, this.targetRms / Math.max(this.envRms, 0.012)));
    const rate = desired < this.agcGain ? 0.012 : 0.0004;
    this.agcGain += (desired - this.agcGain) * rate;
    let y = raw * this.agcGain;
    // Soft knee saturation above 0.85 so peaks never hard-clip.
    if (y > 0.85) y = 0.85 + 0.14 * Math.tanh((y - 0.85) / 0.14);
    else if (y < -0.85) y = -0.85 + 0.14 * Math.tanh((y + 0.85) / 0.14);
    return y;
  }

  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!out) return true;
    this.sinceWrite += out.length / sampleRate;
    let sum = 0;
    const fadeStep = 1 / Math.max(1, Math.round(sampleRate * this.fadeSec));

    for (let i = 0; i < out.length; i++) {
      let y = 0;

      if (this.mode === "flushing") {
        const shaped =
          this.available > 0
            ? this.applyAgc(this.removeDc(this.readInterpolated())) * Math.max(this.gain, 0.01)
            : this.lastOut;
        const env = this.flushTotal > 0 ? this.flushLeft / this.flushTotal : 0;
        y = shaped * Math.max(0, env);
        this.flushLeft--;
        if (this.flushLeft <= 0) {
          this.finishFlush();
          y = 0;
        }
        this.lastOut = y;
        out[i] = y;
        sum += y * y;
        continue;
      }

      if (this.tailLeft > 0) {
        this.tailLeft--;
        y = this.tailFrom * (this.tailLeft / this.tailTotal);
        if (this.tailLeft === 0) {
          this.mode = "priming";
          this.gain = 0;
          this.lastOut = 0;
          y = 0;
        } else {
          this.lastOut = y;
        }
        out[i] = y;
        sum += y * y;
        continue;
      }

      if (this.mode === "priming") {
        const enough = this.available >= Math.max(2, Math.round(this.srcRate * this.jitterSec));
        const drained = this.available > 0 && (this.streamEnded || this.sinceWrite >= this.drainWaitSec);
        if (enough || drained) {
          this.mode = "playing";
          this.gain = 0;
        } else {
          out[i] = 0;
          continue;
        }
      }

      const endOfStream = this.streamEnded || this.sinceWrite >= this.drainWaitSec;
      const noMore = this.available <= 0 || (this.available === 1 && this.frac >= 0.999);
      if (noMore) {
        if (!endOfStream && this.available === 1 && this.frac < 0.999) {
          // still have the held sample
        } else {
          if (!endOfStream) {
            this.underruns++;
            this.jitterSec = Math.min(this.maxJitterSec, this.jitterSec + 0.015);
          }
          if (this.available > 0 && endOfStream) this.dropFront(this.available);
          if (Math.abs(this.lastOut) > 0.00001) {
            this.startTail();
            this.tailLeft--;
            y = this.tailFrom * (this.tailLeft / this.tailTotal);
            this.lastOut = y;
          } else {
            this.mode = "priming";
            this.gain = 0;
            y = 0;
            this.lastOut = 0;
          }
          out[i] = y;
          sum += y * y;
          continue;
        }
      }

      if (this.gain < 1) this.gain = Math.min(1, this.gain + fadeStep);
      y = this.applyAgc(this.removeDc(this.readInterpolated())) * this.gain;
      this.lastOut = y;
      out[i] = y;
      sum += y * y;
    }

    this.meterCounter++;
    if (this.meterCounter >= 16) {
      this.meterCounter = 0;
      const rms = Math.sqrt(sum / out.length);
      this.port.postMessage({
        level: Math.min(1, rms * 3.2),
        underruns: this.underruns,
        mode: this.mode,
        buffered: this.available,
      });
    }
    return true;
  }
}
registerProcessor("pcm-stream-player", PcmStreamPlayer);
`;

function hideEmptyHint() {
  if (emptyHint) emptyHint.classList.add("hidden");
}

function scrollToBottom() {
  chatFeed.scrollTop = chatFeed.scrollHeight;
}

function appendBubble(role, text, extraClass = "") {
  hideEmptyHint();
  const el = document.createElement("div");
  el.className = "bubble " + role + (extraClass ? " " + extraClass : "");
  el.textContent = text;
  chatFeed.appendChild(el);
  scrollToBottom();
  return el;
}

function renderUiState() {
  const effective =
    serverState === "idle" && playerPlaying ? "speaking" : serverState;
  orbWrap.dataset.state = effective;
  statusText.textContent =
    effective === "idle" && !micActive ? "点击下方麦克风，直接开口说话" : STATE_LABELS[effective] || "";
  interruptBtn.classList.toggle(
    "hidden",
    effective !== "speaking" && effective !== "thinking" && !playerPlaying
  );
}

function setState(state) {
  serverState = state;
  renderUiState();
}

function ensureAudioContext() {
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume();
  }
  return audioCtx;
}

function ensureWorkletModule(ctx) {
  if (!workletModulePromise) {
    const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
    const modUrl = URL.createObjectURL(blob);
    workletModulePromise = ctx.audioWorklet.addModule(modUrl).finally(() => URL.revokeObjectURL(modUrl));
  }
  return workletModulePromise;
}

function connectLimiter(ctx, node) {
  const limiter = ctx.createDynamicsCompressor();
  limiter.threshold.value = -2;
  limiter.knee.value = 4;
  limiter.ratio.value = 16;
  limiter.attack.value = 0.002;
  limiter.release.value = 0.08;
  node.connect(limiter);
  limiter.connect(ctx.destination);
  return limiter;
}

async function ensurePlayer() {
  const ctx = ensureAudioContext();
  if (playerNode || playerFailed) return;
  if (!ctx.audioWorklet) {
    playerFailed = true;
    return;
  }
  if (!playerReady) {
    playerReady = (async () => {
      try {
        await ensureWorkletModule(ctx);
        playerNode = new AudioWorkletNode(ctx, "pcm-stream-player", {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
        });
        connectLimiter(ctx, playerNode);
        playerNode.port.postMessage({ type: "speed", speed: playbackSpeed });
        playerNode.port.onmessage = (ev) => {
          if (!ev.data) return;
          if (typeof ev.data.level === "number") {
            visualLevel = Math.max(visualLevel, ev.data.level);
          }
          const nowPlaying = ev.data.mode === "playing" || (ev.data.buffered || 0) > 0;
          if (nowPlaying !== playerPlaying) {
            playerPlaying = nowPlaying;
            renderUiState();
          }
        };
        const queued = pendingPcm;
        pendingPcm = [];
        for (const samples of queued) {
          playerNode.port.postMessage({ type: "pcm", samples: samples, sampleRate: ttsSampleRate }, [samples.buffer]);
        }
      } catch (err) {
        playerFailed = true;
        playerNode = null;
        const queued = pendingPcm;
        pendingPcm = [];
        for (const samples of queued) playFallback(samples);
      }
    })();
  }
  await playerReady;
}

function flushPlayback() {
  pendingPcm = [];
  playerPlaying = false;
  if (playerNode) playerNode.port.postMessage({ type: "flush" });
  renderUiState();
  for (const src of fallbackSources) {
    try {
      const gain = src._gain;
      if (gain && audioCtx) {
        const now = audioCtx.currentTime;
        gain.gain.cancelScheduledValues(now);
        gain.gain.setValueAtTime(gain.gain.value, now);
        gain.gain.linearRampToValueAtTime(0, now + 0.006);
        src.stop(now + 0.008);
      } else {
        src.stop();
      }
    } catch (err) {
      // already stopped
    }
  }
  fallbackSources = [];
  fallbackNextTime = 0;
}

function enqueuePcm(samples) {
  if (playerNode) {
    playerNode.port.postMessage({ type: "pcm", samples: samples, sampleRate: ttsSampleRate }, [samples.buffer]);
    return;
  }
  if (playerFailed) {
    playFallback(samples);
    return;
  }
  pendingPcm.push(samples);
  ensurePlayer();
}

function playFallback(samples) {
  const ctx = ensureAudioContext();
  if (!fallbackGain) {
    fallbackGain = ctx.createGain();
    fallbackGain.gain.value = 5.0;
    connectLimiter(ctx, fallbackGain);
  }
  const audioBuf = ctx.createBuffer(1, samples.length, ttsSampleRate);
  audioBuf.getChannelData(0).set(samples);
  const src = ctx.createBufferSource();
  const gain = ctx.createGain();
  src.buffer = audioBuf;
  src.connect(gain);
  gain.connect(fallbackGain);
  const now = ctx.currentTime;
  const startAt = Math.max(now + 0.07, fallbackNextTime);
  const fade = Math.min(0.006, audioBuf.duration / 3);
  gain.gain.setValueAtTime(0, startAt);
  gain.gain.linearRampToValueAtTime(1, startAt + fade);
  gain.gain.setValueAtTime(1, Math.max(startAt + fade, startAt + audioBuf.duration - fade));
  gain.gain.linearRampToValueAtTime(0, startAt + audioBuf.duration);
  src.start(startAt);
  fallbackNextTime = startAt + audioBuf.duration;
  src._gain = gain;
  fallbackSources.push(src);
  src.onended = () => {
    fallbackSources = fallbackSources.filter((s) => s !== src);
  };
}

function playPcmFrame(arrayBuffer) {
  if (arrayBuffer.byteLength <= 4) return;
  const view = new DataView(arrayBuffer);
  const turnId = view.getUint32(0, true);
  if (turnId <= cancelledTurnId) return;
  activeTurnId = Math.max(activeTurnId, turnId);

  const byteLen = arrayBuffer.byteLength - 4;
  const evenBytes = byteLen - (byteLen % 2);
  if (evenBytes < 2) return;
  const pcm16 = new Int16Array(arrayBuffer.slice(4, 4 + evenBytes));
  const samples = new Float32Array(pcm16.length);
  let sum = 0;
  for (let i = 0; i < pcm16.length; i++) {
    const f = pcm16[i] / 32768;
    samples[i] = f;
    sum += f * f;
  }
  visualLevel = Math.max(visualLevel, Math.min(1, Math.sqrt(sum / pcm16.length) * 3.2));
  enqueuePcm(samples);
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(proto + "//" + location.host + "/ws");
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    connDot.classList.add("online");
  };

  ws.onclose = () => {
    connDot.classList.remove("online");
    flushPlayback();
    setState("idle");
    statusText.textContent = "连接已断开，正在重连...";
    setTimeout(connectWs, 1500);
  };

  ws.onmessage = (ev) => {
    if (ev.data instanceof ArrayBuffer) {
      playPcmFrame(ev.data);
      return;
    }
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (err) {
      return;
    }

    switch (msg.type) {
      case "ready":
        ttsSampleRate = msg.sample_rate || 24000;
        activeTurnId = 0;
        cancelledTurnId = 0;
        assistantEls.clear();
        liveUserEl = null;
        flushPlayback();
        if (personaSelect && Array.isArray(msg.personas)) {
          personaSelect.replaceChildren();
          for (const p of msg.personas) {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.textContent = p.label;
            personaSelect.appendChild(opt);
          }
          if (msg.persona) personaSelect.value = msg.persona;
        }
        if (voiceSelect && Array.isArray(msg.voices)) {
          voiceSelect.replaceChildren();
          for (const v of msg.voices) {
            const opt = document.createElement("option");
            opt.value = v.id;
            opt.textContent = v.label;
            voiceSelect.appendChild(opt);
          }
          voiceSelect.value = msg.voice || "";
        }
        break;
      case "config_updated":
        if (personaSelect && msg.persona) personaSelect.value = msg.persona;
        if (voiceSelect && typeof msg.voice === "string") voiceSelect.value = msg.voice;
        break;
      case "state":
        setState(msg.state);
        break;
      case "audio_end":
        if (msg.turn_id > cancelledTurnId && playerNode) {
          playerNode.port.postMessage({ type: "audio_end" });
        }
        break;
      case "interrupt":
        cancelledTurnId = Math.max(cancelledTurnId, (msg.turn_id || 0) - 1);
        flushPlayback();
        break;
      case "transcript":
        if (msg.role === "user") {
          if (!liveUserEl) {
            liveUserEl = appendBubble("user", msg.text, msg.final ? "" : "partial");
          } else {
            liveUserEl.textContent = msg.text;
            liveUserEl.classList.toggle("partial", !msg.final);
          }
          if (msg.final) liveUserEl = null;
          scrollToBottom();
        }
        break;
      case "assistant_delta": {
        const tid = msg.turn_id;
        if (tid <= cancelledTurnId) break;
        let el = assistantEls.get(tid);
        if (!el) {
          el = appendBubble("assistant", "");
          assistantEls.set(tid, el);
        }
        el.textContent += msg.delta || "";
        scrollToBottom();
        break;
      }
      case "assistant_done": {
        if (msg.turn_id <= cancelledTurnId) break;
        const el = assistantEls.get(msg.turn_id);
        if (el && msg.text) el.textContent = msg.text;
        assistantEls.delete(msg.turn_id);
        scrollToBottom();
        break;
      }
      case "latency":
        latencyPill.textContent = Math.round(msg.total_ms) + " ms";
        latencyPill.title = "ASR " + msg.asr_ms + "ms · LLM " + msg.llm_ms + "ms · TTS " + msg.tts_ms + "ms";
        break;
      case "cleared":
        chatFeed.replaceChildren();
        assistantEls.clear();
        liveUserEl = null;
        if (emptyHint) {
          emptyHint.classList.remove("hidden");
          chatFeed.appendChild(emptyHint);
        }
        latencyPill.textContent = "-- ms";
        break;
      case "error":
        appendBubble("error", "服务错误：" + (msg.message || "未知异常"));
        break;
    }
  };
}

async function startMic() {
  if (micStarting || micActive) return;
  micStarting = true;
  try {
    const ctx = ensureAudioContext();
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });

    await ensureWorkletModule(ctx);
    await ensurePlayer();

    micSource = ctx.createMediaStreamSource(micStream);
    micWorklet = new AudioWorkletNode(ctx, "pcm16-downsampler");
    micWorklet.port.onmessage = (ev) => {
      const pcm = ev.data.pcm;
      const rms = ev.data.rms;
      visualLevel = Math.max(visualLevel, Math.min(1, rms * 5.0));
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(pcm);
    };
    micSource.connect(micWorklet);

    micActive = true;
    micBtn.classList.add("active");
    micBtn.setAttribute("aria-pressed", "true");
    micLabel.textContent = "停止麦克风";
    setState("idle");
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "welcome" }));
    }
  } finally {
    micStarting = false;
  }
}

function stopMic() {
  if (micSource) {
    micSource.disconnect();
    micSource = null;
  }
  if (micWorklet) {
    micWorklet.disconnect();
    micWorklet = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  micActive = false;
  micBtn.classList.remove("active");
  micBtn.setAttribute("aria-pressed", "false");
  micLabel.textContent = "开始对话";
  setState("idle");
}

micBtn.addEventListener("click", async () => {
  if (micActive) {
    stopMic();
  } else {
    try {
      await startMic();
    } catch (err) {
      appendBubble("error", "无法开启麦克风：" + (err.message || err));
    }
  }
});

textForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  const text = textInput.value.trim();
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
  ensureAudioContext();
  ensurePlayer();
  ws.send(JSON.stringify({ type: "text", text: text }));
  textInput.value = "";
});

interruptBtn.addEventListener("click", () => {
  flushPlayback();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "interrupt" }));
  }
});

clearBtn.addEventListener("click", () => {
  flushPlayback();
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "clear" }));
  }
});

function animateOrb() {
  visualLevel *= 0.86;
  const scale = 1 + visualLevel * 0.24;
  orbWrap.style.setProperty("--orb-scale", scale.toFixed(3));
  requestAnimationFrame(animateOrb);
}

connectWs();
requestAnimationFrame(animateOrb);

if (personaSelect) {
  personaSelect.addEventListener("change", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      flushPlayback();
      ws.send(JSON.stringify({ type: "config", persona: personaSelect.value }));
    }
  });
}

if (voiceSelect) {
  voiceSelect.addEventListener("change", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "config", voice: voiceSelect.value }));
    }
  });
}

if (speedSelect) {
  speedSelect.addEventListener("change", () => {
    playbackSpeed = Number(speedSelect.value) || 1.15;
    if (playerNode) {
      playerNode.port.postMessage({ type: "speed", speed: playbackSpeed });
    }
  });
}
