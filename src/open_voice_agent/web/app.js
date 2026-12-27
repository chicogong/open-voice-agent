const ambientBg = document.getElementById("ambientBg");
const connDot = document.getElementById("connDot");
const modeBadge = document.getElementById("modeBadge");
const roundBadge = document.getElementById("roundBadge");
const latencyPill = document.getElementById("latencyPill");
const personaSelect = document.getElementById("personaSelect");
const voiceSelect = document.getElementById("voiceSelect");
const speedSelect = document.getElementById("speedSelect");
const clearBtn = document.getElementById("clearBtn");
const consoleBtn = document.getElementById("consoleBtn");
const orbWrap = document.getElementById("orbWrap");
const statusText = document.getElementById("statusText");
const chatFeed = document.getElementById("chatFeed");
const emptyHint = document.getElementById("emptyHint");
const micBtn = document.getElementById("micBtn");
const micLabel = document.getElementById("micLabel");
const textForm = document.getElementById("textForm");
const textInput = document.getElementById("textInput");
const interruptBtn = document.getElementById("interruptBtn");

// Admin drawer elements
const drawerBackdrop = document.getElementById("drawerBackdrop");
const adminDrawer = document.getElementById("adminDrawer");
const closeDrawerBtn = document.getElementById("closeDrawerBtn");
const drawerTaskId = document.getElementById("drawerTaskId");
const aiOptimizeForm = document.getElementById("aiOptimizeForm");
const aiGoalInput = document.getElementById("aiGoalInput");
const aiResultBox = document.getElementById("aiResultBox");
const hwChip = document.getElementById("hwChip");
const hwTier = document.getElementById("hwTier");
const hwRss = document.getElementById("hwRss");
const cfgMode = document.getElementById("cfgMode");
const servicePills = document.getElementById("servicePills");
const cfgSilence = document.getElementById("cfgSilence");
const cfgSilenceVal = document.getElementById("cfgSilenceVal");
const cfgVad = document.getElementById("cfgVad");
const cfgVadVal = document.getElementById("cfgVadVal");
const cfgBarge = document.getElementById("cfgBarge");
const cfgBargeVal = document.getElementById("cfgBargeVal");
const cfgTools = document.getElementById("cfgTools");
const cfgPrompt = document.getElementById("cfgPrompt");
const applyCfgBtn = document.getElementById("applyCfgBtn");
const saveCfgBtn = document.getElementById("saveCfgBtn");
const saveToast = document.getElementById("saveToast");
const refreshLogsBtn = document.getElementById("refreshLogsBtn");
const logPathText = document.getElementById("logPathText");
const copyLogPathBtn = document.getElementById("copyLogPathBtn");
const logStatsStrip = document.getElementById("logStatsStrip");
const roundsTableBody = document.getElementById("roundsTableBody");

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
let currentTaskId = "";
let currentLogPath = "";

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
    this.capacity = 24000 * 120;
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
    this.drainWaitSec = 0.9;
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
    this.speed = 1.15;
    this.wsolaWin = 768;
    this.wsolaHop = 384;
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
    const y = x - this.dcPrevIn + 0.995 * this.dcPrevOut;
    this.dcPrevIn = x;
    this.dcPrevOut = y;
    return y;
  }

  applyAgc(raw) {
    const abs = Math.abs(raw);
    if (abs > 0.004) {
      const alpha = abs > this.envRms ? 0.004 : 0.0005;
      this.envRms += (abs - this.envRms) * alpha;
    }
    const desired = Math.min(this.maxAgcGain, Math.max(1.0, this.targetRms / Math.max(this.envRms, 0.012)));
    const rate = desired < this.agcGain ? 0.012 : 0.0004;
    this.agcGain += (desired - this.agcGain) * rate;
    let y = raw * this.agcGain;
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
          // hold last sample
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

function updateRoundBadge(roundId) {
  if (!roundBadge) return;
  const tag = "R" + String(roundId || 0).padStart(3, "0");
  roundBadge.textContent = tag;
  if (currentTaskId) {
    roundBadge.title = "TaskId: " + currentTaskId + " · 点击查看轮次日志";
  }
}

function renderUiState() {
  const effective = serverState === "idle" && playerPlaying ? "speaking" : serverState;
  orbWrap.dataset.state = effective;
  if (ambientBg) ambientBg.dataset.state = effective;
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

function setPlaybackSpeed(spd) {
  const val = Number(spd) || 1.15;
  playbackSpeed = val;
  if (speedSelect) {
    const str = String(val);
    if (![...speedSelect.options].some((o) => o.value === str)) {
      const opt = document.createElement("option");
      opt.value = str;
      opt.textContent = str + "x";
      speedSelect.appendChild(opt);
    }
    speedSelect.value = str;
  }
  if (playerNode) {
    playerNode.port.postMessage({ type: "speed", speed: playbackSpeed });
  }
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

// --- Admin Console & Telemetry Logic ---
function openDrawer() {
  if (!adminDrawer || !drawerBackdrop) return;
  adminDrawer.classList.add("open");
  adminDrawer.setAttribute("aria-hidden", "false");
  drawerBackdrop.classList.remove("hidden");
  refreshAdminConsole();
}

function closeDrawer() {
  if (!adminDrawer || !drawerBackdrop) return;
  adminDrawer.classList.remove("open");
  adminDrawer.setAttribute("aria-hidden", "true");
  drawerBackdrop.classList.add("hidden");
}

function renderServicePills(ports, models) {
  if (!servicePills) return;
  servicePills.replaceChildren();
  const entries = [
    ["Remote ASR", Boolean(ports && ports.remote_asr)],
    ["Remote LLM", Boolean(ports && ports.remote_llm)],
    ["Remote TTS", Boolean(ports && ports.remote_tts)],
    ["Ollama", Boolean(ports && ports.ollama)],
    ["x-asr ONNX", Boolean(models && models.x_asr)],
    ["Kokoro ONNX", Boolean(models && models.kokoro)],
    ["Silero VAD", Boolean(models && models.silero_vad)],
  ];
  for (const [label, up] of entries) {
    const span = document.createElement("span");
    span.className = "svc-pill" + (up ? " up" : "");
    span.textContent = (up ? "● " : "○ ") + label;
    servicePills.appendChild(span);
  }
}

function renderLogsTable(data) {
  if (!data) return;
  if (data.task_id) {
    currentTaskId = data.task_id;
    if (drawerTaskId) drawerTaskId.textContent = "TaskId: " + data.task_id;
  }
  if (data.latest_path || data.log_path) {
    currentLogPath = data.latest_path || data.log_path;
    if (logPathText) logPathText.textContent = currentLogPath;
  }
  const stats = data.stats || {};
  if (logStatsStrip) {
    logStatsStrip.innerHTML =
      "<span>轮次 <strong>" + (stats.round_count || (data.rounds ? data.rounds.length : 0)) + "</strong></span>" +
      "<span>中位首音 <strong>" + (stats.p50_e2e_ms ? Math.round(stats.p50_e2e_ms) + " ms" : "-- ms") + "</strong></span>" +
      "<span>打断 <strong>" + (stats.barge_in_count || 0) + "</strong></span>" +
      "<span>工具 <strong>" + (stats.tool_call_count || 0) + "</strong></span>";
  }
  if (!roundsTableBody) return;
  const rounds = Array.isArray(data.rounds) ? data.rounds : [];
  roundsTableBody.replaceChildren();
  if (!rounds.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.className = "empty-cell";
    td.textContent = "暂无轮次记录，发一句语音或文字即可自动记录";
    tr.appendChild(td);
    roundsTableBody.appendChild(tr);
    return;
  }
  for (const r of [...rounds].reverse()) {
    const tr = document.createElement("tr");
    const st = r.status || "ok";
    const statusLabel = st === "ok" ? "正常" : st === "interrupted" ? "打断" : "异常";
    const cells = [
      r.round_tag || ("R" + String(r.round_id || 0).padStart(3, "0")),
      Math.round(r.asr_ms || 0) + "ms",
      Math.round(r.llm_ttft_ms || 0) + "ms",
      Math.round(r.tts_ttfa_ms || 0) + "ms",
      Math.round(r.e2e_ttfa_ms || 0) + "ms",
      statusLabel,
    ];
    cells.forEach((val, idx) => {
      const td = document.createElement("td");
      td.textContent = val;
      if (idx === 5) td.className = "status-" + st;
      tr.appendChild(td);
    });
    tr.title = (r.user_text || "") + " -> " + (r.assistant_text || "");
    roundsTableBody.appendChild(tr);
  }
}

async function refreshAdminConsole() {
  try {
    const [hwRes, cfgRes, logRes] = await Promise.all([
      fetch("/api/hardware").then((r) => r.json()),
      fetch("/api/config").then((r) => r.json()),
      fetch("/api/logs/latest").then((r) => r.json()),
    ]);
    if (hwRes && hwRes.hardware) {
      const h = hwRes.hardware;
      if (hwChip) hwChip.textContent = h.chip || (h.os_name + "/" + h.arch);
      if (hwTier) hwTier.textContent = h.ram_gb + " GB · " + String(h.tier || "").toUpperCase();
      if (hwRss) hwRss.textContent = hwRes.rss_mb + " MB";
      if (modeBadge) modeBadge.textContent = hwRes.active_mode + " · " + String(h.tier || "").toUpperCase() + " · " + hwRes.rss_mb + "MB";
      if (cfgMode && Array.isArray(hwRes.supported_modes)) {
        cfgMode.replaceChildren();
        for (const m of hwRes.supported_modes) {
          const opt = document.createElement("option");
          opt.value = m;
          opt.textContent = m;
          cfgMode.appendChild(opt);
        }
        cfgMode.value = hwRes.requested_mode || "auto";
      }
      renderServicePills(hwRes.ports, hwRes.local_models);
    }
    if (cfgRes && cfgRes.config) {
      const c = cfgRes.config;
      if (cfgSilence) {
        cfgSilence.value = String(c.silence_ms || 320);
        cfgSilenceVal.textContent = (c.silence_ms || 320) + " ms";
      }
      if (cfgVad) {
        cfgVad.value = String(c.vad_threshold || 0.5);
        cfgVadVal.textContent = Number(c.vad_threshold || 0.5).toFixed(2);
      }
      if (cfgBarge) {
        const bf = c.barge_in_frames || 2;
        cfgBarge.value = String(bf);
        cfgBargeVal.textContent = bf + " 帧 (" + bf * 32 + "ms)";
      }
      if (cfgTools) cfgTools.checked = Boolean(c.enable_tools);
      if (cfgPrompt) cfgPrompt.value = c.system_prompt || "";
    }
    renderLogsTable(logRes);
  } catch (err) {
    // ignore transient refresh failure
  }
}

async function submitConfig(persist) {
  const payload = {
    mode: cfgMode ? cfgMode.value : "auto",
    silence_ms: cfgSilence ? Number(cfgSilence.value) : 320,
    vad_threshold: cfgVad ? Number(cfgVad.value) : 0.5,
    barge_in_frames: cfgBarge ? Number(cfgBarge.value) : 2,
    enable_tools: cfgTools ? cfgTools.checked : true,
    system_prompt: cfgPrompt ? cfgPrompt.value : "",
    persist: Boolean(persist),
  };
  const res = await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((r) => r.json());
  if (saveToast) {
    saveToast.textContent = persist ? "已保存到本地配置" : "已实时生效";
    setTimeout(() => { saveToast.textContent = ""; }, 2200);
  }
  if (res && res.config && res.config.playback_speed) {
    setPlaybackSpeed(res.config.playback_speed);
  }
  refreshAdminConsole();
}

async function runAiOptimize(goal) {
  if (!aiResultBox) return;
  aiResultBox.classList.remove("hidden");
  aiResultBox.textContent = "AI 正在分析设备与轮次数据...";
  try {
    const res = await fetch("/api/ai-optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ goal: goal || "", apply: true }),
    }).then((r) => r.json());
    const reasons = Array.isArray(res.reasons) ? res.reasons.join("\n") : "已完成配置优化。";
    aiResultBox.textContent = "【" + (res.preset || "AI 优化") + "】\n" + reasons;
    if (res.patch && res.patch.playback_speed) {
      setPlaybackSpeed(res.patch.playback_speed);
    }
    refreshAdminConsole();
  } catch (err) {
    aiResultBox.textContent = "优化请求失败，请检查服务连接。";
  }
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
        currentTaskId = msg.task_id || "";
        currentLogPath = msg.log_path || "";
        updateRoundBadge(0);
        if (modeBadge && msg.mode) {
          modeBadge.textContent = msg.mode + " · " + String(msg.tier || "").toUpperCase() + " · " + (msg.rss_mb || "--") + "MB";
        }
        if (msg.playback_speed) setPlaybackSpeed(msg.playback_speed);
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
        if (msg.playback_speed) setPlaybackSpeed(msg.playback_speed);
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
          if (msg.round_id) updateRoundBadge(msg.round_id);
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
      case "tool_event":
        appendBubble(
          "tool",
          "⚙ 工具 " + (msg.name || "tool") + " (" + Math.round(msg.elapsed_ms || 0) + "ms)：" + (msg.result || "")
        );
        break;
      case "assistant_delta": {
        const tid = msg.turn_id;
        if (tid <= cancelledTurnId) break;
        if (msg.round_id) updateRoundBadge(msg.round_id);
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
        if (adminDrawer && adminDrawer.classList.contains("open")) {
          fetch("/api/logs/latest").then((r) => r.json()).then(renderLogsTable).catch(() => {});
        }
        break;
      }
      case "latency":
        latencyPill.textContent = Math.round(msg.total_ms) + " ms";
        latencyPill.title = "ASR " + msg.asr_ms + "ms · LLM " + msg.llm_ms + "ms · TTS " + msg.tts_ms + "ms";
        if (msg.round_id) updateRoundBadge(msg.round_id);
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
  if (micSource) { micSource.disconnect(); micSource = null; }
  if (micWorklet) { micWorklet.disconnect(); micWorklet = null; }
  if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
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

if (consoleBtn) consoleBtn.addEventListener("click", openDrawer);
if (roundBadge) roundBadge.addEventListener("click", openDrawer);
if (closeDrawerBtn) closeDrawerBtn.addEventListener("click", closeDrawer);
if (drawerBackdrop) drawerBackdrop.addEventListener("click", closeDrawer);
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && adminDrawer && adminDrawer.classList.contains("open")) {
    closeDrawer();
  }
});

if (cfgSilence) {
  cfgSilence.addEventListener("input", () => {
    cfgSilenceVal.textContent = cfgSilence.value + " ms";
  });
}
if (cfgVad) {
  cfgVad.addEventListener("input", () => {
    cfgVadVal.textContent = Number(cfgVad.value).toFixed(2);
  });
}
if (cfgBarge) {
  cfgBarge.addEventListener("input", () => {
    const bf = Number(cfgBarge.value);
    cfgBargeVal.textContent = bf + " 帧 (" + bf * 32 + "ms)";
  });
}
if (applyCfgBtn) applyCfgBtn.addEventListener("click", () => submitConfig(false));
if (saveCfgBtn) saveCfgBtn.addEventListener("click", () => submitConfig(true));
if (refreshLogsBtn) {
  refreshLogsBtn.addEventListener("click", () => {
    fetch("/api/logs/latest").then((r) => r.json()).then(renderLogsTable).catch(() => {});
  });
}
if (copyLogPathBtn) {
  copyLogPathBtn.addEventListener("click", () => {
    if (currentLogPath && navigator.clipboard) {
      navigator.clipboard.writeText(currentLogPath);
      copyLogPathBtn.textContent = "已复制";
      setTimeout(() => { copyLogPathBtn.textContent = "复制"; }, 1400);
    }
  });
}
if (aiOptimizeForm) {
  aiOptimizeForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    runAiOptimize(aiGoalInput ? aiGoalInput.value : "");
  });
}
document.querySelectorAll("[data-ai-goal]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const goal = btn.getAttribute("data-ai-goal") || "";
    if (aiGoalInput) aiGoalInput.value = goal;
    runAiOptimize(goal);
  });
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
    setPlaybackSpeed(speedSelect.value);
  });
}
