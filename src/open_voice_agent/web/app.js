const connDot = document.getElementById("connDot");
const latencyPill = document.getElementById("latencyPill");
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

// Audio capture & playback state
let audioCtx = null;
let micStream = null;
let micWorklet = null;
let micActive = false;
let nextPlayTime = 0;
let playingSources = [];
let visualLevel = 0;

// Active message DOM nodes
let liveUserEl = null;
const assistantEls = new Map();

const WORKLET_CODE = `
class Pcm16Downsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.buf = [];
    this.frameSize = 512;
  }
  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i += this.ratio) {
      const idx = Math.floor(i);
      const s = Math.max(-1, Math.min(1, ch[idx] || 0));
      this.buf.push(s < 0 ? s * 32768 : s * 32767);
    }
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
  el.className = `bubble ${role}${extraClass ? " " + extraClass : ""}`;
  el.textContent = text;
  chatFeed.appendChild(el);
  scrollToBottom();
  return el;
}

function setState(state) {
  orbWrap.dataset.state = state;
  statusText.textContent =
    state === "idle" && !micActive ? "点击下方麦克风，直接开口说话" : STATE_LABELS[state] || "";
  interruptBtn.classList.toggle("hidden", state !== "speaking" && state !== "thinking");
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

function flushPlayback() {
  for (const src of playingSources) {
    try {
      src.stop();
    } catch {
      // already stopped
    }
  }
  playingSources = [];
  nextPlayTime = 0;
}

function playPcmFrame(arrayBuffer) {
  if (arrayBuffer.byteLength <= 4) return;
  const view = new DataView(arrayBuffer);
  const turnId = view.getUint32(0, true);
  if (turnId <= cancelledTurnId) return;
  activeTurnId = Math.max(activeTurnId, turnId);

  const pcm16 = new Int16Array(arrayBuffer, 4);
  if (pcm16.length === 0) return;

  const ctx = ensureAudioContext();
  const audioBuf = ctx.createBuffer(1, pcm16.length, ttsSampleRate);
  const ch = audioBuf.getChannelData(0);
  let sum = 0;
  for (let i = 0; i < pcm16.length; i++) {
    const f = pcm16[i] / 32768;
    ch[i] = f;
    sum += f * f;
  }
  visualLevel = Math.max(visualLevel, Math.min(1, Math.sqrt(sum / pcm16.length) * 3.2));

  const src = ctx.createBufferSource();
  src.buffer = audioBuf;
  src.connect(ctx.destination);

  const now = ctx.currentTime;
  const startAt = Math.max(now + 0.015, nextPlayTime);
  src.start(startAt);
  nextPlayTime = startAt + audioBuf.duration;

  playingSources.push(src);
  src.onended = () => {
    playingSources = playingSources.filter((s) => s !== src);
  };
}

function connectWs() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = "arraybuffer";

  ws.onopen = () => {
    connDot.classList.add("online");
  };

  ws.onclose = () => {
    connDot.classList.remove("online");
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
    } catch {
      return;
    }

    switch (msg.type) {
      case "ready":
        ttsSampleRate = msg.sample_rate || 24000;
        break;
      case "state":
        setState(msg.state);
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
          if (msg.final) {
            liveUserEl = null;
          }
          scrollToBottom();
        }
        break;
      case "assistant_delta": {
        const tid = msg.turn_id;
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
        const el = assistantEls.get(msg.turn_id);
        if (el && msg.text) el.textContent = msg.text;
        scrollToBottom();
        break;
      }
      case "latency":
        latencyPill.textContent = `${Math.round(msg.total_ms)} ms`;
        latencyPill.title = `ASR ${msg.asr_ms}ms · LLM ${msg.llm_ms}ms · TTS ${msg.tts_ms}ms`;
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
        appendBubble("error", `服务错误：${msg.message || "未知异常"}`);
        break;
    }
  };
}

async function startMic() {
  const ctx = ensureAudioContext();
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    },
  });

  const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
  const modUrl = URL.createObjectURL(blob);
  await ctx.audioWorklet.addModule(modUrl);
  URL.revokeObjectURL(modUrl);

  const source = ctx.createMediaStreamSource(micStream);
  micWorklet = new AudioWorkletNode(ctx, "pcm16-downsampler");
  micWorklet.port.onmessage = (ev) => {
    const { pcm, rms } = ev.data;
    visualLevel = Math.max(visualLevel, Math.min(1, rms * 5.0));
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(pcm);
    }
  };
  source.connect(micWorklet);

  micActive = true;
  micBtn.classList.add("active");
  micBtn.setAttribute("aria-pressed", "true");
  micLabel.textContent = "停止麦克风";
  setState("idle");
}

function stopMic() {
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
      appendBubble("error", `无法开启麦克风：${err.message || err}`);
    }
  }
});

textForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  const text = textInput.value.trim();
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
  ensureAudioContext();
  ws.send(JSON.stringify({ type: "text", text }));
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
