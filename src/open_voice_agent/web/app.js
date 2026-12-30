(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const el = {
    connDot: $("connDot"), modeBadge: $("modeBadge"), hwBadge: $("hwBadge"),
    orbBtn: $("orbBtn"), waveCanvas: $("waveCanvas"), stateLabel: $("stateLabel"), stateSub: $("stateSub"),
    mTtfa: $("mTtfa"), mTotal: $("mTotal"), mRss: $("mRss"), mTask: $("mTask"),
    chat: $("chat"), emptyState: $("emptyState"), starterChips: $("starterChips"),
    micBtn: $("micBtn"), micLabel: $("micLabel"), textForm: $("textForm"), textInput: $("textInput"),
    interruptBtn: $("interruptBtn"), welcomeBtn: $("welcomeBtn"), clearBtn: $("clearBtn"),
    consoleBtn: $("consoleBtn"), backdrop: $("backdrop"), drawer: $("drawer"), closeDrawerBtn: $("closeDrawerBtn"),
    tabConfig: $("tabConfig"), tabLogs: $("tabLogs"),
    optPresets: $("optPresets"), optGoalInput: $("optGoalInput"), optRunBtn: $("optRunBtn"), optResult: $("optResult"),
    cfgMode: $("cfgMode"), cfgPersona: $("cfgPersona"), cfgVoice: $("cfgVoice"), speedSeg: $("speedSeg"),
    cfgSilence: $("cfgSilence"), cfgVad: $("cfgVad"), cfgBarge: $("cfgBarge"), cfgTools: $("cfgTools"),
    vSilence: $("vSilence"), vVad: $("vVad"), vBarge: $("vBarge"),
    applyCfgBtn: $("applyCfgBtn"), saveCfgBtn: $("saveCfgBtn"),
    hwGrid: $("hwGrid"), servicePills: $("servicePills"), refreshHwBtn: $("refreshHwBtn"),
    logPath: $("logPath"), copyLogPathBtn: $("copyLogPathBtn"), refreshLogsBtn: $("refreshLogsBtn"),
    roundList: $("roundList"), toast: $("toast"),
  };

  const STATE_META = {
    idle:      { label: "点击开始语音对话", sub: "按 Space 通话 · Esc 打断 · ⌘K 配置", colors: ["#38bdf8", "#818cf8", "#34d399"] },
    listening: { label: "正在聆听…",       sub: "随时自然说话，说完自动回复",          colors: ["#34d399", "#2dd4bf", "#38bdf8"] },
    thinking:  { label: "思考中…",         sub: "正在推理并流式合成语音",              colors: ["#fbbf24", "#c084fc", "#818cf8"] },
    speaking:  { label: "播报中…",         sub: "直接开口或按 Esc 即可打断",           colors: ["#38bdf8", "#60a5fa", "#a78bfa"] },
  };

  let ws = null;
  let reconnectTimer = null;
  let reconnectDelay = 1500;
  let audioCtx = null;
  let audioInitPromise = null;
  let micStream = null;
  let micNode = null;
  let playNode = null;
  let callActive = false;
  let micStarting = false;
  let serverState = "idle";
  let playbackSpeed = 1.15;
  let ttsSampleRate = 24000;
  let activeTurnId = 0;
  let micRms = 0;
  let playRms = 0;
  let smoothAmp = 0.08;
  let draftUserEl = null;
  let activeAiEl = null;
  let pendingAiText = "";
  let rafTextId = 0;
  let toastTimer = null;

  // --- Zero-GC AudioWorklet DSP (3-tap anti-alias 48k->16k + DC blocker + AGC + WSOLA) ---
  const WORKLET_CODE = `
class Pcm16Downsampler extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.phase = 0;
    this.prev2 = 0;
    this.prev1 = 0;
    this.out = new Int16Array(512);
    this.outIdx = 0;
    this.rmsAcc = 0;
    this.rmsN = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch || !ch.length) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = ch[i];
      this.rmsAcc += s * s;
      this.rmsN++;
      const filt = 0.25 * this.prev2 + 0.5 * this.prev1 + 0.25 * s;
      this.prev2 = this.prev1;
      this.prev1 = s;
      this.phase += 1;
      while (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        const v = Math.max(-1, Math.min(1, filt));
        this.out[this.outIdx++] = v < 0 ? (v * 32768) | 0 : (v * 32767) | 0;
        if (this.outIdx === 512) {
          const copy = this.out.slice(0);
          const rms = Math.sqrt(this.rmsAcc / Math.max(1, this.rmsN));
          this.rmsAcc = 0; this.rmsN = 0; this.outIdx = 0;
          this.port.postMessage({ pcm: copy.buffer, rms }, [copy.buffer]);
        }
      }
    }
    return true;
  }
}

class PcmStreamPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.srcRate = 24000;
    this.speed = 1.15;
    this.cap = 24000 * 120;
    this.ring = new Float32Array(this.cap);
    this.rIdx = 0; this.wIdx = 0; this.avail = 0;
    this.started = false;
    this.playing = false;
    this.currentTurnId = 0;
    this.reportedTurnId = -1;
    this.drainWait = 0;
    this.dcX = 0; this.dcY = 0;
    this.agcGain = 1.0;
    this.silRun = 0;
    this.fadeIn = 0;
    this.wsolaWin = 480;
    this.wsolaHalf = 240;
    this.wsolaBuf = new Float32Array(480);
    this.wsolaOut = new Float32Array(480);
    this.wsolaPos = 480;
    this.wsolaLen = 0;
    this.resPhase = 0;
    this.lastS = 0;
    this.rmsAcc = 0; this.rmsN = 0;
    this.hann = new Float32Array(480);
    for (let i = 0; i < 480; i++) this.hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / 480));

    this.port.onmessage = (e) => this.onMessage(e.data);
  }
  onMessage(d) {
    if (!d) return;
    if (d.cmd === "flush" || d.type === "clear") {
      this.rIdx = this.wIdx = this.avail = 0;
      this.started = this.playing = false;
      this.currentTurnId = 0;
      this.drainWait = 0; this.wsolaPos = 480; this.wsolaLen = 0;
      this.wsolaOut.fill(0); this.dcX = 0; this.dcY = 0;
      this.silRun = 0; this.lastS = 0; this.resPhase = 0;
    } else if (d.cmd === "speed" || d.type === "speed") {
      this.speed = Math.max(0.8, Math.min(1.6, Number(d.value ?? d.speed) || 1.15));
    } else if (d.cmd === "rate") {
      this.srcRate = Number(d.value) || 24000;
    } else if (d.type === "pcm" && d.samples) {
      if (d.sampleRate) this.srcRate = Number(d.sampleRate);
      this._pushFloat(d.samples);
    } else if (d.pcm) {
      if (typeof d.turnId === "number" && d.turnId > 0) this.currentTurnId = d.turnId;
      this._pushPcm(new Int16Array(d.pcm));
    }
  }
  _pushSample(x) {
    const maxSil = Math.floor(this.srcRate * 0.14);
    const y = x - this.dcX + 0.995 * this.dcY;
    this.dcX = x; this.dcY = y;
    const a = Math.abs(y);
    if (a < 0.004) {
      this.silRun++;
      if (this.silRun > maxSil) return;
    } else {
      this.silRun = 0;
      const target = Math.max(0.6, Math.min(10.0, 0.22 / Math.max(0.012, a)));
      const coeff = target < this.agcGain ? 0.02 : 0.004;
      this.agcGain += (target - this.agcGain) * coeff;
    }
    let v = y * this.agcGain;
    if (v > 0.92) v = 0.92 + 0.08 * Math.tanh((v - 0.92) * 5);
    else if (v < -0.92) v = -0.92 + 0.08 * Math.tanh((v + 0.92) * 5);
    if (this.avail < this.cap) {
      this.ring[this.wIdx] = v;
      this.wIdx = (this.wIdx + 1) % this.cap;
      this.avail++;
    }
  }
  _afterPush() {
    this.drainWait = 0;
    if (!this.started && this.avail >= Math.floor(this.srcRate * 0.06)) {
      this.started = true; this.playing = true; this.fadeIn = 240;
    }
    if (this.started && this.avail > 0 && this.currentTurnId > 0 && this.currentTurnId !== this.reportedTurnId) {
      this.reportedTurnId = this.currentTurnId;
      this.port.postMessage({ event: "playback_start", turnId: this.currentTurnId });
    }
  }
  _pushFloat(f32) {
    for (let i = 0; i < f32.length; i++) this._pushSample(f32[i]);
    this._afterPush();
  }
  _pushPcm(i16) {
    for (let i = 0; i < i16.length; i++) this._pushSample(i16[i] / 32768);
    this._afterPush();
  }
  _popSrc() {
    if (this.avail <= 0) return 0;
    const s = this.ring[this.rIdx];
    this.rIdx = (this.rIdx + 1) % this.cap;
    this.avail--;
    return s;
  }
  _nextSample() {
    if (Math.abs(this.speed - 1.0) < 0.02) return this._popSrc();
    if (this.wsolaPos >= this.wsolaLen) {
      const hopIn = Math.max(64, Math.round(this.wsolaHalf * this.speed));
      const search = 48;
      if (this.avail < this.wsolaWin + search) return this._popSrc();
      // WSOLA ±48-sample cross-correlation phase alignment for smooth 1.15x-1.35x speech
      let bestOff = 0, bestCorr = -1e9;
      for (let off = 0; off <= search; off += 4) {
        let corr = 0;
        for (let j = 0; j < 64; j += 2) corr += this.wsolaOut[this.wsolaHalf + j] * this.ring[(this.rIdx + off + j) % this.cap];
        if (corr > bestCorr) { bestCorr = corr; bestOff = off; }
      }
      for (let i = 0; i < this.wsolaWin; i++) this.wsolaBuf[i] = this.ring[(this.rIdx + bestOff + i) % this.cap];
      const adv = Math.min(hopIn + bestOff, this.avail);
      this.rIdx = (this.rIdx + adv) % this.cap;
      this.avail -= adv;
      for (let i = 0; i < this.wsolaHalf; i++) {
        this.wsolaOut[i] = this.wsolaOut[i + this.wsolaHalf] + this.wsolaBuf[i] * this.hann[i];
        this.wsolaOut[i + this.wsolaHalf] = this.wsolaBuf[i + this.wsolaHalf] * this.hann[i + this.wsolaHalf];
      }
      this.wsolaPos = 0; this.wsolaLen = this.wsolaHalf;
    }
    return this.wsolaOut[this.wsolaPos++];
  }
  process(_in, outputs) {
    const out = outputs[0] && outputs[0][0];
    if (!out) return true;
    if (!this.started) { out.fill(0); return true; }
    const step = this.srcRate / sampleRate;
    for (let i = 0; i < out.length; i++) {
      if (this.avail <= 0 && this.wsolaPos >= this.wsolaLen) {
        out[i] = 0;
        this.drainWait++;
        if (this.playing && this.drainWait > sampleRate * 0.9) {
          this.started = this.playing = false;
          this.port.postMessage({ event: "audio_end" });
        }
        continue;
      }
      this.drainWait = 0;
      this.resPhase += step;
      while (this.resPhase >= 1) { this.lastS = this._nextSample(); this.resPhase -= 1; }
      let s = this.lastS;
      if (this.fadeIn > 0) { s *= (240 - this.fadeIn) / 240; this.fadeIn--; }
      out[i] = s;
      this.rmsAcc += s * s; this.rmsN++;
    }
    if (this.rmsN >= 1536) {
      this.port.postMessage({ rms: Math.sqrt(this.rmsAcc / this.rmsN) });
      this.rmsAcc = 0; this.rmsN = 0;
    }
    return true;
  }
}
registerProcessor("pcm16-downsampler", Pcm16Downsampler);
registerProcessor("pcm-stream-player", PcmStreamPlayer);
`;

  // --- Utilities ---
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.remove("show"), 2200);
  }

  function setState(next) {
    serverState = STATE_META[next] ? next : "idle";
    document.body.dataset.state = serverState;
    const meta = STATE_META[serverState];
    el.stateLabel.textContent = callActive && serverState === "idle" ? "已就绪，请说话" : meta.label;
    el.stateSub.textContent = meta.sub;
    el.interruptBtn.classList.toggle("hidden", serverState !== "speaking" && serverState !== "thinking");
  }

  function scrollChat(force = false) {
    const nearBottom = el.chat.scrollHeight - el.chat.scrollTop - el.chat.clientHeight < 120;
    if (force || nearBottom) el.chat.scrollTop = el.chat.scrollHeight;
  }

  function trimChatDom() {
    const items = el.chat.querySelectorAll(".msg,.tool-pill");
    for (let i = 0; i < items.length - 120; i++) items[i].remove();
  }

  function addMessage(role, text, { draft = false } = {}) {
    el.emptyState.classList.add("hidden");
    const node = document.createElement("div");
    node.className = `msg ${role}${draft ? " draft" : ""}`;
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;
    node.appendChild(body);
    el.chat.appendChild(node);
    trimChatDom();
    scrollChat(true);
    return node;
  }

  function setMsgText(node, text) {
    const body = node.querySelector(".msg-body");
    if (body) body.textContent = text; else node.textContent = text;
  }

  function flushAiDelta() {
    rafTextId = 0;
    if (!pendingAiText) return;
    if (!activeAiEl) activeAiEl = addMessage("assistant", "");
    const body = activeAiEl.querySelector(".msg-body") || activeAiEl;
    body.textContent += pendingAiText;
    pendingAiText = "";
    scrollChat();
  }

  function appendAiDelta(delta) {
    pendingAiText += delta;
    if (!rafTextId) rafTextId = requestAnimationFrame(flushAiDelta);
  }

  // --- 60/120fps Canvas Fluid Audio Visualizer ---
  function startVisualizer() {
    const canvas = el.waveCanvas;
    const ctx = canvas.getContext("2d");
    let t = 0;

    function resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0) {
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }
    resize();
    window.addEventListener("resize", resize, { passive: true });

    function draw() {
      const w = canvas.clientWidth || 360;
      const h = canvas.clientHeight || 74;
      const mid = h / 2;
      const rawAmp = serverState === "speaking" ? playRms * 4.2
        : serverState === "listening" ? micRms * 5.0
        : serverState === "thinking" ? 0.24
        : 0.08;
      smoothAmp += (Math.min(1, Math.max(0.06, rawAmp)) - smoothAmp) * 0.14;
      playRms *= 0.92;
      micRms *= 0.9;
      t += serverState === "thinking" ? 0.085 : 0.045 + smoothAmp * 0.04;

      ctx.clearRect(0, 0, w, h);
      const colors = (STATE_META[serverState] || STATE_META.idle).colors;
      for (let layer = 0; layer < 3; layer++) {
        ctx.beginPath();
        const freq = 0.018 + layer * 0.007;
        const amp = (h * 0.34) * smoothAmp * (1 - layer * 0.22);
        for (let x = 0; x <= w; x += 4) {
          const env = Math.sin((x / w) * Math.PI);
          const y = mid + Math.sin(x * freq + t * (1 + layer * 0.35) + layer * 1.4) * amp * env;
          if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.strokeStyle = colors[layer];
        ctx.globalAlpha = 0.85 - layer * 0.24;
        ctx.lineWidth = 2.4 - layer * 0.5;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  // --- Audio Pipeline ---
  async function ensureAudio() {
    if (audioCtx && playNode) {
      if (audioCtx.state === "suspended") await audioCtx.resume();
      return;
    }
    if (audioInitPromise) return audioInitPromise;
    audioInitPromise = (async () => {
      const ctx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
      audioCtx = ctx;
      const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
      const url = URL.createObjectURL(blob);
      try {
        await ctx.audioWorklet.addModule(url);
      } finally {
        URL.revokeObjectURL(url);
      }
      playNode = new AudioWorkletNode(ctx, "pcm-stream-player");
      playNode.connect(ctx.destination);
      playNode.port.postMessage({ cmd: "rate", value: ttsSampleRate });
      playNode.port.postMessage({ cmd: "speed", value: playbackSpeed });
      playNode.port.onmessage = (e) => {
        if (typeof e.data.rms === "number") playRms = e.data.rms;
        if (e.data.event === "playback_start" && typeof e.data.turnId === "number") {
          sendJson({ type: "playback_start", round_id: e.data.turnId, text_idx: 0 });
        }
        if (e.data.event === "audio_end" && serverState === "speaking") setState(callActive ? "listening" : "idle");
      };
      if (ctx.state === "suspended") await ctx.resume();
    })();
    try {
      await audioInitPromise;
    } finally {
      audioInitPromise = null;
    }
  }

  async function toggleCall() {
    if (callActive) {
      stopCall();
      return;
    }
    if (micStarting) return;
    micStarting = true;
    try {
      await ensureAudio();
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      const src = audioCtx.createMediaStreamSource(micStream);
      micNode = new AudioWorkletNode(audioCtx, "pcm16-downsampler");
      micNode.port.onmessage = (e) => {
        if (typeof e.data.rms === "number") micRms = e.data.rms;
        if (ws && ws.readyState === WebSocket.OPEN && e.data.pcm) ws.send(e.data.pcm);
      };
      src.connect(micNode);
      callActive = true;
      el.micBtn.classList.add("live");
      el.micLabel.textContent = "结束通话";
      setState("listening");
      showToast("语音通话已开启");
    } catch (err) {
      showToast(`无法访问麦克风: ${err.message || err}`);
    } finally {
      micStarting = false;
    }
  }

  function stopCall() {
    callActive = false;
    if (micNode) { micNode.disconnect(); micNode = null; }
    if (micStream) { micStream.getTracks().forEach((t) => t.stop()); micStream = null; }
    el.micBtn.classList.remove("live");
    el.micLabel.textContent = "开始通话";
    setState("idle");
  }

  // --- WebSocket ---
  function connectWs() {
    clearTimeout(reconnectTimer);
    const scheme = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${scheme}//${location.host}/ws`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      activeTurnId = 0;
      reconnectDelay = 1500;
      el.connDot.className = "dot ok";
      clearTimeout(reconnectTimer);
    };
    ws.onclose = () => {
      el.connDot.className = "dot err";
      reconnectTimer = setTimeout(connectWs, reconnectDelay);
      reconnectDelay = Math.min(5000, Math.round(reconnectDelay * 1.6));
    };
    ws.onmessage = async (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        if (ev.data.byteLength <= 4) return;
        const chunkTurnId = new DataView(ev.data).getUint32(0, true);
        if (chunkTurnId < activeTurnId) return;
        const pcmBuf = ev.data.slice(4);
        if (!playNode) await ensureAudio().catch(() => {});
        if (playNode) playNode.port.postMessage({ pcm: pcmBuf, turnId: chunkTurnId }, [pcmBuf]);
        return;
      }
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      handleEvent(msg);
    };
  }

  function handleEvent(msg) {
    switch (msg.type) {
      case "ready":
      case "session_ready":
        ttsSampleRate = msg.sample_rate || msg.tts_sample_rate || 24000;
        playbackSpeed = msg.playback_speed || 1.15;
        if (playNode) {
          playNode.port.postMessage({ cmd: "rate", value: ttsSampleRate });
          playNode.port.postMessage({ cmd: "speed", value: playbackSpeed });
        }
        if (msg.mode) el.modeBadge.textContent = msg.mode;
        if (msg.task_id) el.mTask.textContent = `Task ${String(msg.task_id).slice(-6)}`;
        if (msg.log_path) el.logPath.textContent = msg.log_path;
        break;
      case "state":
        setState(msg.state);
        break;
      case "transcript":
        if (!msg.final) {
          if (!draftUserEl) draftUserEl = addMessage("user", msg.text || "", { draft: true });
          else setMsgText(draftUserEl, msg.text || "");
          scrollChat();
        } else if (msg.clear) {
          if (draftUserEl) { draftUserEl.remove(); draftUserEl = null; }
        } else {
          if (draftUserEl) { setMsgText(draftUserEl, msg.text || ""); draftUserEl.classList.remove("draft"); draftUserEl = null; }
          else if (msg.text) addMessage("user", msg.text);
          activeAiEl = null;
        }
        break;
      case "assistant_delta":
        appendAiDelta(msg.delta || "");
        break;
      case "assistant_done":
        if (rafTextId) { cancelAnimationFrame(rafTextId); flushAiDelta(); }
        if (!activeAiEl && msg.text) activeAiEl = addMessage("assistant", msg.text);
        else if (activeAiEl && msg.text) setMsgText(activeAiEl, msg.text);
        activeAiEl = null;
        break;
      case "tool_event": {
        el.emptyState.classList.add("hidden");
        const pill = document.createElement("div");
        pill.className = "tool-pill";
        const ms = msg.elapsed_ms != null ? `${Number(msg.elapsed_ms).toFixed(1)}ms` : "";
        pill.textContent = `⚡ ${msg.name}${ms ? ` · ${ms}` : ""}${msg.result ? ` → ${String(msg.result).slice(0, 60)}` : ""}`;
        el.chat.appendChild(pill);
        trimChatDom();
        scrollChat();
        break;
      }
      case "latency": {
        const fa = msg.tts_ms ?? msg.llm_ms;
        if (fa != null) el.mTtfa.textContent = `${Math.round(fa)}ms`;
        if (msg.total_ms != null) el.mTotal.textContent = `${Math.round(msg.total_ms)}ms`;
        if (msg.rss_mb != null) el.mRss.textContent = `${msg.rss_mb}MB`;
        if (activeAiEl && !activeAiEl.querySelector(".msg-meta")) {
          const meta = document.createElement("div");
          meta.className = "msg-meta";
          const parts = [];
          if (msg.asr_ms > 0) parts.push(`ASR ${Math.round(msg.asr_ms)}ms`);
          parts.push(`首句 ${Math.round(msg.first_sentence_ms ?? msg.llm_ms ?? 0)}ms`);
          parts.push(`TTS ${Math.round(msg.tts_ms || 0)}ms`);
          parts.push(`端到端 ${Math.round(msg.total_ms || 0)}ms`);
          meta.textContent = parts.join(" · ");
          activeAiEl.appendChild(meta);
        }
        break;
      }
      case "audio_end":
        break;
      case "interrupt":
        if (typeof msg.turn_id === "number") activeTurnId = Math.max(activeTurnId, msg.turn_id);
        if (playNode) playNode.port.postMessage({ cmd: "flush" });
        activeAiEl = null;
        break;
      case "config_updated":
        if (msg.mode) el.modeBadge.textContent = msg.mode;
        if (typeof msg.sample_rate === "number") {
          ttsSampleRate = msg.sample_rate;
          if (playNode) playNode.port.postMessage({ cmd: "rate", value: ttsSampleRate });
        }
        if (typeof msg.playback_speed === "number") setSpeedUI(msg.playback_speed);
        break;
      case "error":
        showToast(msg.message || "服务异常");
        addMessage("assistant", `⚠️ ${msg.message || "服务异常"}`);
        activeAiEl = null;
        break;
    }
  }

  function sendJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
    else showToast("连接尚未就绪");
  }

  function sendText(text) {
    const clean = text.trim();
    if (!clean) return;
    void ensureAudio().catch(() => {});
    activeAiEl = null;
    sendJson({ type: "text", text: clean });
  }

  // --- Admin Console & APIs ---
  function toggleDrawer(open) {
    const show = open ?? !el.drawer.classList.contains("open");
    el.drawer.classList.toggle("open", show);
    el.backdrop.classList.toggle("open", show);
    el.drawer.setAttribute("aria-hidden", String(!show));
    if (show) { loadHardware(); loadLogs(); }
  }

  function setSpeedUI(val) {
    playbackSpeed = Number(val) || 1.15;
    el.speedSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("active", Math.abs(Number(b.dataset.speed) - playbackSpeed) < 0.02));
    if (playNode) playNode.port.postMessage({ cmd: "speed", value: playbackSpeed });
  }

  async function loadConfig() {
    const res = await fetch("/api/config").then((r) => r.json()).catch(() => null);
    if (!res) return;
    const c = res.config;
    el.modeBadge.textContent = res.active_mode || c.mode;
    el.cfgMode.innerHTML = (res.supported_modes || []).map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
    el.cfgMode.value = c.mode;
    el.cfgPersona.innerHTML = (res.personas || []).map((p) => `<option value="${esc(p.id)}">${esc(p.label)}</option>`).join("");
    el.cfgPersona.value = c.persona;
    el.cfgVoice.innerHTML = (res.voices || []).map((v) => `<option value="${esc(v.id)}">${esc(v.label)}</option>`).join("");
    el.cfgVoice.value = c.tts_voice || "";
    el.cfgSilence.value = c.silence_ms; el.vSilence.textContent = `${c.silence_ms}ms`;
    el.cfgVad.value = c.vad_threshold; el.vVad.textContent = Number(c.vad_threshold).toFixed(2);
    el.cfgBarge.value = c.barge_in_frames; el.vBarge.textContent = `${c.barge_in_frames} 帧`;
    el.cfgTools.checked = Boolean(c.enable_tools);
    setSpeedUI(c.playback_speed || 1.15);
  }

  async function saveConfig(persist) {
    const body = {
      mode: el.cfgMode.value, persona: el.cfgPersona.value, voice: el.cfgVoice.value,
      silence_ms: Number(el.cfgSilence.value), vad_threshold: Number(el.cfgVad.value),
      barge_in_frames: Number(el.cfgBarge.value), playback_speed: playbackSpeed,
      enable_tools: el.cfgTools.checked, persist,
    };
    try {
      const r = await fetch("/api/config", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const res = await r.json();
      el.modeBadge.textContent = res.active_mode || body.mode;
      showToast(persist ? "已生效并保存到本地默认配置" : "参数已实时生效");
    } catch (err) {
      showToast(`配置保存失败: ${err.message || err}`);
    }
  }

  async function runAiOptimize(goal) {
    el.optRunBtn.disabled = true;
    try {
      const r = await fetch("/api/ai-optimize", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ goal, apply: true }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const res = await r.json();
      el.optResult.classList.remove("hidden");
      const why = res.reasons || res.rationale || [];
      el.optResult.textContent = `方案 [${res.preset}]：${why.join(" · ") || "参数已优化"}`;
      await loadConfig();
      showToast("AI 调优方案已应用");
    } catch (err) {
      showToast(`AI 优化失败: ${err.message || err}`);
    } finally {
      el.optRunBtn.disabled = false;
    }
  }

  async function loadHardware() {
    const res = await fetch("/api/hardware").then((r) => r.json()).catch(() => null);
    if (!res) return;
    const h = res.hardware || {};
    el.hwBadge.textContent = `${h.chip || "Host"} · ${h.ram_gb || "?"}GB`;
    el.mRss.textContent = `${res.rss_mb ?? "--"}MB`;
    el.hwGrid.innerHTML = [
      ["芯片", h.chip], ["内存 / 档位", `${h.ram_gb}GB · ${(h.tier || "").toUpperCase()}`],
      ["活跃模式", res.active_mode], ["进程内存", `${res.rss_mb} MB`],
    ].map(([k, v]) => `<div class="kv"><span>${esc(k)}</span><b>${esc(v ?? "--")}</b></div>`).join("");
    const pills = [
      ...Object.entries(res.ports || {}).map(([k, v]) => [k, v]),
      ...["silero_vad", "x_asr", "kokoro"].map((k) => [k, Boolean(res.local_models && res.local_models[k])]),
    ];
    el.servicePills.innerHTML = pills.map(([k, up]) => `<span class="sp ${up ? "up" : "down"}">${up ? "●" : "○"} ${esc(k)}</span>`).join("");
  }

  async function loadLogs() {
    const res = await fetch("/api/logs/latest?limit=40").then((r) => r.json()).catch(() => null);
    if (!res) return;
    if (res.log_path) el.logPath.textContent = res.log_path;
    const rounds = res.rounds || [];
    el.roundList.innerHTML = rounds.length
      ? rounds.slice(-12).reverse().map((r) => `<div class="round-item"><div class="rh"><span>${esc(r.round_tag || r.round_id)}</span><span>${Math.round(r.e2e_ttfa_ms ?? r.total_ms ?? 0)}ms</span></div><div class="rt">${esc(r.user_text || "(语音输入)")}</div></div>`).join("")
      : `<div class="round-item"><div class="rt" style="color:var(--muted)">暂无对话轮次记录，发送一条消息即可生成</div></div>`;
  }

  // --- Bindings ---
  el.micBtn.addEventListener("click", toggleCall);
  el.orbBtn.addEventListener("click", () => {
    if (serverState === "speaking" || serverState === "thinking") sendJson({ type: "interrupt" });
    else toggleCall();
  });
  el.interruptBtn.addEventListener("click", () => sendJson({ type: "interrupt" }));
  el.welcomeBtn.addEventListener("click", () => { void ensureAudio().catch(() => {}); sendJson({ type: "welcome" }); });
  el.clearBtn.addEventListener("click", () => {
    sendJson({ type: "clear" });
    if (playNode) playNode.port.postMessage({ cmd: "flush" });
    draftUserEl = activeAiEl = null;
    el.chat.querySelectorAll(".msg,.tool-pill").forEach((n) => n.remove());
    el.emptyState.classList.remove("hidden");
    showToast("对话已清空");
  });
  el.textForm.addEventListener("submit", (e) => { e.preventDefault(); sendText(el.textInput.value); el.textInput.value = ""; });
  el.starterChips.addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) sendText(b.dataset.text || ""); });

  el.consoleBtn.addEventListener("click", () => toggleDrawer(true));
  el.backdrop.addEventListener("click", () => toggleDrawer(false));
  el.closeDrawerBtn.addEventListener("click", () => toggleDrawer(false));
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    el.tabConfig.classList.toggle("hidden", tab.dataset.tab !== "config");
    el.tabLogs.classList.toggle("hidden", tab.dataset.tab !== "logs");
    if (tab.dataset.tab === "logs") { loadHardware(); loadLogs(); }
  }));

  el.optPresets.addEventListener("click", (e) => { const b = e.target.closest(".preset"); if (b) runAiOptimize(b.dataset.goal); });
  el.optRunBtn.addEventListener("click", () => runAiOptimize(el.optGoalInput.value));
  el.speedSeg.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) setSpeedUI(b.dataset.speed); });
  el.cfgSilence.addEventListener("input", () => { el.vSilence.textContent = `${el.cfgSilence.value}ms`; });
  el.cfgVad.addEventListener("input", () => { el.vVad.textContent = Number(el.cfgVad.value).toFixed(2); });
  el.cfgBarge.addEventListener("input", () => { el.vBarge.textContent = `${el.cfgBarge.value} 帧`; });
  el.applyCfgBtn.addEventListener("click", () => saveConfig(false));
  el.saveCfgBtn.addEventListener("click", () => saveConfig(true));
  el.refreshHwBtn.addEventListener("click", loadHardware);
  el.refreshLogsBtn.addEventListener("click", loadLogs);
  el.copyLogPathBtn.addEventListener("click", () => navigator.clipboard?.writeText(el.logPath.textContent).then(() => showToast("已复制日志路径")));

  window.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") { e.preventDefault(); toggleDrawer(); return; }
    if (e.key === "Escape") {
      if (el.drawer.classList.contains("open")) toggleDrawer(false);
      else if (serverState === "speaking" || serverState === "thinking") sendJson({ type: "interrupt" });
      return;
    }
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (e.code === "Space" && !el.drawer.classList.contains("open") && !["INPUT", "TEXTAREA", "SELECT", "BUTTON"].includes(tag)) {
      e.preventDefault(); toggleCall();
    }
  });

  startVisualizer();
  connectWs();
  loadConfig();
  loadHardware();
})();
