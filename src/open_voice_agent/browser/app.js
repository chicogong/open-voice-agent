const elements = {
  start: document.querySelector("#startButton"),
  sample: document.querySelector("#sampleButton"),
  audioInput: document.querySelector("#audioInput"),
  stop: document.querySelector("#stopButton"),
  clear: document.querySelector("#clearButton"),
  connection: document.querySelector(".connection"),
  connectionStatus: document.querySelector("#connectionStatus"),
  stateKicker: document.querySelector("#stateKicker"),
  inputMode: document.querySelector("#inputMode"),
  probability: document.querySelector("#probability"),
  sampleRate: document.querySelector("#sampleRate"),
  duration: document.querySelector("#duration"),
  vadState: document.querySelector("#vadState"),
  energy: document.querySelector("#energy"),
  asrStatus: document.querySelector("#asrStatus"),
  liveTranscript: document.querySelector("#liveTranscript"),
  transcriptList: document.querySelector("#transcriptList"),
  llmStatus: document.querySelector("#llmStatus"),
  ttsStatus: document.querySelector("#ttsStatus"),
  liveAssistant: document.querySelector("#liveAssistant"),
  assistantList: document.querySelector("#assistantList"),
  sentAudio: document.querySelector("#sentAudio"),
  playedAudio: document.querySelector("#playedAudio"),
  playedText: document.querySelector("#playedText"),
  asrLatency: document.querySelector("#asrLatency"),
  llmLatency: document.querySelector("#llmLatency"),
  ttsLatency: document.querySelector("#ttsLatency"),
  playbackLatency: document.querySelector("#playbackLatency"),
  latencyTotal: document.querySelector("#latencyTotal"),
  segAsr: document.querySelector("#segAsr"),
  segLlm: document.querySelector("#segLlm"),
  segTts: document.querySelector("#segTts"),
  segPlay: document.querySelector("#segPlay"),
  bargeInCount: document.querySelector("#bargeInCount"),
  smartTurnBadge: document.querySelector("#smartTurnBadge"),
  smartTurnText: document.querySelector("#smartTurnText"),
  heroLatency: document.querySelector("#heroLatency"),
  heroPlayout: document.querySelector("#heroPlayout"),
  playoutFill: document.querySelector("#playoutFill"),
  heroTurnDecision: document.querySelector("#heroTurnDecision"),
  heroTurnReason: document.querySelector("#heroTurnReason"),
  heroBargeIn: document.querySelector("#heroBargeIn"),
  orbTag: document.querySelector("#orbTag"),
  errors: document.querySelector("#errorMessage"),
  events: document.querySelector("#eventList"),
  canvas: document.querySelector("#waveform"),
  demoNotice: document.querySelector("#demoNotice"),
};

const BROWSER_PROTOCOL_VERSION = 1;
const demoMode = document.body.dataset.demoMode === "true";

if (demoMode && elements.demoNotice) {
  elements.demoNotice.hidden = false;
  elements.inputMode.textContent = "Mock 演示模式 · 固定转写与合成音 · 不调用真实 Provider";
}

let stream;
let context;
let capture;
let mute;
let socket;
let stopping = false;
let inputGeneration = 0;
let fileSessionActive = false;
let audioPumping = false;
let bargeInTotal = 0;
let waveform = new Float32Array(512);
let wavePhase = 0;
const playbackSources = new Map();
const playbackNextTime = new Map();
const playbackStartTimers = new Map();

const TURN_ACTION_LABELS = {
  interrupt: "真实打断 · 放行",
  backchannel: "附和忽略",
  ignore_echo: "回声抑制",
  hold: "等待说完",
  commit: "语义完句",
  none: "安静观测",
};

function setConnection(label, live = false) {
  elements.connectionStatus.textContent = label;
  elements.connection.classList.toggle("live", live);
}

function setVoiceState(state, label) {
  document.body.dataset.voiceState = state;
  elements.stateKicker.textContent = label;
}

function setError(message = "") {
  elements.errors.textContent = message;
}

function resetMetrics() {
  elements.probability.textContent = "0.000";
  elements.duration.textContent = "0.00 s";
  elements.vadState.textContent = "idle";
  elements.energy.textContent = "— dBFS";
  if (elements.heroPlayout) elements.heroPlayout.textContent = "0.00 / 0.00 s";
  if (elements.playoutFill) elements.playoutFill.style.width = "0%";
}

function refreshInputControls() {
  const connected = socket?.readyState === WebSocket.OPEN;
  const canInject = fileSessionActive && connected && !audioPumping && !stopping;
  elements.start.disabled = Boolean(stream || fileSessionActive || connected);
  elements.sample.disabled = connected ? !canInject : false;
  elements.audioInput.disabled = connected ? !canInject : false;
  elements.stop.disabled = !connected || stopping;
}

function activeAccentColor() {
  const styles = getComputedStyle(document.documentElement);
  const state = document.body.dataset.voiceState;
  if (state === "speaking") return styles.getPropertyValue("--coral").trim() || "#c2410c";
  if (state === "thinking") return styles.getPropertyValue("--amber").trim() || "#b4690e";
  return styles.getPropertyValue("--aqua").trim() || "#0d6e5d";
}

function drawWaveform() {
  const canvas = elements.canvas;
  if (!canvas) return;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.floor(canvas.clientWidth * ratio);
  const height = Math.floor(canvas.clientHeight * ratio);
  if (width > 0 && height > 0 && (canvas.width !== width || canvas.height !== height)) {
    canvas.width = width;
    canvas.height = height;
  }
  const drawing = canvas.getContext("2d");
  if (!drawing || width === 0 || height === 0) {
    requestAnimationFrame(drawWaveform);
    return;
  }
  drawing.clearRect(0, 0, width, height);

  let energyPeak = 0;
  for (let i = 0; i < waveform.length; i += 1) {
    const abs = Math.abs(waveform[i]);
    if (abs > energyPeak) energyPeak = abs;
  }
  wavePhase += 0.035;
  const accent = activeAccentColor();
  const midY = height / 2;

  const grad = drawing.createLinearGradient(0, 0, 0, height);
  grad.addColorStop(0, `${accent}24`);
  grad.addColorStop(0.5, `${accent}0a`);
  grad.addColorStop(1, `${accent}24`);

  drawing.beginPath();
  for (let index = 0; index < waveform.length; index += 1) {
    const t = index / (waveform.length - 1);
    const x = t * width;
    const sample = energyPeak > 0.003
      ? waveform[index]
      : Math.sin(t * Math.PI * 5 + wavePhase) * Math.sin(t * Math.PI) * 0.065;
    const y = midY - sample * height * 0.42;
    if (index === 0) drawing.moveTo(x, y);
    else drawing.lineTo(x, y);
  }
  drawing.strokeStyle = accent;
  drawing.lineWidth = 2 * ratio;
  drawing.lineJoin = "round";
  drawing.stroke();

  drawing.lineTo(width, midY);
  drawing.lineTo(0, midY);
  drawing.closePath();
  drawing.fillStyle = grad;
  drawing.fill();

  requestAnimationFrame(drawWaveform);
}

function consumePcm(buffer) {
  const pcm = new Int16Array(buffer);
  const stride = Math.max(1, Math.floor(pcm.length / waveform.length));
  for (let index = 0; index < waveform.length; index += 1) {
    waveform[index] = (pcm[Math.min(index * stride, pcm.length - 1)] || 0) / 32768;
  }
  if (socket?.readyState === WebSocket.OPEN) {
    if (socket.bufferedAmount > 512 * 1024) {
      setError("音频发送速度跟不上采集速度，监听已停止。请检查本地服务负载。");
      stopListening();
      return;
    }
    socket.send(buffer);
  }
}

function addEvent(message) {
  elements.events.querySelector(".empty-event")?.remove();
  const item = document.createElement("li");
  item.className = message.event === "speech_end" ? "event-end" : "event-start";
  const seconds = (message.at_ms / 1000).toFixed(2);
  const label = message.event === "speech_start" ? "检测到说话" : "检测到停顿";
  item.innerHTML = `<time>${seconds}s</time><strong>${label}</strong><span>p=${message.probability.toFixed(3)} · ${message.energy_dbfs.toFixed(1)} dBFS</span>`;
  elements.events.prepend(item);
  setVoiceState(message.event === "speech_start" ? "listening" : "thinking", message.event === "speech_start" ? "正在听你说" : "正在理解");
}

function cancelPlayback(turnId) {
  const sources = playbackSources.get(turnId) || new Set();
  playbackSources.delete(turnId);
  playbackNextTime.delete(turnId);
  const timers = playbackStartTimers.get(turnId) || new Map();
  playbackStartTimers.delete(turnId);
  for (const timer of timers.values()) window.clearTimeout(timer);
  for (const source of sources) {
    try { source.stop(); } catch (_) { /* already stopped */ }
  }
}

function cancelAllPlayback() {
  for (const turnId of playbackSources.keys()) cancelPlayback(turnId);
}

function scheduleAudio(message) {
  if (!context || context.state === "closed") return;
  const binary = atob(message.payload);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  const view = new DataView(bytes.buffer);
  const sampleCount = bytes.byteLength / message.sample_width;
  const frameCount = sampleCount / message.channels;
  const buffer = context.createBuffer(message.channels, frameCount, message.sample_rate);
  for (let channel = 0; channel < message.channels; channel += 1) {
    const output = buffer.getChannelData(channel);
    for (let frame = 0; frame < frameCount; frame += 1) {
      output[frame] = view.getInt16((frame * message.channels + channel) * 2, true) / 32768;
    }
  }
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  const sources = playbackSources.get(message.turn_id) || new Set();
  sources.add(source);
  playbackSources.set(message.turn_id, sources);
  const startAt = Math.max(context.currentTime + 0.02, playbackNextTime.get(message.turn_id) || 0);
  playbackNextTime.set(message.turn_id, startAt + buffer.duration);
  const timers = playbackStartTimers.get(message.turn_id) || new Map();
  const timer = window.setTimeout(() => {
    timers.delete(message.frame_id);
    if (socket?.readyState === WebSocket.OPEN && playbackSources.get(message.turn_id)?.has(source)) {
      socket.send(JSON.stringify({ type: "playback_started", turn_id: message.turn_id, frame_id: message.frame_id }));
    }
  }, Math.max(0, (startAt - context.currentTime) * 1000));
  timers.set(message.frame_id, timer);
  playbackStartTimers.set(message.turn_id, timers);
  elements.ttsStatus.textContent = "正在播放";
  setVoiceState("speaking", "Nova 正在说");
  source.addEventListener("ended", () => {
    const active = playbackSources.get(message.turn_id);
    if (!active?.has(source)) return;
    active.delete(source);
    const activeTimers = playbackStartTimers.get(message.turn_id);
    if (activeTimers?.has(message.frame_id)) {
      window.clearTimeout(activeTimers.get(message.frame_id));
      activeTimers.delete(message.frame_id);
    }
    if (active.size === 0) {
      playbackSources.delete(message.turn_id);
      playbackNextTime.delete(message.turn_id);
      playbackStartTimers.delete(message.turn_id);
      elements.ttsStatus.textContent = "播放完成";
      setVoiceState("listening", "继续听你说");
    }
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "playback_ack", turn_id: message.turn_id, frame_id: message.frame_id }));
    }
  });
  source.start(startAt);
}

function handleServerMessage(message) {
  if (message.type === "ready") {
    if (message.protocol_version !== BROWSER_PROTOCOL_VERSION) {
      setError(`协议版本不兼容：浏览器需要 v${BROWSER_PROTOCOL_VERSION}。`);
      socket?.close(1002, "protocol version mismatch");
      return;
    }
    setConnection("正在监听", true);
    elements.sampleRate.textContent = `${message.input.sample_rate.toLocaleString()} Hz`;
    if (elements.orbTag) {
      elements.orbTag.textContent = `${Math.round(message.input.sample_rate / 1000)} kHz · PCM16`;
    }
    refreshInputControls();
    elements.asrStatus.textContent = message.asr.enabled ? "ASR 在线" : "ASR 未启用";
    elements.asrStatus.classList.toggle("enabled", message.asr.enabled);
    elements.liveTranscript.textContent = message.asr.enabled
      ? "请开始说话…"
      : "使用 --asr-model-dir 启动服务后可查看实时转写。";
    elements.llmStatus.textContent = message.llm.enabled ? "LLM 在线" : "LLM 未启用";
    elements.llmStatus.classList.toggle("enabled", message.llm.enabled);
    elements.ttsStatus.textContent = message.tts.enabled ? "TTS 在线" : "TTS 未启用";
    elements.ttsStatus.classList.toggle("enabled", message.tts.enabled);
    elements.liveAssistant.textContent = message.llm.enabled
      ? "等待一句完整的转写…"
      : "使用 --llm 启动服务后，回答会逐字出现在这里。";
    if (capture && mute) capture.connect(mute).connect(context.destination);
  } else if (message.type === "level") {
    elements.probability.textContent = message.probability.toFixed(3);
    elements.duration.textContent = `${(message.audio_duration_ms / 1000).toFixed(2)} s`;
    elements.vadState.textContent = message.state;
    elements.energy.textContent = `${message.energy_dbfs.toFixed(1)} dBFS`;
  } else if (message.type === "vad_event") {
    addEvent(message);
  } else if (message.type === "transcript") {
    if (message.is_final) {
      const paragraph = document.createElement("p");
      const timestamp = document.createElement("small");
      timestamp.textContent = `${(message.at_ms / 1000).toFixed(2)}s`;
      paragraph.append(timestamp, document.createTextNode(message.text || "（未识别到文字）"));
      elements.transcriptList.prepend(paragraph);
      elements.liveTranscript.textContent = message.text || "（未识别到文字）";
      setVoiceState("thinking", "正在理解");
    } else {
      elements.liveTranscript.textContent = message.text;
    }
  } else if (message.type === "assistant") {
    elements.llmStatus.textContent = message.is_final ? "回答完成" : message.text ? "正在回答" : "正在思考";
    elements.liveAssistant.textContent = message.text || "正在生成第一段文字…";
    setVoiceState(message.text ? "speaking" : "thinking", message.text ? "Nova 正在回答" : "正在思考");
    if (message.is_final) {
      const paragraph = document.createElement("p");
      const timestamp = document.createElement("small");
      timestamp.textContent = `TURN ${message.turn_id}`;
      paragraph.append(timestamp, document.createTextNode(message.text || "（模型未返回文字）"));
      elements.assistantList.prepend(paragraph);
      elements.liveAssistant.textContent = message.text || "（模型未返回文字）";
    }
  } else if (message.type === "assistant_cancelled") {
    cancelPlayback(message.turn_id);
    bargeInTotal += 1;
    if (elements.bargeInCount) {
      elements.bargeInCount.textContent = `打断 ${bargeInTotal} 次`;
      elements.bargeInCount.classList.add("active");
    }
    if (elements.heroBargeIn) {
      elements.heroBargeIn.textContent = `${bargeInTotal} 次`;
    }
    elements.events.querySelector(".empty-event")?.remove();
    const item = document.createElement("li");
    item.className = "event-bargein";
    item.innerHTML = `<time>TURN ${message.turn_id}</time><strong>用户打断 (Barge-in)</strong><span>已取消当前生成与播放</span>`;
    elements.events.prepend(item);
    elements.llmStatus.textContent = "已被新语音打断";
    if (elements.ttsStatus.classList.contains("enabled")) elements.ttsStatus.textContent = "播放已打断";
    elements.liveAssistant.textContent = "已停止上一轮回答，正在听你说…";
    setVoiceState("listening", "已打断，继续听你说");
  } else if (message.type === "turn_decision") {
    elements.events.querySelector(".empty-event")?.remove();
    const item = document.createElement("li");
    const isInterrupt = message.action === "interrupt";
    const isBackchannel = message.action === "backchannel" || message.action === "ignore_echo";
    item.className = isInterrupt ? "event-bargein" : isBackchannel ? "event-backchannel" : "event-start";
    const turnLabel = message.turn_id != null ? `TURN ${message.turn_id}` : `${(message.decided_at_ms / 1000).toFixed(2)}s`;
    const actionLabel = TURN_ACTION_LABELS[message.action] || message.action;
    item.innerHTML = `<time>${turnLabel}</time><strong>Smart Turn · ${actionLabel}</strong><span>${message.reason} · ${message.engine}</span>`;
    elements.events.prepend(item);

    if (elements.heroTurnDecision) elements.heroTurnDecision.textContent = actionLabel;
    if (elements.heroTurnReason) elements.heroTurnReason.textContent = `${message.reason} · ${message.engine}`;
    if (elements.smartTurnText) elements.smartTurnText.textContent = `Smart Turn · ${actionLabel}`;
    if (elements.smartTurnBadge) {
      elements.smartTurnBadge.classList.toggle("decision-bargein", isInterrupt);
      elements.smartTurnBadge.classList.toggle("decision-backchannel", isBackchannel);
    }
  } else if (message.type === "audio_frame") {
    scheduleAudio(message);
  } else if (message.type === "playback_state") {
    const sentSec = (message.sent_ms / 1000).toFixed(2);
    const playedSec = (message.played_ms / 1000).toFixed(2);
    elements.sentAudio.textContent = `${sentSec} s`;
    elements.playedAudio.textContent = `${playedSec} s`;
    elements.playedText.textContent = message.played_text || "—";
    if (elements.heroPlayout) elements.heroPlayout.textContent = `${playedSec} / ${sentSec} s`;
    if (elements.playoutFill) {
      const pct = message.sent_ms > 0 ? Math.min(100, Math.round((message.played_ms / message.sent_ms) * 100)) : 0;
      elements.playoutFill.style.width = `${pct}%`;
    }
  } else if (message.type === "latency") {
    const duration = message.durations_ms;
    const format = (value) => {
      if (!Number.isFinite(value)) return "—";
      if (value < 1) return `${value.toFixed(3)} ms`;
      if (value < 10) return `${value.toFixed(1)} ms`;
      return `${Math.round(value)} ms`;
    };
    elements.asrLatency.textContent = format(duration.asr_finalize_ms);
    elements.llmLatency.textContent = format(duration.llm_ttft_ms);
    elements.ttsLatency.textContent = format(duration.tts_first_audio_ms);
    // playback_start_ms is cumulative from speech_end; compute stage delta for the stacked bar.
    const playDelta =
      Number.isFinite(duration.playback_start_ms) && Number.isFinite(duration.server_first_audio_ms)
        ? Math.max(0, duration.playback_start_ms - duration.server_first_audio_ms)
        : 0;
    elements.playbackLatency.textContent = format(
      Number.isFinite(duration.playback_start_ms) ? playDelta : duration.playback_start_ms
    );
    const vals = [
      Math.max(0, Number.isFinite(duration.asr_finalize_ms) ? duration.asr_finalize_ms : 0),
      Math.max(0, Number.isFinite(duration.llm_ttft_ms) ? duration.llm_ttft_ms : 0),
      Math.max(0, Number.isFinite(duration.tts_first_audio_ms) ? duration.tts_first_audio_ms : 0),
      playDelta,
    ];
    const stageSum = vals.reduce((acc, v) => acc + v, 0);
    const e2eTotal = Number.isFinite(duration.playback_start_ms)
      ? duration.playback_start_ms
      : Number.isFinite(duration.server_first_audio_ms)
        ? duration.server_first_audio_ms
        : stageSum;
    if (elements.latencyTotal) {
      elements.latencyTotal.textContent = e2eTotal > 0 ? `总计 ${format(e2eTotal)}` : "—";
    }
    if (elements.heroLatency && e2eTotal > 0) {
      elements.heroLatency.textContent = format(e2eTotal);
    }
    const segs = [elements.segAsr, elements.segLlm, elements.segTts, elements.segPlay];
    let offset = 0;
    segs.forEach((seg, idx) => {
      if (!seg) return;
      const w = stageSum > 0 ? (vals[idx] / stageSum) * 100 : 0;
      seg.setAttribute("x", offset.toFixed(2));
      seg.setAttribute("width", w.toFixed(2));
      offset += w;
    });
  } else if (message.type === "stopped") {
    elements.duration.textContent = `${(message.audio_duration_ms / 1000).toFixed(2)} s`;
    cleanup("已停止");
  } else if (message.type === "error") {
    setError(message.message);
    if (message.stage === "llm") elements.llmStatus.textContent = "LLM 错误";
  }
}

function connectSession(sampleRate) {
  return new Promise((resolve, reject) => {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${protocol}://${location.host}/ws/vad`);
    socket.addEventListener("open", () => {
      socket.send(JSON.stringify({
        type: "hello",
        protocol_version: BROWSER_PROTOCOL_VERSION,
        sample_rate: sampleRate,
        channels: 1,
        sample_width: 2,
      }));
    });
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      handleServerMessage(message);
      if (message.type === "ready") resolve();
    });
    socket.addEventListener("close", () => {
      if (!stopping && (stream || context)) cleanup("连接已断开");
    });
    socket.addEventListener("error", () => {
      const error = new Error("无法连接本地语音服务。请确认服务仍在运行。");
      setError(error.message);
      reject(error);
    });
  });
}

async function startListening() {
  setError();
  resetMetrics();
  setConnection("请求麦克风权限");
  setVoiceState("listening", "等待麦克风");
  elements.inputMode.textContent = demoMode
    ? "Mock 麦克风输入 · 仅验证交互链路，不代表真实识别效果"
    : "麦克风模式 · 不保存原始音频";
  elements.start.disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    context = new AudioContext();
    await context.audioWorklet.addModule("/assets/audio-worklet.js");
    await context.resume();
    const source = context.createMediaStreamSource(stream);
    capture = new AudioWorkletNode(context, "pcm-capture");
    mute = context.createGain();
    mute.gain.value = 0;
    capture.port.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) consumePcm(event.data);
      else if (event.data?.type === "stopped" && socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
    };
    source.connect(capture);
    await connectSession(context.sampleRate);
  } catch (error) {
    cleanup("未连接");
    setError(error instanceof Error ? error.message : "无法启动麦克风");
  }
}

function monoSamples(audioBuffer) {
  const output = new Float32Array(audioBuffer.length);
  for (let channel = 0; channel < audioBuffer.numberOfChannels; channel += 1) {
    const source = audioBuffer.getChannelData(channel);
    for (let index = 0; index < source.length; index += 1) output[index] += source[index] / audioBuffer.numberOfChannels;
  }
  return output;
}

async function pumpAudio(samples, sampleRate, generation) {
  const frameLength = Math.max(1, Math.round(sampleRate * 0.032));
  const silenceFrames = Math.ceil(0.8 / 0.032);
  for (let offset = 0; offset < samples.length + frameLength * silenceFrames; offset += frameLength) {
    if (generation !== inputGeneration || socket?.readyState !== WebSocket.OPEN) {
      audioPumping = false;
      refreshInputControls();
      return;
    }
    const pcm = new Int16Array(frameLength);
    for (let index = 0; index < frameLength; index += 1) {
      const sample = samples[offset + index] || 0;
      pcm[index] = Math.max(-32768, Math.min(32767, Math.round(sample * 32767)));
    }
    consumePcm(pcm.buffer);
    await new Promise((resolve) => window.setTimeout(resolve, 32));
  }
  elements.inputMode.textContent = "测试音频已送入 · 等待本地回答";
  setVoiceState("thinking", "正在理解测试音频");
  audioPumping = false;
  refreshInputControls();
}

async function startAudioTest(file, label) {
  if (audioPumping) {
    setError("上一段测试音频仍在输入，请稍后再试。");
    return;
  }
  setError();
  if (!fileSessionActive) resetMetrics();
  setConnection(fileSessionActive ? "继续输入音频" : "正在读取音频", fileSessionActive);
  setVoiceState("thinking", "准备测试音频");
  elements.inputMode.textContent = `${label} · 仅用于软件回归，不计物理麦克风验收`;
  audioPumping = true;
  refreshInputControls();
  try {
    if (file.size > 20 * 1024 * 1024) throw new Error("请选择 20 MB 以内的音频文件。");
    if (!context || context.state === "closed") context = new AudioContext();
    if (context.state !== "running") await context.resume();
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    if (decoded.duration > 60) throw new Error("请选择 60 秒以内的音频文件。");
    const generation = ++inputGeneration;
    if (socket?.readyState !== WebSocket.OPEN) {
      fileSessionActive = true;
      await connectSession(decoded.sampleRate);
    }
    void pumpAudio(monoSamples(decoded), decoded.sampleRate, generation);
  } catch (error) {
    audioPumping = false;
    if (!socket || socket.readyState !== WebSocket.OPEN) await cleanup("准备就绪");
    else refreshInputControls();
    setError(error instanceof Error ? error.message : "无法读取这段音频");
  }
}

async function playSample() {
  try {
    const response = await fetch("/assets/sample-question.wav");
    if (!response.ok) throw new Error("示例音频暂不可用。");
    const blob = await response.blob();
    await startAudioTest(new File([blob], "sample-question.wav", { type: "audio/wav" }), "内置示例问题");
  } catch (error) {
    setError(error instanceof Error ? error.message : "示例音频暂不可用。");
  }
}

function stopListening() {
  if (!socket || stopping) return;
  stopping = true;
  elements.stop.disabled = true;
  setConnection("正在收尾");
  if (capture) capture.port.postMessage({ type: "stop" });
  else if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
}

async function cleanup(label) {
  inputGeneration += 1;
  cancelAllPlayback();
  stream?.getTracks().forEach((track) => track.stop());
  capture?.disconnect();
  if (context && context.state !== "closed") await context.close();
  stream = undefined;
  context = undefined;
  capture = undefined;
  mute = undefined;
  socket = undefined;
  stopping = false;
  fileSessionActive = false;
  audioPumping = false;
  setConnection(label);
  setVoiceState("idle", "安静等待");
  refreshInputControls();
}

elements.start.addEventListener("click", startListening);
elements.sample.addEventListener("click", playSample);
elements.audioInput.addEventListener("change", () => {
  const file = elements.audioInput.files?.[0];
  if (file) void startAudioTest(file, `音频测试 · ${file.name}`);
  elements.audioInput.value = "";
});
elements.stop.addEventListener("click", stopListening);
elements.clear.addEventListener("click", () => {
  elements.events.innerHTML = '<li class="empty-event">开始对话后，事件会出现在这里。</li>';
});
window.addEventListener("beforeunload", () => {
  cancelAllPlayback();
  stream?.getTracks().forEach((track) => track.stop());
});

// Expose deterministic protocol handler for headless/visual verification.
window.__ovaHandleServerMessage = handleServerMessage;
requestAnimationFrame(drawWaveform);
