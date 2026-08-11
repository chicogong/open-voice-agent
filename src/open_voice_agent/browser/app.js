const elements = {
  start: document.querySelector("#startButton"),
  stop: document.querySelector("#stopButton"),
  clear: document.querySelector("#clearButton"),
  connection: document.querySelector(".connection"),
  connectionStatus: document.querySelector("#connectionStatus"),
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
  errors: document.querySelector("#errorMessage"),
  events: document.querySelector("#eventList"),
  canvas: document.querySelector("#waveform"),
};

const BROWSER_PROTOCOL_VERSION = 1;

let stream;
let context;
let capture;
let mute;
let socket;
let stopping = false;
let waveform = new Float32Array(512);
const playbackSources = new Map();
const playbackNextTime = new Map();
const playbackStartTimers = new Map();

function setConnection(label, live = false) {
  elements.connectionStatus.textContent = label;
  elements.connection.classList.toggle("live", live);
}

function setError(message = "") {
  elements.errors.textContent = message;
}

function resetMetrics() {
  elements.probability.textContent = "0.000";
  elements.duration.textContent = "0.00 s";
  elements.vadState.textContent = "idle";
  elements.energy.textContent = "— dBFS";
}

function drawWaveform() {
  const canvas = elements.canvas;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.floor(canvas.clientWidth * ratio);
  const height = Math.floor(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const drawing = canvas.getContext("2d");
  drawing.clearRect(0, 0, width, height);
  drawing.strokeStyle = "#e84836";
  drawing.lineWidth = 1.5 * ratio;
  drawing.beginPath();
  for (let index = 0; index < waveform.length; index += 1) {
    const x = (index / (waveform.length - 1)) * width;
    const y = height / 2 - waveform[index] * height * 0.42;
    if (index === 0) drawing.moveTo(x, y);
    else drawing.lineTo(x, y);
  }
  drawing.stroke();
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
    elements.start.disabled = true;
    elements.stop.disabled = false;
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
    capture.connect(mute).connect(context.destination);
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
      elements.liveTranscript.textContent = "请继续说话…";
    } else {
      elements.liveTranscript.textContent = message.text;
    }
  } else if (message.type === "assistant") {
    elements.llmStatus.textContent = message.is_final ? "回答完成" : message.text ? "正在回答" : "正在思考";
    elements.liveAssistant.textContent = message.text || "正在生成第一段文字…";
    if (message.is_final) {
      const paragraph = document.createElement("p");
      const timestamp = document.createElement("small");
      timestamp.textContent = `TURN ${message.turn_id}`;
      paragraph.append(timestamp, document.createTextNode(message.text || "（模型未返回文字）"));
      elements.assistantList.prepend(paragraph);
      elements.liveAssistant.textContent = "等待下一句话…";
    }
  } else if (message.type === "assistant_cancelled") {
    cancelPlayback(message.turn_id);
    elements.llmStatus.textContent = "已被新语音打断";
    if (elements.ttsStatus.classList.contains("enabled")) elements.ttsStatus.textContent = "播放已打断";
    elements.liveAssistant.textContent = "已停止上一轮回答，正在听你说…";
  } else if (message.type === "audio_frame") {
    scheduleAudio(message);
  } else if (message.type === "playback_state") {
    elements.sentAudio.textContent = `${(message.sent_ms / 1000).toFixed(2)} s`;
    elements.playedAudio.textContent = `${(message.played_ms / 1000).toFixed(2)} s`;
    elements.playedText.textContent = message.played_text || "—";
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
    elements.playbackLatency.textContent = format(duration.playback_start_ms);
  } else if (message.type === "stopped") {
    elements.duration.textContent = `${(message.audio_duration_ms / 1000).toFixed(2)} s`;
    cleanup("已停止");
  } else if (message.type === "error") {
    setError(message.message);
    if (message.stage === "llm") elements.llmStatus.textContent = "LLM 错误";
  }
}

async function startListening() {
  setError();
  resetMetrics();
  setConnection("请求麦克风权限");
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
      else if (event.data?.type === "stopped" && socket?.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: "stop" }));
      }
    };
    source.connect(capture);

    const protocol = location.protocol === "https:" ? "wss" : "ws";
    socket = new WebSocket(`${protocol}://${location.host}/ws/vad`);
    socket.addEventListener("open", () => {
      socket.send(JSON.stringify({
        type: "hello",
        protocol_version: BROWSER_PROTOCOL_VERSION,
        sample_rate: context.sampleRate,
        channels: 1,
        sample_width: 2,
      }));
    });
    socket.addEventListener("message", (event) => handleServerMessage(JSON.parse(event.data)));
    socket.addEventListener("close", () => {
      if (!stopping && stream) cleanup("连接已断开");
    });
    socket.addEventListener("error", () => setError("无法连接本地语音服务。请确认服务仍在运行。"));
  } catch (error) {
    cleanup("未连接");
    setError(error instanceof Error ? error.message : "无法启动麦克风");
  }
}

function stopListening() {
  if (!capture || stopping) return;
  stopping = true;
  elements.stop.disabled = true;
  setConnection("正在收尾");
  capture.port.postMessage({ type: "stop" });
}

async function cleanup(label) {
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
  setConnection(label);
  elements.start.disabled = false;
  elements.stop.disabled = true;
}

elements.start.addEventListener("click", startListening);
elements.stop.addEventListener("click", stopListening);
elements.clear.addEventListener("click", () => {
  elements.events.innerHTML = '<li class="empty-event">监听开始后，VAD 事件会出现在这里。</li>';
});
window.addEventListener("beforeunload", () => {
  cancelAllPlayback();
  stream?.getTracks().forEach((track) => track.stop());
});
requestAnimationFrame(drawWaveform);
