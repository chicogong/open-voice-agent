/**
 * Browser audio capture module (native ES module, zero build step).
 * Encapsulates microphone AudioWorklet capture and local WAV/audio file
 * injection (mono downmix + 32 ms Int16 PCM streaming with generation guards).
 */

function monoSamples(audioBuffer) {
  const output = new Float32Array(audioBuffer.length);
  const channels = audioBuffer.numberOfChannels;
  for (let channel = 0; channel < channels; channel += 1) {
    const source = audioBuffer.getChannelData(channel);
    for (let index = 0; index < source.length; index += 1) {
      output[index] += source[index] / channels;
    }
  }
  return output;
}

export function createAudioCapture({
  elements,
  onPcm,
  onWorkletStopped,
  isSocketOpen,
  connectSession,
  isDemoMode,
  resetMetrics,
  refreshInputControls,
  setConnection,
  setVoiceState,
  setError,
  cleanup,
}) {
  let stream;
  let context;
  let capture;
  let mute;
  let inputGeneration = 0;
  let fileSessionActive = false;
  let audioPumping = false;

  async function startMic() {
    setError();
    resetMetrics();
    setConnection("请求麦克风权限");
    setVoiceState("listening", "等待麦克风");
    elements.inputMode.textContent = isDemoMode()
      ? "Mock 麦克风输入 · 仅验证交互链路，不代表真实识别效果"
      : "麦克风模式 · 不保存原始音频";
    elements.start.disabled = true;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      context = new AudioContext();
      await context.audioWorklet.addModule("/assets/audio-worklet.js");
      await context.resume();
      const source = context.createMediaStreamSource(stream);
      capture = new AudioWorkletNode(context, "pcm-capture");
      mute = context.createGain();
      mute.gain.value = 0;
      capture.port.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) onPcm(event.data);
        else if (event.data?.type === "stopped") onWorkletStopped();
      };
      source.connect(capture);
      await connectSession(context.sampleRate);
    } catch (error) {
      await cleanup("未连接");
      setError(error instanceof Error ? error.message : "无法启动麦克风");
    }
  }

  function activateMicGraph() {
    if (capture && mute && context) {
      capture.connect(mute).connect(context.destination);
    }
  }

  async function pumpAudio(samples, sampleRate, generation) {
    const frameLength = Math.max(1, Math.round(sampleRate * 0.032));
    const silenceFrames = Math.ceil(0.8 / 0.032);
    for (let offset = 0; offset < samples.length + frameLength * silenceFrames; offset += frameLength) {
      if (generation !== inputGeneration || !isSocketOpen()) {
        audioPumping = false;
        refreshInputControls();
        return;
      }
      const pcm = new Int16Array(frameLength);
      for (let index = 0; index < frameLength; index += 1) {
        const sample = samples[offset + index] || 0;
        pcm[index] = Math.max(-32768, Math.min(32767, Math.round(sample * 32767)));
      }
      onPcm(pcm.buffer);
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
    elements.inputMode.textContent = `${label} · 真实 4 模型推理验证`;
    audioPumping = true;
    refreshInputControls();
    try {
      if (file.size > 20 * 1024 * 1024) throw new Error("请选择 20 MB 以内的音频文件。");
      if (!context || context.state === "closed") context = new AudioContext();
      if (context.state !== "running") await context.resume();
      const decoded = await context.decodeAudioData(await file.arrayBuffer());
      if (decoded.duration > 60) throw new Error("请选择 60 秒以内的音频文件。");
      const generation = ++inputGeneration;
      if (!isSocketOpen()) {
        fileSessionActive = true;
        await connectSession(decoded.sampleRate);
      }
      void pumpAudio(monoSamples(decoded), decoded.sampleRate, generation);
    } catch (error) {
      audioPumping = false;
      if (!isSocketOpen()) await cleanup("准备就绪");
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

  function requestWorkletStop() {
    if (!capture) return false;
    capture.port.postMessage({ type: "stop" });
    return true;
  }

  function stopTracksSync() {
    stream?.getTracks().forEach((track) => track.stop());
  }

  async function stopAll() {
    inputGeneration += 1;
    stopTracksSync();
    capture?.disconnect();
    if (context && context.state !== "closed") await context.close();
    stream = undefined;
    context = undefined;
    capture = undefined;
    mute = undefined;
    fileSessionActive = false;
    audioPumping = false;
  }

  return {
    startMic,
    activateMicGraph,
    startAudioTest,
    playSample,
    requestWorkletStop,
    stopTracksSync,
    stopAll,
    isMicActive: () => Boolean(stream),
    getContext: () => context,
    ensureContext: async () => {
      if (!context || context.state === "closed") context = new AudioContext();
      if (context.state !== "running") await context.resume().catch(() => {});
      return context;
    },
    hasActiveContext: () => Boolean(stream || context),
    isFileSessionActive: () => fileSessionActive,
    setFileSessionActive: (value) => {
      fileSessionActive = Boolean(value);
    },
    isPumping: () => audioPumping,
    getOutputLatencyMs: () => (
      context && Number.isFinite(context.outputLatency) && context.outputLatency > 0
        ? context.outputLatency * 1000
        : 0
    ),
  };
}
