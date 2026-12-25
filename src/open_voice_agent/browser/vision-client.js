/**
 * Adaptive screen-vision frame sampler and screen-highlight controller.
 * Opt-in, in-memory only (zero disk writes), with 16x16 luma-diff deduplication.
 */

const MAX_FRAME_DIM = 1280;
const JPEG_QUALITY = 0.82;
const LUMA_DIFF_THRESHOLD = 4.0;

function computeThumbLuma(video, thumbCtx) {
  if (!thumbCtx) return null;
  thumbCtx.drawImage(video, 0, 0, 16, 16);
  const pixels = thumbCtx.getImageData(0, 0, 16, 16).data;
  const luma = new Uint8Array(256);
  for (let i = 0; i < 256; i += 1) {
    const o = i * 4;
    luma[i] = Math.round(pixels[o] * 0.299 + pixels[o + 1] * 0.587 + pixels[o + 2] * 0.114);
  }
  return luma;
}

function lumaMeanDiff(prev, next) {
  if (!prev || !next || prev.length !== next.length) return 255;
  let total = 0;
  for (let i = 0; i < next.length; i += 1) total += Math.abs(prev[i] - next[i]);
  return total / next.length;
}

function lumaSignature(luma) {
  let out = "";
  for (let i = 0; i < 16; i += 1) {
    let sum = 0;
    for (let j = 0; j < 16; j += 1) sum += luma[i * 16 + j];
    out += (Math.round(sum / 16) >> 4).toString(16);
  }
  return out;
}

export function createVisionClient({ elements, sendJson, isConnected, setError, appendSafeEvent }) {
  let screenStream;
  let visionTimer;
  let prevLuma;
  let sentCount = 0;
  let skippedCount = 0;
  let attachedToLlm = false;
  let highlightTimer;

  const frameCanvas = document.createElement("canvas");
  const frameCtx = frameCanvas.getContext("2d");
  const thumbCanvas = document.createElement("canvas");
  thumbCanvas.width = 16;
  thumbCanvas.height = 16;
  const thumbCtx = thumbCanvas.getContext("2d", { willReadFrequently: true });

  function updateUi({ active, statsText, pillText }) {
    if (elements.visionBar) elements.visionBar.hidden = !active;
    if (elements.screenShare) {
      const label = active ? "停止共享" : "共享屏幕";
      elements.screenShare.setAttribute("aria-pressed", active ? "true" : "false");
      elements.screenShare.setAttribute("aria-label", label);
      const labelEl = elements.screenShare.querySelector(".btn-text");
      if (labelEl) labelEl.textContent = label;
      else elements.screenShare.textContent = label;
    }
    if (elements.visionStats && statsText) elements.visionStats.textContent = statsText;
    if (elements.visionStatus && pillText) {
      elements.visionStatus.textContent = pillText;
      elements.visionStatus.classList.toggle("enabled", active);
    }
  }

  function scheduleNextTick() {
    if (visionTimer) window.clearTimeout(visionTimer);
    if (!screenStream) return;
    const voiceState = document.body.dataset.voiceState;
    const intervalMs = voiceState === "listening" || voiceState === "thinking" ? 1000 : 3000;
    visionTimer = window.setTimeout(() => {
      captureNow(false);
      scheduleNextTick();
    }, intervalMs);
  }

  function captureNow(force = false) {
    const video = elements.visionVideo;
    if (!screenStream || !video || !frameCtx || video.readyState < 2 || !video.videoWidth) return;
    const luma = computeThumbLuma(video, thumbCtx);
    const diff = lumaMeanDiff(prevLuma, luma);
    if (!force && prevLuma && diff < LUMA_DIFF_THRESHOLD) {
      skippedCount += 1;
      updateUi({
        active: true,
        statsText: `画面未变已跳过 · 已发 ${sentCount} 帧 / 省 ${skippedCount} 帧`,
      });
      return;
    }
    const scale = Math.min(1, MAX_FRAME_DIM / Math.max(video.videoWidth, video.videoHeight));
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));
    frameCanvas.width = width;
    frameCanvas.height = height;
    frameCtx.drawImage(video, 0, 0, width, height);
    const base64 = frameCanvas.toDataURL("image/jpeg", JPEG_QUALITY).split(",")[1] || "";
    if (!base64) return;
    prevLuma = luma;

    if (isConnected()) {
      sendJson({
        type: "video_frame",
        mime_type: "image/jpeg",
        data: base64,
        captured_at_ms: Date.now(),
        source: "screen",
        width,
        height,
        signature: luma ? lumaSignature(luma) : "",
      });
      sentCount += 1;
      const kb = Math.round((base64.length * 3) / 4 / 1024);
      const modeTag = attachedToLlm ? "随提问送入 LLM" : "已缓存等待视觉 LLM";
      updateUi({
        active: true,
        statsText: `${width}×${height} · ~${kb}KB · 已发 ${sentCount} / 省 ${skippedCount} 帧 · ${modeTag}`,
        pillText: `屏幕共享 · ${sentCount} 帧`,
      });
    } else {
      updateUi({
        active: true,
        statsText: "预览已就绪 · 开始对话或用示例音频后自动传帧",
        pillText: "屏幕预览就绪",
      });
    }
  }

  async function start() {
    if (!navigator.mediaDevices?.getDisplayMedia) {
      setError("当前浏览器不支持屏幕共享（getDisplayMedia）。");
      return;
    }
    setError();
    try {
      screenStream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 1, max: 2 } },
        audio: false,
      });
      prevLuma = undefined;
      sentCount = 0;
      skippedCount = 0;
      const [track] = screenStream.getVideoTracks();
      track?.addEventListener("ended", () => stop({ notify: true }));
      if (elements.visionVideo) {
        elements.visionVideo.srcObject = screenStream;
        await elements.visionVideo.play().catch(() => {});
      }
      updateUi({
        active: true,
        statsText: "等待首帧采样（说话 1fps / 静默 0.33fps，静止自动跳过）",
        pillText: "屏幕共享中",
      });
      window.setTimeout(() => {
        captureNow(true);
        scheduleNextTick();
      }, 250);
      if (elements.liveAssistant) elements.liveAssistant.textContent = "看到啦，只放在内存里看，不会保存哦。";
      appendSafeEvent("event-start", "VISION", "已开启屏幕共享", "仅内存环形缓存，不落盘");
    } catch (error) {
      screenStream = undefined;
      if (error && error.name !== "NotAllowedError") {
        setError(error instanceof Error ? error.message : "无法开启屏幕共享");
      }
    }
  }

  function stop({ notify = true } = {}) {
    if (visionTimer) window.clearTimeout(visionTimer);
    visionTimer = undefined;
    const hadStream = Boolean(screenStream);
    screenStream?.getTracks().forEach((track) => track.stop());
    screenStream = undefined;
    prevLuma = undefined;
    if (elements.visionVideo) elements.visionVideo.srcObject = null;
    if (notify && hadStream && isConnected()) sendJson({ type: "clear_vision" });
    updateUi({ active: false, statsText: "", pillText: "视觉待机" });
    if (hadStream) {
      if (elements.liveAssistant) elements.liveAssistant.textContent = "好，不看屏幕了，缓存已清空。";
      appendSafeEvent("event-backchannel", "VISION", "已停止屏幕共享", "服务端缓存帧已清空");
    }
    return hadStream;
  }

  function toggle() {
    if (screenStream) stop({ notify: true });
    else void start();
  }

  function sendDetail(detail) {
    if (isConnected()) sendJson({ type: "set_vision_detail", detail });
  }

  function showHighlight(xNorm, yNorm, label) {
    const ring = elements.visionHighlightRing;
    if (ring) {
      ring.style.left = `${Math.max(0, Math.min(100, Number(xNorm) / 10))}%`;
      ring.style.top = `${Math.max(0, Math.min(100, Number(yNorm) / 10))}%`;
      ring.title = label || "";
      ring.hidden = false;
      if (highlightTimer) window.clearTimeout(highlightTimer);
      highlightTimer = window.setTimeout(() => { ring.hidden = true; }, 6000);
    }
    if (elements.liveAssistant && label) {
      elements.liveAssistant.textContent = `在这儿呢，帮你圈出「${label}」啦。`;
    }
    appendSafeEvent("event-start", "GUIDE", label ? `已定位：${label}` : "已定位屏幕目标", `(${xNorm}, ${yNorm})`);
  }

  function handleStatus(message) {
    attachedToLlm = Boolean(message.attached_to_llm);
    if (elements.visionStatus) {
      elements.visionStatus.textContent = message.sharing ? `屏幕共享 · ${message.buffered_frames} 帧缓存` : "视觉待机";
      elements.visionStatus.classList.toggle("enabled", Boolean(message.sharing));
    }
    if (elements.visionBar && message.sharing) {
      const kb = Math.round((Number(message.last_frame_bytes) || 0) / 1024);
      const modeTag = attachedToLlm ? "随提问送入 LLM" : "已缓存等待视觉 LLM";
      elements.visionBar.hidden = false;
      if (elements.visionStats) {
        elements.visionStats.textContent = `缓存 ${message.buffered_frames} 帧 · ~${kb}KB · 已收 ${message.accepted_frames} / 去重 ${message.deduped_frames} · ${modeTag}`;
      }
    }
  }

  return {
    isSharing: () => Boolean(screenStream),
    captureNow,
    toggle,
    stop,
    sendDetail,
    showHighlight,
    handleStatus,
  };
}
