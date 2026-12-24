const elements = {
  start: document.querySelector("#startButton"),
  sample: document.querySelector("#sampleButton"),
  audioInput: document.querySelector("#audioInput"),
  screenShare: document.querySelector("#screenShareButton"),
  visionBar: document.querySelector("#visionBar"),
  visionVideo: document.querySelector("#visionVideo"),
  visionHighlightRing: document.querySelector("#visionHighlightRing"),
  visionDetailSelect: document.querySelector("#visionDetailSelect"),
  visionStats: document.querySelector("#visionStats"),
  visionStop: document.querySelector("#visionStopButton"),
  textTurnForm: document.querySelector("#textTurnForm"),
  textTurnInput: document.querySelector("#textTurnInput"),
  quickPromptChips: document.querySelectorAll(".quick-prompt-chip"),
  stop: document.querySelector("#stopButton"),
  interrupt: document.querySelector("#interruptButton"),
  clear: document.querySelector("#clearButton"),
  modeConversation: document.querySelector("#modeConversation"),
  modeInterpreter: document.querySelector("#modeInterpreter"),
  langPairWrap: document.querySelector("#langPairWrap"),
  langPairSelect: document.querySelector("#langPairSelect"),
  translationRow: document.querySelector("#translationCaptionRow"),
  translationBadge: document.querySelector("#translationBadge"),
  liveTranslation: document.querySelector("#liveTranslation"),
  vadProfileBadge: document.querySelector("#vadProfileBadge"),
  noiseFloor: document.querySelector("#noiseFloor"),
  connection: document.querySelector(".connection"),
  connectionStatus: document.querySelector("#connectionStatus"),
  stateKicker: document.querySelector("#stateKicker"),
  conversationTitle: document.querySelector("#conversationTitle"),
  instruction: document.querySelector("#instruction"),
  agentName: document.querySelector("#agentName"),
  agentTagline: document.querySelector("#agentTagline"),
  agentCaptionLabel: document.querySelector("#agentCaptionLabel"),
  assistantTitle: document.querySelector("#assistantTitle"),
  personaBar: document.querySelector("#personaBar"),
  activePersonaMetric: document.querySelector("#activePersonaMetric"),
  conversationHistory: document.querySelector("#conversationHistory"),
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
  knowledgeStatus: document.querySelector("#knowledgeStatus"),
  memoryStatus: document.querySelector("#memoryStatus"),
  mcpStatus: document.querySelector("#mcpStatus"),
  visionStatus: document.querySelector("#visionStatus"),
  toolActivity: document.querySelector("#toolActivity"),
  toolActivityTitle: document.querySelector("#toolActivityTitle"),
  toolActivityState: document.querySelector("#toolActivityState"),
  toolActivityDetail: document.querySelector("#toolActivityDetail"),
  toolFiller: document.querySelector("#toolFiller"),
  liveAssistant: document.querySelector("#liveAssistant"),
  assistantList: document.querySelector("#assistantList"),
  sentAudio: document.querySelector("#sentAudio"),
  playedAudio: document.querySelector("#playedAudio"),
  playedText: document.querySelector("#playedText"),
  asrLatency: document.querySelector("#asrLatency"),
  llmLatency: document.querySelector("#llmLatency"),
  sentenceLatency: document.querySelector("#sentenceLatency"),
  ttsLatency: document.querySelector("#ttsLatency"),
  playbackLatency: document.querySelector("#playbackLatency"),
  latencyTotal: document.querySelector("#latencyTotal"),
  outputLatency: document.querySelector("#outputLatency"),
  sessionPercentiles: document.querySelector("#sessionPercentiles"),
  turnCountMetric: document.querySelector("#turnCountMetric"),
  uiSwitches: document.querySelectorAll(".ui-switch"),
  segAsr: document.querySelector("#segAsr"),
  segLlm: document.querySelector("#segLlm"),
  segSentence: document.querySelector("#segSentence"),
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

const FALLBACK_PERSONAS = [
  {
    id: "nova",
    name: "小O",
    role: "看得见 · 听得着助理",
    tagline: "看得见屏幕 · 听得懂打断",
    greeting: "你好，我是小O。说句话，或者把屏幕共享给我看看吧。",
    farewell: "好，先歇会儿，随时再叫小O。",
    sample_hint: "默认主助理 · 看得见屏幕、听得懂打断、会画圈指路",
    tts_speaker: 30,
    tts_speed: 1.0,
    language: "zh",
  },
  {
    id: "interviewer",
    name: "林工",
    role: "技术面试官",
    tagline: "系统设计与高并发语音工程深挖",
    greeting: "你好，我是林工。今天聊聊低延迟系统设计，你先用一两句话自我介绍一下吧。",
    sample_hint: "模拟资深 Staff Engineer 语音追问，测试真实打断与追问节奏。",
    tts_speaker: 35,
    tts_speed: 1.02,
    language: "zh",
  },
  {
    id: "coach",
    name: "Alex",
    role: "英语口语陪练",
    tagline: "自然美式口语对话与地道表达点拨",
    greeting: "Hey! I'm Alex, your speaking partner. What's on your mind today?",
    sample_hint: "全英文实时对话，适合 B1/B2 开发者口语练习与表达纠偏。",
    tts_speaker: 0,
    tts_speed: 0.98,
    language: "en",
  },
  {
    id: "product",
    name: "苏总监",
    role: "产品拆解顾问",
    tagline: "直击核心假设的产品与商业化对练",
    greeting: "你好，我是苏总监。把你正在做的产品或想法说出来，我帮你拆解最关键的风险。",
    sample_hint: "产品架构师视角，快速反问核心场景、壁垒与落地路径。",
    tts_speaker: 31,
    tts_speed: 1.02,
    language: "zh",
  },
  {
    id: "support",
    name: "小安",
    role: "售后安抚专家",
    tagline: "高共情、可随时打断的智能客服场景",
    greeting: "您好，这里是小安，请问有什么我可以立刻帮您处理的？",
    sample_hint: "模拟高情绪客服场景，重点验证 Smart Turn 附和过滤与随时插话。",
    tts_speaker: 32,
    tts_speed: 0.96,
    language: "zh",
  },
  {
    id: "interpreter",
    name: "译者",
    role: "双语同声传译",
    tagline: "预翻译字幕 + 稳定前缀低延迟播报",
    greeting: "同声传译已就绪。直接开始说话，我会实时预译并保留数字与术语。",
    sample_hint: "自动切换同声传译模式，验证预翻译、数字准确度与中英互译。",
    tts_speaker: 30,
    tts_speed: 1.0,
    language: "zh",
    default_mode: "interpreter",
    vad_profile: "fast",
  },
  {
    id: "concierge",
    name: "小途",
    role: "出行与工具助手",
    tagline: "MCP 工具调用与慢工具垫话体验",
    greeting: "你好，我是小途。查天气、查路线或调用工具都可以直接告诉我。",
    sample_hint: "参考 TRTC-AI 地图/工具场景，演示自动工具调用与慢工具垫话。",
    tts_speaker: 33,
    tts_speed: 1.02,
    language: "zh",
    vad_profile: "fast",
  },
  {
    id: "briefing",
    name: "纪要官",
    role: "会议纪要与记忆",
    tagline: "知识库检索与跨轮记忆沉淀助手",
    greeting: "你好，我是纪要官。你可以边讲边记，随时追问前面的结论和数字。",
    sample_hint: "结合本地 RAG 与长期记忆，重点验证多轮事实保持与金额准确度。",
    tts_speaker: 34,
    tts_speed: 1.0,
    language: "zh",
  },
];

const UI_THEME_KEY = "ova_ui_theme";
const VALID_UI_THEMES = new Set(["companion", "assistant", "studio"]);
const LEGACY_THEME_MAP = { minimal: "assistant", broadcast: "studio" };
const latencyHistory = [];

function resolveUiTheme(theme) {
  const mapped = LEGACY_THEME_MAP[theme] || theme;
  return VALID_UI_THEMES.has(mapped) ? mapped : "companion";
}

function applyUiTheme(theme, { persist = true, manual = false } = {}) {
  const resolved = resolveUiTheme(theme);
  document.body.dataset.uiTheme = resolved;
  elements.uiSwitches?.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.uiTheme === resolved);
  });
  window.__ovaStage?.setTheme(resolved, { manual });
  if (persist) {
    try { localStorage.setItem(UI_THEME_KEY, resolved); } catch (_) { /* ignore */ }
  }
}

function initUiTheme() {
  const paramTheme = new URLSearchParams(location.search).get("ui");
  let saved = null;
  try { saved = localStorage.getItem(UI_THEME_KEY); } catch (_) { /* ignore */ }
  applyUiTheme(paramTheme || saved || "companion", { persist: Boolean(paramTheme), manual: Boolean(paramTheme) });
  elements.uiSwitches?.forEach((btn) => {
    btn.addEventListener("click", () => applyUiTheme(btn.dataset.uiTheme || "companion", { persist: true, manual: true }));
  });
}

function computePercentile(values, q) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.max(0, Math.ceil(q * sorted.length) - 1);
  return sorted[idx];
}

let personas = [...FALLBACK_PERSONAS];
let activePersona = personas[0];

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
let turnLlmFinal = true;
let turnHasAudio = false;
let playbackFinishTimer = null;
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
  wait: "话权观测",
  commit: "语义完句",
  none: "安静观测",
};

const activeToolCalls = new Map();

function clipText(value, maxLen = 140) {
  const str = String(value ?? "");
  return str.length > maxLen ? `${str.slice(0, maxLen)}…` : str;
}

let activeMode = "conversation";
let sourceLang = "zh-CN";
let targetLang = "en-US";

// Adaptive screen-vision frame sampler (opt-in, in-memory only, zero disk writes).
let screenStream;
let visionTimer;
let visionPrevLuma;
let visionSentCount = 0;
let visionSkippedCount = 0;
let visionAttachedToLlm = false;
const visionCanvas = document.createElement("canvas");
const visionCtx = visionCanvas.getContext("2d");
const visionThumbCanvas = document.createElement("canvas");
visionThumbCanvas.width = 16;
visionThumbCanvas.height = 16;
const visionThumbCtx = visionThumbCanvas.getContext("2d", { willReadFrequently: true });

function updateVisionUi({ active, statsText, pillText }) {
  if (elements.visionBar) elements.visionBar.hidden = !active;
  if (elements.screenShare) {
    const label = active ? "停止共享" : "共享屏幕";
    elements.screenShare.setAttribute("aria-pressed", active ? "true" : "false");
    elements.screenShare.setAttribute("aria-label", label);
    const labelEl = elements.screenShare.querySelector(".btn-text");
    if (labelEl) {
      labelEl.textContent = label;
    } else {
      elements.screenShare.textContent = label;
    }
  }
  if (elements.visionStats && statsText) elements.visionStats.textContent = statsText;
  if (elements.visionStatus && pillText) {
    elements.visionStatus.textContent = pillText;
    elements.visionStatus.classList.toggle("enabled", active);
  }
}

function computeThumbLuma(video) {
  if (!visionThumbCtx) return null;
  visionThumbCtx.drawImage(video, 0, 0, 16, 16);
  const pixels = visionThumbCtx.getImageData(0, 0, 16, 16).data;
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
  // Compact 16-char hex signature for server-side duplicate protection.
  let out = "";
  for (let i = 0; i < 16; i += 1) {
    let sum = 0;
    for (let j = 0; j < 16; j += 1) sum += luma[i * 16 + j];
    out += (Math.round(sum / 16) >> 4).toString(16);
  }
  return out;
}

function scheduleNextVisionTick() {
  if (visionTimer) window.clearTimeout(visionTimer);
  if (!screenStream) return;
  const voiceState = document.body.dataset.voiceState;
  const intervalMs = voiceState === "listening" || voiceState === "thinking" ? 1000 : 3000;
  visionTimer = window.setTimeout(() => {
    captureAndSendVisionFrame(false);
    scheduleNextVisionTick();
  }, intervalMs);
}

function captureAndSendVisionFrame(force = false) {
  const video = elements.visionVideo;
  if (!screenStream || !video || !visionCtx || video.readyState < 2 || !video.videoWidth) return;
  const luma = computeThumbLuma(video);
  const diff = lumaMeanDiff(visionPrevLuma, luma);
  if (!force && visionPrevLuma && diff < 4.0) {
    visionSkippedCount += 1;
    updateVisionUi({
      active: true,
      statsText: `画面未变已跳过 · 已发 ${visionSentCount} 帧 / 省 ${visionSkippedCount} 帧`,
    });
    return;
  }
  const maxDim = 1280;
  const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
  const width = Math.max(1, Math.round(video.videoWidth * scale));
  const height = Math.max(1, Math.round(video.videoHeight * scale));
  visionCanvas.width = width;
  visionCanvas.height = height;
  visionCtx.drawImage(video, 0, 0, width, height);
  const dataUrl = visionCanvas.toDataURL("image/jpeg", 0.82);
  const base64 = dataUrl.split(",")[1] || "";
  if (!base64) return;
  visionPrevLuma = luma;
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({
      type: "video_frame",
      mime_type: "image/jpeg",
      data: base64,
      captured_at_ms: Date.now(),
      source: "screen",
      width,
      height,
      signature: luma ? lumaSignature(luma) : "",
    }));
    visionSentCount += 1;
    const kb = Math.round((base64.length * 3) / 4 / 1024);
    const modeTag = visionAttachedToLlm ? "随提问送入 LLM" : "已缓存等待视觉 LLM";
    updateVisionUi({
      active: true,
      statsText: `${width}×${height} · ~${kb}KB · 已发 ${visionSentCount} / 省 ${visionSkippedCount} 帧 · ${modeTag}`,
      pillText: `屏幕共享 · ${visionSentCount} 帧`,
    });
  } else {
    updateVisionUi({
      active: true,
      statsText: "预览已就绪 · 开始对话或用示例音频后自动传帧",
      pillText: "屏幕预览就绪",
    });
  }
}

async function startScreenShare() {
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
    visionPrevLuma = undefined;
    visionSentCount = 0;
    visionSkippedCount = 0;
    const [track] = screenStream.getVideoTracks();
    track?.addEventListener("ended", () => stopScreenShare({ notify: true }));
    if (elements.visionVideo) {
      elements.visionVideo.srcObject = screenStream;
      await elements.visionVideo.play().catch(() => {});
    }
    updateVisionUi({
      active: true,
      statsText: "等待首帧采样（说话 1fps / 静默 0.33fps，静止自动跳过）",
      pillText: "屏幕共享中",
    });
    window.setTimeout(() => {
      captureAndSendVisionFrame(true);
      scheduleNextVisionTick();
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

function stopScreenShare({ notify = true } = {}) {
  if (visionTimer) window.clearTimeout(visionTimer);
  visionTimer = undefined;
  const hadStream = Boolean(screenStream);
  screenStream?.getTracks().forEach((track) => track.stop());
  screenStream = undefined;
  visionPrevLuma = undefined;
  if (elements.visionVideo) elements.visionVideo.srcObject = null;
  if (notify && hadStream && socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "clear_vision" }));
  }
  updateVisionUi({ active: false, statsText: "", pillText: "视觉待机" });
  if (hadStream) {
    if (elements.liveAssistant) elements.liveAssistant.textContent = "好，不看屏幕了，缓存已清空。";
    appendSafeEvent("event-backchannel", "VISION", "已停止屏幕共享", "服务端缓存帧已清空");
  }
}

let screenHighlightTimer;

function timeAwareGreeting(persona) {
  if (!persona || persona.id !== "nova") return persona?.greeting || "我在这里，随时可以开始。";
  const hour = new Date().getHours();
  if (hour >= 5 && hour < 12) return "早上好，我是小O。新的一天，有事随时叫我，或者共享屏幕让我帮你看看。";
  if (hour >= 12 && hour < 18) return "下午好，我是小O。随时在听，说句话或者把画面给我看就行。";
  if (hour >= 18 && hour < 23) return "晚上好，我是小O。今天还顺利吗？有需要随时叫我。";
  return "夜深了，我是小O。早点休息，有急事的话我陪你快速搞定。";
}

function showScreenHighlight(xNorm, yNorm, label) {
  const ring = elements.visionHighlightRing;
  if (ring) {
    const cx = Math.max(0, Math.min(100, Number(xNorm) / 10));
    const cy = Math.max(0, Math.min(100, Number(yNorm) / 10));
    ring.style.left = `${cx}%`;
    ring.style.top = `${cy}%`;
    ring.title = label || "";
    ring.hidden = false;
    if (screenHighlightTimer) window.clearTimeout(screenHighlightTimer);
    screenHighlightTimer = window.setTimeout(() => { ring.hidden = true; }, 6000);
  }
  if (elements.liveAssistant && label) {
    elements.liveAssistant.textContent = `在这儿呢，帮你圈出「${label}」啦。`;
  }
  appendSafeEvent("event-start", "GUIDE", label ? `已定位：${label}` : "已定位屏幕目标", `(${xNorm}, ${yNorm})`);
}

async function sendTextTurn(rawText) {
  const text = String(rawText || "").trim();
  if (!text) return;
  setError();
  try {
    if (!context || context.state === "closed") context = new AudioContext();
    if (context.state !== "running") await context.resume().catch(() => {});
    if (socket?.readyState !== WebSocket.OPEN) {
      fileSessionActive = true;
      await connectSession(16000);
    }
    if (screenStream) captureAndSendVisionFrame(true);
    socket.send(JSON.stringify({ type: "text_turn", text }));
    if (elements.textTurnInput) elements.textTurnInput.value = "";
    setVoiceState("thinking", "正在思考");
  } catch (error) {
    setError(error instanceof Error ? error.message : "发送文字问题失败");
  }
}

function sendVisionDetail(detail) {
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "set_vision_detail", detail }));
  }
}

function toggleScreenShare() {
  if (screenStream) stopScreenShare({ notify: true });
  else void startScreenShare();
}

function applyModeUi(mode, nextSrc, nextDst) {
  activeMode = mode === "interpreter" ? "interpreter" : "conversation";
  if (nextSrc) sourceLang = nextSrc;
  if (nextDst) targetLang = nextDst;
  const isInterp = activeMode === "interpreter";
  document.body.dataset.sessionMode = activeMode;
  elements.modeConversation?.classList.toggle("active", !isInterp);
  elements.modeConversation?.setAttribute("aria-selected", !isInterp ? "true" : "false");
  elements.modeInterpreter?.classList.toggle("active", isInterp);
  elements.modeInterpreter?.setAttribute("aria-selected", isInterp ? "true" : "false");
  if (elements.langPairWrap) elements.langPairWrap.hidden = !isInterp;
  if (elements.translationRow) elements.translationRow.hidden = !isInterp;
  if (elements.langPairSelect) {
    const val = `${sourceLang}|${targetLang}`;
    if (Array.from(elements.langPairSelect.options).some((opt) => opt.value === val)) {
      elements.langPairSelect.value = val;
    }
  }
}

function sendSetMode(mode) {
  if (elements.langPairSelect) {
    const [src, dst] = elements.langPairSelect.value.split("|");
    sourceLang = src || sourceLang;
    targetLang = dst || targetLang;
  }
  applyModeUi(mode, sourceLang, targetLang);
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "set_mode", mode: activeMode, source_lang: sourceLang, target_lang: targetLang }));
  }
  appendSafeEvent("event-start", "MODE", activeMode === "interpreter" ? "已切换同声传译" : "已切换对话模式", activeMode === "interpreter" ? `${sourceLang} → ${targetLang}` : "全双工可打断对话");
}

function sendManualInterrupt() {
  cancelAllPlayback();
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "interrupt" }));
  }
  appendSafeEvent("event-bargein", "MANUAL", "手动打断", "已清空当前播放与生成");
}

function updateCapabilityStatuses({ knowledge, memory, tools, vadProfile, mode, srcLang, dstLang }) {
  if (elements.vadProfileBadge && vadProfile) {
    elements.vadProfileBadge.textContent = `VAD · ${vadProfile}`;
    elements.vadProfileBadge.classList.toggle("enabled", vadProfile !== "responsive");
  }
  if (mode) applyModeUi(mode, srcLang, dstLang);
  if (elements.knowledgeStatus && typeof knowledge === "boolean") {
    elements.knowledgeStatus.textContent = knowledge ? "RAG 已启用" : "RAG 未启用";
    elements.knowledgeStatus.classList.toggle("enabled", knowledge);
  }
  if (elements.memoryStatus && typeof memory === "boolean") {
    elements.memoryStatus.textContent = memory ? "记忆已启用" : "记忆未启用";
    elements.memoryStatus.classList.toggle("enabled", memory);
  }
  if (elements.mcpStatus && Array.isArray(tools)) {
    const count = tools.length;
    elements.mcpStatus.textContent = count > 0 ? `MCP 工具 ${count}` : "MCP 未启用";
    elements.mcpStatus.title = count > 0 ? tools.join(", ") : "";
    elements.mcpStatus.classList.toggle("enabled", count > 0);
  }
}

async function loadHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) return;
    const data = await response.json();
    updateCapabilityStatuses({
      knowledge: Boolean(data.knowledge),
      memory: Boolean(data.memory),
      tools: Array.isArray(data.tools) ? data.tools : [],
      vadProfile: typeof data.vad_profile === "string" ? data.vad_profile : "responsive",
      mode: typeof data.session_mode === "string" ? data.session_mode : undefined,
      srcLang: typeof data.source_lang === "string" ? data.source_lang : undefined,
      dstLang: typeof data.target_lang === "string" ? data.target_lang : undefined,
    });
  } catch (_) {
    // Non-fatal; ready message will also update capability pills.
  }
}

function appendSafeEvent(className, timeText, titleText, detailText) {
  elements.events.querySelector(".empty-event")?.remove();
  const item = document.createElement("li");
  item.className = className;
  const timeEl = document.createElement("time");
  timeEl.textContent = timeText;
  const strongEl = document.createElement("strong");
  strongEl.textContent = titleText;
  const spanEl = document.createElement("span");
  spanEl.textContent = detailText;
  item.append(timeEl, strongEl, spanEl);
  elements.events.prepend(item);
}

function setToolCard({ state, title, detail, filler = "" }) {
  if (!elements.toolActivity) return;
  elements.toolActivity.hidden = false;
  elements.toolActivity.classList.toggle("is-running", state === "running");
  elements.toolActivity.classList.toggle("is-error", state === "error");
  elements.toolActivity.classList.toggle("is-done", state === "done");
  if (elements.toolActivityTitle) elements.toolActivityTitle.textContent = title;
  if (elements.toolActivityState) {
    elements.toolActivityState.textContent =
      state === "running" ? "调用中" : state === "error" ? "失败" : state === "cancelled" ? "已取消" : "已完成";
  }
  if (elements.toolActivityDetail) elements.toolActivityDetail.textContent = detail;
  if (elements.toolFiller) {
    elements.toolFiller.hidden = !filler;
    elements.toolFiller.textContent = filler ? `垫话：${filler}` : "";
  }
}

function setConnection(label, live = false) {
  elements.connectionStatus.textContent = label;
  elements.connection.classList.toggle("live", live);
}

function setVoiceState(state, label) {
  document.body.dataset.voiceState = state;
  window.__ovaStage?.setVoiceState(state, label);
  elements.stateKicker.textContent = label;
}

function setError(message = "") {
  elements.errors.textContent = message;
}

function updatePersonaUi(persona, { resetGreeting = true } = {}) {
  activePersona = persona;
  const connected = socket?.readyState === WebSocket.OPEN;
  if (elements.agentName) elements.agentName.textContent = persona.name;
  if (elements.agentTagline) elements.agentTagline.textContent = persona.tagline;
  if (elements.agentCaptionLabel) elements.agentCaptionLabel.textContent = persona.name;
  if (elements.assistantTitle) elements.assistantTitle.textContent = `${persona.name} 回答`;
  if (elements.conversationTitle) {
    elements.conversationTitle.textContent = connected
      ? `正在和 ${persona.name} 对话`
      : `和 ${persona.name} 开始对话`;
  }
  if (elements.instruction && persona.sample_hint) {
    elements.instruction.textContent = persona.sample_hint;
  }
  if (elements.activePersonaMetric) {
    elements.activePersonaMetric.textContent = `${persona.name} · ${persona.language || "zh"}`;
  }
  if (resetGreeting && elements.liveAssistant) {
    elements.liveAssistant.textContent = persona.greeting;
  }
  if (elements.personaBar) {
    elements.personaBar.querySelectorAll(".persona-chip").forEach((chip) => {
      const selected = chip.dataset.personaId === persona.id;
      chip.classList.toggle("active", selected);
      chip.setAttribute("aria-selected", selected ? "true" : "false");
    });
  }
}

function selectPersona(personaId) {
  const found = personas.find((item) => item.id === personaId);
  if (!found) return;
  updatePersonaUi(found, { resetGreeting: true });
  const suggestedStage = window.__ovaStage?.onPersonaSelected(found.id);
  if (suggestedStage) {
    applyUiTheme(suggestedStage, { persist: false, manual: false });
  }
  if (found.default_mode) {
    sendSetMode(found.default_mode);
  }
  if (found.vad_profile && elements.vadProfileBadge) {
    elements.vadProfileBadge.textContent = `VAD · ${found.vad_profile}`;
  }
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "set_persona", persona: found.id }));
    elements.events.querySelector(".empty-event")?.remove();
    const item = document.createElement("li");
    item.className = "event-start";
    item.innerHTML = `<time>PERSONA</time><strong>已切换人设 · ${found.name}</strong><span>${found.role} · speaker=${found.tts_speaker}</span>`;
    elements.events.prepend(item);
  }
}

function bindPersonaButtons() {
  if (!elements.personaBar) return;
  elements.personaBar.querySelectorAll(".persona-chip").forEach((chip) => {
    chip.addEventListener("click", () => selectPersona(chip.dataset.personaId));
  });
}

async function loadPersonas() {
  try {
    const response = await fetch("/api/personas");
    if (!response.ok) return;
    const payload = await response.json();
    if (!Array.isArray(payload.personas) || payload.personas.length === 0) return;
    personas = payload.personas;
    if (elements.personaBar) {
      elements.personaBar.innerHTML = "";
      personas.forEach((persona) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "persona-chip";
        button.role = "tab";
        button.dataset.personaId = persona.id;
        button.innerHTML = `<strong>${persona.name}</strong><span>${persona.role}</span>`;
        elements.personaBar.append(button);
      });
      bindPersonaButtons();
    }
    const current = personas.find((item) => item.id === activePersona.id) || personas[0];
    updatePersonaUi(current, { resetGreeting: false });
  } catch (_) {
    // Keep inline fallback personas if offline or during unit DOM harnesses.
  }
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
  if (elements.interrupt) elements.interrupt.disabled = !connected || stopping;
}

function clearPlaybackFinishTimer() {
  if (playbackFinishTimer !== null) {
    window.clearTimeout(playbackFinishTimer);
    playbackFinishTimer = null;
  }
}

function markPlaybackCompleted() {
  clearPlaybackFinishTimer();
  elements.ttsStatus.textContent = "播放完成";
  setVoiceState("listening", "继续听你说");
  if (elements.conversationTitle && socket?.readyState === WebSocket.OPEN) {
    elements.conversationTitle.textContent = `正在和 ${activePersona.name} 对话`;
  }
  if (!demoMode && socket?.readyState === WebSocket.OPEN) {
    elements.inputMode.textContent = fileSessionActive
      ? "本轮回答已完成 · 点击“用示例音频测试”继续追问，或点击“结束”关闭会话"
      : "麦克风持续监听中 · 可随时继续提问或打断";
  }
}

function schedulePlaybackCompletionCheck(delayMs = 420) {
  clearPlaybackFinishTimer();
  playbackFinishTimer = window.setTimeout(() => {
    playbackFinishTimer = null;
    if (playbackSources.size === 0 && turnLlmFinal) {
      markPlaybackCompleted();
    }
  }, delayMs);
}

function activeAccentColor() {
  const styles = getComputedStyle(document.documentElement);
  const state = document.body.dataset.voiceState;
  if (state === "speaking") return styles.getPropertyValue("--signal").trim() || "#e5481a";
  if (state === "thinking") return styles.getPropertyValue("--trace-think").trim() || "#fbbf24";
  if (state === "listening") return styles.getPropertyValue("--trace-listen").trim() || "#34d399";
  return styles.getPropertyValue("--trace-idle").trim() || "#e4e4e7";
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
  wavePhase += 0.032;
  const accent = activeAccentColor();
  const midY = height / 2;

  drawing.beginPath();
  for (let index = 0; index < waveform.length; index += 1) {
    const t = index / (waveform.length - 1);
    const x = t * width;
    const sample = energyPeak > 0.003
      ? waveform[index]
      : Math.sin(t * Math.PI * 6 + wavePhase) * Math.sin(t * Math.PI) * 0.045;
    const y = midY - sample * height * 0.44;
    if (index === 0) drawing.moveTo(x, y);
    else drawing.lineTo(x, y);
  }
  drawing.strokeStyle = accent;
  drawing.lineWidth = 1.8 * ratio;
  drawing.lineJoin = "round";
  drawing.shadowColor = accent;
  drawing.shadowBlur = 6 * ratio;
  drawing.stroke();
  drawing.shadowBlur = 0;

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
  if (elements.noiseFloor && Number.isFinite(message.noise_floor_dbfs)) {
    elements.noiseFloor.textContent = `${message.noise_floor_dbfs.toFixed(1)} dBFS`;
  }
  setVoiceState(message.event === "speech_start" ? "listening" : "thinking", message.event === "speech_start" ? "正在听你说" : "正在理解");
}

function cancelPlayback(turnId) {
  clearPlaybackFinishTimer();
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
  turnHasAudio = true;
  clearPlaybackFinishTimer();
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
  setVoiceState("speaking", `${activePersona.name} 正在说`);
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
      if (turnLlmFinal) {
        schedulePlaybackCompletionCheck(420);
      } else {
        elements.ttsStatus.textContent = "正在合成下一句";
      }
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
    if (elements.conversationTitle) {
      elements.conversationTitle.textContent = `正在和 ${activePersona.name} 对话`;
    }
    elements.sampleRate.textContent = `${message.input.sample_rate.toLocaleString()} Hz`;
    if (elements.orbTag) {
      elements.orbTag.textContent = `采集 ${Math.round(message.input.sample_rate / 1000)} kHz → 16 kHz 推理`;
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
    updateCapabilityStatuses({
      knowledge: message.knowledge ? Boolean(message.knowledge.enabled) : undefined,
      memory: message.memory ? Boolean(message.memory.enabled) : undefined,
      tools: Array.isArray(message.tools) ? message.tools : undefined,
      vadProfile: typeof message.vad_profile === "string" ? message.vad_profile : undefined,
      mode: typeof message.mode === "string" ? message.mode : undefined,
    });
    elements.liveAssistant.textContent = message.llm.enabled
      ? timeAwareGreeting(activePersona)
      : "使用 --llm 启动服务后，回答会逐字出现在这里。";
    if (capture && mute) capture.connect(mute).connect(context.destination);
  } else if (message.type === "persona_updated" && message.persona) {
    updatePersonaUi(message.persona, { resetGreeting: true });
  } else if (message.type === "mode_updated") {
    applyModeUi(message.mode, message.source_lang, message.target_lang);
  } else if (message.type === "translation") {
    if (activeMode !== "interpreter") applyModeUi("interpreter", message.source_lang, message.target_lang);
    const isPre = Boolean(message.is_pre_translation);
    const latency = Number.isFinite(message.latency_ms) ? `${Math.round(message.latency_ms)} ms` : "";
    if (elements.liveTranslation) elements.liveTranslation.textContent = message.translated_text || "—";
    if (elements.translationBadge) {
      elements.translationBadge.textContent = isPre ? `预译中 ${latency}`.trim() : `已定稿 ${latency}`.trim();
      elements.translationBadge.classList.toggle("is-pre", isPre);
      elements.translationBadge.classList.toggle("is-final", !isPre);
    }
    appendSafeEvent(
      isPre ? "event-backchannel" : "event-tool",
      `UTT ${message.utterance_id}`,
      isPre ? `预翻译 · ${message.target_lang}` : `定稿译文 · ${message.target_lang}`,
      `${message.translated_text} (${latency || "cache"})`,
    );
  } else if (message.type === "level") {
    elements.probability.textContent = message.probability.toFixed(3);
    elements.duration.textContent = `${(message.audio_duration_ms / 1000).toFixed(2)} s`;
    elements.vadState.textContent = message.state;
    elements.energy.textContent = `${message.energy_dbfs.toFixed(1)} dBFS`;
    window.__ovaStage?.setAudioLevel((message.energy_dbfs + 55) / 45);
  } else if (message.type === "vad_event") {
    addEvent(message);
    if (message.event === "speech_start" && screenStream) captureAndSendVisionFrame(true);
  } else if (message.type === "screen_highlight") {
    showScreenHighlight(message.x, message.y, message.label || "");
  } else if (message.type === "vision_status") {
    visionAttachedToLlm = Boolean(message.attached_to_llm);
    if (elements.visionStatus) {
      elements.visionStatus.textContent = message.sharing
        ? `屏幕共享 · ${message.buffered_frames} 帧缓存`
        : "视觉待机";
      elements.visionStatus.classList.toggle("enabled", Boolean(message.sharing));
    }
    if (elements.visionBar && message.sharing) {
      const kb = Math.round((Number(message.last_frame_bytes) || 0) / 1024);
      const modeTag = visionAttachedToLlm ? "随提问送入 LLM" : "已缓存等待视觉 LLM";
      elements.visionBar.hidden = false;
      if (elements.visionStats) {
        elements.visionStats.textContent = `缓存 ${message.buffered_frames} 帧 · ~${kb}KB · 已收 ${message.accepted_frames} / 去重 ${message.deduped_frames} · ${modeTag}`;
      }
    }
  } else if (message.type === "transcript") {
    if (message.is_final) {
      turnLlmFinal = false;
      turnHasAudio = false;
      clearPlaybackFinishTimer();
      const paragraph = document.createElement("p");
      const timestamp = document.createElement("small");
      timestamp.textContent = `${(message.at_ms / 1000).toFixed(2)}s`;
      paragraph.append(timestamp, document.createTextNode(message.text || "（未识别到文字）"));
      elements.transcriptList.prepend(paragraph);
      elements.liveTranscript.textContent = message.text || "（未识别到文字）";
      if (elements.conversationHistory) elements.conversationHistory.open = true;
      setVoiceState("thinking", "正在理解");
    } else {
      elements.liveTranscript.textContent = message.text;
    }
  } else if (message.type === "assistant") {
    turnLlmFinal = Boolean(message.is_final);
    if (activeToolCalls.size > 0 && message.delta && !message.is_final) {
      const latest = Array.from(activeToolCalls.values()).pop();
      if (latest) {
        setToolCard({
          state: "running",
          title: `正在调用 ${latest.name}`,
          detail: latest.argsSummary,
          filler: clipText(message.delta, 80),
        });
      }
    }
    elements.llmStatus.textContent = message.is_final ? "回答完成" : message.text ? "正在回答" : "正在思考";
    elements.liveAssistant.textContent = message.text || "正在生成第一段文字…";
    if (turnHasAudio || playbackSources.size > 0) {
      setVoiceState("speaking", `${activePersona.name} 正在说`);
    } else {
      setVoiceState(message.text ? "speaking" : "thinking", message.text ? `${activePersona.name} 正在回答` : "正在思考");
    }
    if (message.is_final) {
      const paragraph = document.createElement("p");
      const timestamp = document.createElement("small");
      timestamp.textContent = `TURN ${message.turn_id}`;
      paragraph.append(timestamp, document.createTextNode(message.text || "（模型未返回文字）"));
      elements.assistantList.prepend(paragraph);
      elements.liveAssistant.textContent = message.text || "（模型未返回文字）";
      if (elements.conversationHistory) elements.conversationHistory.open = true;
      if (playbackSources.size === 0) {
        if (elements.ttsStatus.classList.contains("enabled")) {
          if (turnHasAudio || !message.text) {
            schedulePlaybackCompletionCheck(420);
          } else {
            elements.ttsStatus.textContent = "正在合成首帧";
            setVoiceState("thinking", `${activePersona.name} 正在合成语音`);
            schedulePlaybackCompletionCheck(15000);
          }
        } else {
          setVoiceState("listening", "继续听你说");
        }
      }
    }
  } else if (message.type === "assistant_cancelled") {
    turnLlmFinal = true;
    turnHasAudio = false;
    cancelPlayback(message.turn_id);
    if (activeToolCalls.size > 0) {
      const names = Array.from(activeToolCalls.values()).map((entry) => entry.name).join(", ");
      activeToolCalls.clear();
      setToolCard({
        state: "cancelled",
        title: `工具调用已取消`,
        detail: `因用户打断中止：${names}`,
      });
    }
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
    elements.liveAssistant.textContent = "收到，你说，我听着呢。";
    setVoiceState("listening", "你说，我听着呢");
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
  } else if (message.type === "tool_call") {
    const argsSummary = clipText(JSON.stringify(message.arguments || {}), 160);
    activeToolCalls.set(message.call_id, { name: message.name, argsSummary });
    setToolCard({
      state: "running",
      title: `正在调用 ${message.name}`,
      detail: argsSummary,
    });
    appendSafeEvent("event-tool", `TURN ${message.turn_id}`, `工具调用 · ${message.name}`, argsSummary);
  } else if (message.type === "tool_result") {
    activeToolCalls.delete(message.call_id);
    const outSummary = clipText(message.output || "", 160);
    const isErr = Boolean(message.is_error);
    setToolCard({
      state: isErr ? "error" : "done",
      title: `${message.name} ${isErr ? "执行失败" : "返回结果"}`,
      detail: outSummary || "（空返回）",
    });
    appendSafeEvent(
      isErr ? "event-bargein" : "event-tool-done",
      `TURN ${message.turn_id}`,
      `工具${isErr ? "失败" : "返回"} · ${message.name}`,
      outSummary || "（空返回）",
    );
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
    const asrMs = Number.isFinite(duration.asr_finalize_ms) ? Math.max(0, duration.asr_finalize_ms) : 0;
    const llmMs = Number.isFinite(duration.llm_ttft_ms) ? Math.max(0, duration.llm_ttft_ms) : 0;
    const hasSentence = Number.isFinite(duration.llm_first_sentence_ms) && Number.isFinite(duration.llm_ttft_ms);
    const sentenceDelta = hasSentence
      ? Math.max(0, duration.llm_first_sentence_ms - duration.llm_ttft_ms)
      : 0;
    const ttsMs = Number.isFinite(duration.tts_first_audio_ms) ? Math.max(0, duration.tts_first_audio_ms) : 0;
    const playDelta =
      Number.isFinite(duration.playback_start_ms) && Number.isFinite(duration.server_first_audio_ms)
        ? Math.max(0, duration.playback_start_ms - duration.server_first_audio_ms)
        : 0;

    elements.asrLatency.textContent = format(duration.asr_finalize_ms);
    elements.llmLatency.textContent = format(duration.llm_ttft_ms);
    if (elements.sentenceLatency) {
      elements.sentenceLatency.textContent = hasSentence ? format(sentenceDelta) : "—";
    }
    elements.ttsLatency.textContent = format(duration.tts_first_audio_ms);
    elements.playbackLatency.textContent = format(
      Number.isFinite(duration.playback_start_ms) ? playDelta : duration.playback_start_ms
    );

    const vals = [asrMs, llmMs, sentenceDelta, ttsMs, playDelta];
    const stageSum = vals.reduce((acc, v) => acc + v, 0);
    const outputLatencyMs =
      context && Number.isFinite(context.outputLatency) && context.outputLatency > 0
        ? context.outputLatency * 1000
        : 0;
    const rawE2eTotal = Number.isFinite(duration.playback_start_ms)
      ? duration.playback_start_ms
      : Number.isFinite(duration.server_first_audio_ms)
        ? duration.server_first_audio_ms
        : stageSum;
    const e2eTotal = rawE2eTotal > 0 ? rawE2eTotal + outputLatencyMs : 0;
    if (elements.outputLatency) {
      elements.outputLatency.textContent = outputLatencyMs > 0 ? format(outputLatencyMs) : "0 ms";
    }
    if (e2eTotal > 0 && !message.interrupted) {
      latencyHistory.push(e2eTotal);
      const p50 = computePercentile(latencyHistory, 0.5);
      const p95 = computePercentile(latencyHistory, 0.95);
      if (elements.sessionPercentiles && p50 !== null && p95 !== null) {
        elements.sessionPercentiles.textContent = `${format(p50)} / ${format(p95)}`;
      }
      if (elements.turnCountMetric) {
        elements.turnCountMetric.textContent = String(latencyHistory.length);
      }
    }
    if (elements.latencyTotal) {
      elements.latencyTotal.textContent = e2eTotal > 0 ? `总计 ${format(e2eTotal)}` : "—";
    }
    if (elements.heroLatency && e2eTotal > 0) {
      elements.heroLatency.textContent = format(e2eTotal);
    }
    const segs = [elements.segAsr, elements.segLlm, elements.segSentence, elements.segTts, elements.segPlay];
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
        persona: activePersona.id,
      }));
    });
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      handleServerMessage(message);
      if (message.type === "ready") {
        if (screenStream) captureAndSendVisionFrame(true);
        resolve();
      }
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
  turnLlmFinal = true;
  turnHasAudio = false;
  cancelAllPlayback();
  const wasSharing = Boolean(screenStream);
  stopScreenShare({ notify: false });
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
  if (elements.liveAssistant && label === "已停止") {
    const bye = activePersona.farewell || "好，先歇会儿，随时再叫我。";
    elements.liveAssistant.textContent = wasSharing ? `${bye} 屏幕缓存也清空啦。` : bye;
  }
  if (elements.conversationTitle) {
    elements.conversationTitle.textContent = `和 ${activePersona.name} 开始对话`;
  }
  if (elements.orbTag) {
    elements.orbTag.textContent = "待连接 · 16 kHz 推理";
  }
  if (!demoMode) {
    elements.inputMode.textContent = "麦克风模式 · 不保存原始音频";
  }
  refreshInputControls();
}

elements.start.addEventListener("click", startListening);
elements.sample.addEventListener("click", playSample);
elements.screenShare?.addEventListener("click", toggleScreenShare);
elements.visionStop?.addEventListener("click", () => stopScreenShare({ notify: true }));
elements.visionDetailSelect?.addEventListener("change", (event) => {
  sendVisionDetail(event.target.value);
});
elements.textTurnForm?.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendTextTurn(elements.textTurnInput?.value || "");
});
elements.quickPromptChips?.forEach((chip) => {
  chip.addEventListener("click", () => {
    void sendTextTurn(chip.dataset.prompt || "");
  });
});
elements.audioInput.addEventListener("change", () => {
  const file = elements.audioInput.files?.[0];
  if (file) void startAudioTest(file, `音频测试 · ${file.name}`);
  elements.audioInput.value = "";
});
elements.stop.addEventListener("click", stopListening);
elements.interrupt?.addEventListener("click", sendManualInterrupt);
elements.modeConversation?.addEventListener("click", () => sendSetMode("conversation"));
elements.modeInterpreter?.addEventListener("click", () => sendSetMode("interpreter"));
elements.langPairSelect?.addEventListener("change", () => sendSetMode(activeMode));
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && socket?.readyState === WebSocket.OPEN && !stopping) {
    sendManualInterrupt();
  }
});
elements.clear.addEventListener("click", () => {
  elements.events.innerHTML = '<li class="empty-event">开始对话后，事件会出现在这里。</li>';
});
window.addEventListener("beforeunload", () => {
  stopScreenShare({ notify: false });
  cancelAllPlayback();
  stream?.getTracks().forEach((track) => track.stop());
});

initUiTheme();
if (elements.liveAssistant) elements.liveAssistant.textContent = timeAwareGreeting(activePersona);
bindPersonaButtons();
void loadPersonas();
void loadHealth();

// Expose deterministic protocol handler and UI theme switcher for QA.
window.__ovaHandleServerMessage = handleServerMessage;
window.__ovaSetUiTheme = (theme) => applyUiTheme(theme, { persist: false });
requestAnimationFrame(drawWaveform);
