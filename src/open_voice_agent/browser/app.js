import { createAudioCapture } from "./audio-capture.js";
import { createAudioPlayer } from "./audio-player.js";
import { createServerHandlers } from "./server-handlers.js";
import { createVisionClient } from "./vision-client.js";

const $ = (id) => document.getElementById(id);
const elements = {
  start: $("startButton"), sample: $("sampleButton"), audioInput: $("audioInput"),
  screenShare: $("screenShareButton"), visionBar: $("visionBar"), visionVideo: $("visionVideo"),
  visionHighlightRing: $("visionHighlightRing"), visionDetailSelect: $("visionDetailSelect"),
  visionStats: $("visionStats"), visionStop: $("visionStopButton"),
  textTurnForm: $("textTurnForm"), textTurnInput: $("textTurnInput"),
  quickPromptChips: document.querySelectorAll(".quick-prompt-chip"),
  stop: $("stopButton"), interrupt: $("interruptButton"), clear: $("clearButton"),
  modeConversation: $("modeConversation"), modeInterpreter: $("modeInterpreter"),
  langPairWrap: $("langPairWrap"), langPairSelect: $("langPairSelect"),
  translationRow: $("translationCaptionRow"), translationBadge: $("translationBadge"),
  liveTranslation: $("liveTranslation"), vadProfileBadge: $("vadProfileBadge"),
  noiseFloor: $("noiseFloor"), connection: document.querySelector(".connection"),
  connectionStatus: $("connectionStatus"), stateKicker: $("stateKicker"),
  conversationTitle: $("conversationTitle"), instruction: $("instruction"),
  agentName: $("agentName"), agentTagline: $("agentTagline"),
  agentCaptionLabel: $("agentCaptionLabel"), assistantTitle: $("assistantTitle"),
  personaBar: $("personaBar"), activePersonaMetric: $("activePersonaMetric"),
  conversationHistory: $("conversationHistory"), inputMode: $("inputMode"),
  probability: $("probability"), sampleRate: $("sampleRate"), duration: $("duration"),
  vadState: $("vadState"), energy: $("energy"), asrStatus: $("asrStatus"),
  liveTranscript: $("liveTranscript"), transcriptList: $("transcriptList"),
  llmStatus: $("llmStatus"), ttsStatus: $("ttsStatus"),
  knowledgeStatus: $("knowledgeStatus"), memoryStatus: $("memoryStatus"),
  mcpStatus: $("mcpStatus"), visionStatus: $("visionStatus"),
  toolActivity: $("toolActivity"), toolActivityTitle: $("toolActivityTitle"),
  toolActivityState: $("toolActivityState"), toolActivityDetail: $("toolActivityDetail"),
  toolFiller: $("toolFiller"), liveAssistant: $("liveAssistant"), assistantList: $("assistantList"),
  sentAudio: $("sentAudio"), playedAudio: $("playedAudio"), playedText: $("playedText"),
  asrLatency: $("asrLatency"), llmLatency: $("llmLatency"), sentenceLatency: $("sentenceLatency"),
  ttsLatency: $("ttsLatency"), playbackLatency: $("playbackLatency"),
  latencyTotal: $("latencyTotal"), outputLatency: $("outputLatency"),
  sessionPercentiles: $("sessionPercentiles"), turnCountMetric: $("turnCountMetric"),
  uiSwitches: document.querySelectorAll(".ui-switch"),
  segAsr: $("segAsr"), segLlm: $("segLlm"), segSentence: $("segSentence"),
  segTts: $("segTts"), segPlay: $("segPlay"), bargeInCount: $("bargeInCount"),
  smartTurnBadge: $("smartTurnBadge"), smartTurnText: $("smartTurnText"),
  heroLatency: $("heroLatency"), heroPlayout: $("heroPlayout"), playoutFill: $("playoutFill"),
  heroTurnDecision: $("heroTurnDecision"), heroTurnReason: $("heroTurnReason"),
  heroBargeIn: $("heroBargeIn"), orbTag: $("orbTag"), errors: $("errorMessage"),
  vadEndSilenceInput: $("vadEndSilenceInput"), vadMinBargeInInput: $("vadMinBargeInInput"),
  vadDynamicSilenceInput: $("vadDynamicSilenceInput"), vadInterruptibleInput: $("vadInterruptibleInput"),
  applyVadConfigButton: $("applyVadConfigButton"), vadConfigStatus: $("vadConfigStatus"),
  events: $("eventList"), canvas: $("waveform"), demoNotice: $("demoNotice"),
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
    sample_hint: "模拟出行地图与工具调用场景，演示自动工具调用与慢工具垫话。",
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
const latencyHistory = new Map();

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
  accentPalette = null;
  ensureWaveformLoop();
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

let socket;
let stopping = false;
let bargeInTotal = 0;
let turnLlmFinal = true;
let turnHasAudio = false;
let waveform = new Float32Array(512);
let wavePhase = 0;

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

const vision = createVisionClient({
  elements,
  sendJson: (payload) => socket?.send(JSON.stringify(payload)),
  isConnected: () => socket?.readyState === WebSocket.OPEN,
  setError,
  appendSafeEvent,
});

const audioPlayer = createAudioPlayer({
  getContext: () => audioCapture.getContext(),
  isConnected: () => socket?.readyState === WebSocket.OPEN,
  sendJson: (payload) => socket?.send(JSON.stringify(payload)),
  isTurnLlmFinal: () => turnLlmFinal,
  onAudioScheduled: () => { turnHasAudio = true; },
  onSpeaking: () => {
    elements.ttsStatus.textContent = "正在播放";
    setVoiceState("speaking", `${activePersona.name} 正在说`);
  },
  onSynthesizingNext: () => {
    elements.ttsStatus.textContent = "正在合成下一句";
  },
  onCompleted: () => markPlaybackCompleted(),
});

function timeAwareGreeting(persona) {
  if (!persona || persona.id !== "nova") return persona?.greeting || "我在这里，随时可以开始。";
  const hour = new Date().getHours();
  if (hour >= 5 && hour < 12) return "早上好，我是小O。新的一天，有事随时叫我，或者共享屏幕让我帮你看看。";
  if (hour >= 12 && hour < 18) return "下午好，我是小O。随时在听，说句话或者把画面给我看就行。";
  if (hour >= 18 && hour < 23) return "晚上好，我是小O。今天还顺利吗？有需要随时叫我。";
  return "夜深了，我是小O。早点休息，有急事的话我陪你快速搞定。";
}

async function sendTextTurn(rawText) {
  const text = String(rawText || "").trim();
  if (!text) return;
  setError();
  try {
    await audioCapture.ensureContext();
    if (socket?.readyState !== WebSocket.OPEN) {
      audioCapture.setFileSessionActive(true);
      await connectSession(16000);
    }
    if (vision.isSharing()) vision.captureNow(true);
    socket.send(JSON.stringify({ type: "text_turn", text }));
    if (elements.textTurnInput) elements.textTurnInput.value = "";
    setVoiceState("thinking", "正在思考");
  } catch (error) {
    setError(error instanceof Error ? error.message : "发送文字问题失败");
  }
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

function sendUpdateVadConfig() {
  const endSilenceMs = Number(elements.vadEndSilenceInput?.value || 512);
  const minBargeInFrames = Number(elements.vadMinBargeInInput?.value || 1);
  const dynamicSilenceOn = Boolean(elements.vadDynamicSilenceInput?.checked);
  const interruptible = Boolean(elements.vadInterruptibleInput?.checked);
  const payload = {
    type: "update_vad_config",
    end_silence_ms: Math.max(160, Math.min(2000, Math.round(endSilenceMs))),
    min_barge_in_frames: Math.max(1, Math.min(20, Math.round(minBargeInFrames))),
    interruptible,
    dynamic_silence: dynamicSilenceOn
      ? { points: [[1000, 1.0], [3000, 1.25]], min_silence_ms: 320, max_silence_ms: 1200 }
      : null,
  };
  if (socket?.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(payload));
    if (elements.vadConfigStatus) elements.vadConfigStatus.textContent = "已发送热更新…";
  } else {
    if (elements.vadConfigStatus) elements.vadConfigStatus.textContent = "请先建立连接再热更新";
  }
}

function sendManualInterrupt() {
  audioPlayer.cancelAll();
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
    appendSafeEvent("event-start", "PERSONA", `已切换人设 · ${found.name}`, `${found.role} · speaker=${found.tts_speaker}`);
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
      elements.personaBar.replaceChildren();
      personas.forEach((persona) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "persona-chip";
        button.role = "tab";
        button.dataset.personaId = persona.id;
        const strong = document.createElement("strong");
        strong.textContent = persona.name;
        const span = document.createElement("span");
        span.textContent = persona.role;
        button.append(strong, span);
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
  const fileActive = audioCapture.isFileSessionActive();
  const canInject = fileActive && connected && !audioCapture.isPumping() && !stopping;
  elements.start.disabled = Boolean(audioCapture.isMicActive() || fileActive || connected);
  elements.sample.disabled = connected ? !canInject : false;
  elements.audioInput.disabled = connected ? !canInject : false;
  elements.stop.disabled = !connected || stopping;
  if (elements.interrupt) elements.interrupt.disabled = !connected || stopping;
}

function markPlaybackCompleted() {
  audioPlayer.clearFinishTimer();
  elements.ttsStatus.textContent = "播放完成";
  setVoiceState("listening", "继续听你说");
  if (elements.conversationTitle && socket?.readyState === WebSocket.OPEN) {
    elements.conversationTitle.textContent = `正在和 ${activePersona.name} 对话`;
  }
  if (!demoMode && socket?.readyState === WebSocket.OPEN) {
    elements.inputMode.textContent = audioCapture.isFileSessionActive()
      ? "本轮回答已完成 · 点击“用示例音频测试”继续追问，或点击“结束”关闭会话"
      : "麦克风持续监听中 · 可随时继续提问或打断";
  }
}

let waveformCtx = null;
let waveformRaf = 0;
let accentPalette = null;

function activeAccentColor() {
  if (!accentPalette) {
    const s = getComputedStyle(document.documentElement);
    accentPalette = {
      speaking: s.getPropertyValue("--signal").trim() || "#e5481a",
      thinking: s.getPropertyValue("--trace-think").trim() || "#fbbf24",
      listening: s.getPropertyValue("--trace-listen").trim() || "#34d399",
      idle: s.getPropertyValue("--trace-idle").trim() || "#e4e4e7",
    };
  }
  return accentPalette[document.body.dataset.voiceState] || accentPalette.idle;
}

function shouldRunWaveform() {
  return !document.hidden && document.body.dataset.uiTheme === "studio" && Boolean(elements.canvas);
}

function ensureWaveformLoop() {
  if (shouldRunWaveform() && !waveformRaf) {
    waveformRaf = requestAnimationFrame(drawWaveform);
  } else if (!shouldRunWaveform() && waveformRaf) {
    cancelAnimationFrame(waveformRaf);
    waveformRaf = 0;
  }
}

function drawWaveform() {
  waveformRaf = 0;
  if (!shouldRunWaveform()) return;
  const canvas = elements.canvas;
  const ratio = window.devicePixelRatio || 1;
  const width = Math.floor(canvas.clientWidth * ratio);
  const height = Math.floor(canvas.clientHeight * ratio);
  if (width > 0 && height > 0 && (canvas.width !== width || canvas.height !== height)) {
    canvas.width = width;
    canvas.height = height;
  }
  if (!waveformCtx) waveformCtx = canvas.getContext("2d");
  if (!waveformCtx || width === 0 || height === 0) {
    waveformRaf = requestAnimationFrame(drawWaveform);
    return;
  }
  const drawing = waveformCtx;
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

  waveformRaf = requestAnimationFrame(drawWaveform);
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
  const cls = message.event === "speech_end" ? "event-end" : "event-start";
  const label = message.event === "speech_start" ? "检测到说话" : "检测到停顿";
  appendSafeEvent(
    cls,
    `${(message.at_ms / 1000).toFixed(2)}s`,
    label,
    `p=${message.probability.toFixed(3)} · ${message.energy_dbfs.toFixed(1)} dBFS`,
  );
  if (elements.noiseFloor && Number.isFinite(message.noise_floor_dbfs)) {
    elements.noiseFloor.textContent = `${message.noise_floor_dbfs.toFixed(1)} dBFS`;
  }
  setVoiceState(
    message.event === "speech_start" ? "listening" : "thinking",
    message.event === "speech_start" ? "正在听你说" : "正在理解",
  );
}

function appendHistoryLine(listEl, stamp, text) {
  const paragraph = document.createElement("p");
  const timestamp = document.createElement("small");
  timestamp.textContent = stamp;
  paragraph.append(timestamp, document.createTextNode(text));
  listEl.prepend(paragraph);
  if (elements.conversationHistory) elements.conversationHistory.open = true;
}

function formatLatencyMs(value) {
  if (!Number.isFinite(value)) return "—";
  if (value < 1) return `${value.toFixed(3)} ms`;
  if (value < 10) return `${value.toFixed(1)} ms`;
  return `${Math.round(value)} ms`;
}

let handleServerMessage = () => {};

function connectSession(sampleRate) {
  return new Promise((resolve, reject) => {
    let settled = false;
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
      if (message.type === "ready" && !settled) {
        settled = true;
        if (vision.isSharing()) vision.captureNow(true);
        resolve();
      }
    });
    socket.addEventListener("close", () => {
      if (!settled) {
        settled = true;
        reject(new Error("本地语音服务在就绪前关闭了连接。"));
      }
      if (!stopping && audioCapture.hasActiveContext()) cleanup("连接已断开");
    });
    socket.addEventListener("error", () => {
      const error = new Error("无法连接本地语音服务。请确认服务仍在运行。");
      setError(error.message);
      if (!settled) {
        settled = true;
        reject(error);
      }
    });
  });
}

const audioCapture = createAudioCapture({
  elements,
  onPcm: consumePcm,
  onWorkletStopped: () => {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "stop" }));
  },
  isSocketOpen: () => socket?.readyState === WebSocket.OPEN,
  connectSession,
  isDemoMode: () => demoMode,
  resetMetrics,
  refreshInputControls,
  setConnection,
  setVoiceState,
  setError,
  cleanup,
});

handleServerMessage = createServerHandlers({
  protocolVersion: BROWSER_PROTOCOL_VERSION,
  turnActionLabels: TURN_ACTION_LABELS,
  elements,
  audioCapture,
  audioPlayer,
  vision,
  getSocket: () => socket,
  getActivePersona: () => activePersona,
  getActiveMode: () => activeMode,
  getTurnHasAudio: () => turnHasAudio,
  setTurnHasAudio: (value) => { turnHasAudio = value; },
  setTurnLlmFinal: (value) => { turnLlmFinal = value; },
  activeToolCalls,
  incrementBargeIn: () => {
    bargeInTotal += 1;
    return bargeInTotal;
  },
  latencyHistory,
  computePercentile,
  formatLatencyMs,
  clipText,
  timeAwareGreeting,
  setConnection,
  setVoiceState,
  setError,
  setToolCard,
  updatePersonaUi,
  applyModeUi,
  updateCapabilityStatuses,
  refreshInputControls,
  appendSafeEvent,
  appendHistoryLine,
  addEvent,
  cleanup,
});

function stopListening() {
  if (!socket || stopping) return;
  stopping = true;
  elements.stop.disabled = true;
  setConnection("正在收尾");
  if (!audioCapture.requestWorkletStop() && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify({ type: "stop" }));
  }
}

async function cleanup(label) {
  turnLlmFinal = true;
  turnHasAudio = false;
  audioPlayer.cancelAll();
  const wasSharing = vision.stop({ notify: false });
  await audioCapture.stopAll();
  socket = undefined;
  stopping = false;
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

elements.start.addEventListener("click", () => void audioCapture.startMic());
elements.sample.addEventListener("click", () => void audioCapture.playSample());
elements.screenShare?.addEventListener("click", () => vision.toggle());
elements.visionStop?.addEventListener("click", () => vision.stop({ notify: true }));
elements.visionDetailSelect?.addEventListener("change", (event) => {
  vision.sendDetail(event.target.value);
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
  if (file) void audioCapture.startAudioTest(file, `音频测试 · ${file.name}`);
  elements.audioInput.value = "";
});
elements.stop.addEventListener("click", stopListening);
elements.interrupt?.addEventListener("click", sendManualInterrupt);
elements.applyVadConfigButton?.addEventListener("click", sendUpdateVadConfig);
elements.modeConversation?.addEventListener("click", () => sendSetMode("conversation"));
elements.modeInterpreter?.addEventListener("click", () => sendSetMode("interpreter"));
elements.langPairSelect?.addEventListener("change", () => sendSetMode(activeMode));
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && socket?.readyState === WebSocket.OPEN && !stopping) {
    sendManualInterrupt();
  }
});
elements.clear.addEventListener("click", () => {
  const emptyItem = document.createElement("li");
  emptyItem.className = "empty-event";
  emptyItem.textContent = "开始对话后，事件会出现在这里。";
  elements.events.replaceChildren(emptyItem);
});
window.addEventListener("beforeunload", () => {
  vision.stop({ notify: false });
  audioPlayer.cancelAll();
  audioCapture.stopTracksSync();
});

initUiTheme();
if (elements.liveAssistant) elements.liveAssistant.textContent = timeAwareGreeting(activePersona);
bindPersonaButtons();
void loadPersonas();
void loadHealth();

// Expose deterministic protocol handler and UI theme switcher for QA.
window.__ovaHandleServerMessage = handleServerMessage;
window.__ovaSetUiTheme = (theme) => applyUiTheme(theme, { persist: false });
document.addEventListener("visibilitychange", ensureWaveformLoop);
ensureWaveformLoop();
