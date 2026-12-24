/**
 * Scenario-First Voice Stage Engine (zero-dependency Canvas 2D + layered portrait animator).
 * Drives:
 *  - Companion Stage: 3-layer pixel-locked portrait (idle / blink / audio-RMS talk) + radial halo canvas
 *  - Assistant Stage: 60fps organic iridescent fluid voice orb (5 voice-state physics)
 *  - Dev Lab Drawer: collapsible telemetry toggle (default collapsed in companion/assistant modes)
 */

const COMPANION_PERSONAS = new Set(["nova", "coach", "concierge"]);
const ASSISTANT_PERSONAS = new Set(["interviewer", "product", "support", "briefing", "interpreter"]);

const state = {
  theme: document.body.dataset.uiTheme || "companion",
  voiceState: document.body.dataset.voiceState || "idle",
  audioLevel: 0,
  smoothLevel: 0,
  talkBlend: 0,
  manualThemeLocked: false,
  blinking: false,
  blinkTimer: null,
  t: 0,
  recoil: 0,
};

const els = {
  companionHalo: document.querySelector("#companionHaloCanvas"),
  assistantOrb: document.querySelector("#assistantOrbCanvas"),
  portraitCard: document.querySelector("#companionPortraitCard"),
  imgBlink: document.querySelector("#companionImgBlink"),
  imgTalk: document.querySelector("#companionImgTalk"),
  stagePill: document.querySelector("#companionStatePill"),
  assistantStatePill: document.querySelector("#assistantStatePill"),
  devLab: document.querySelector("#developerLab"),
  devLabToggle: document.querySelector("#devLabToggle"),
};

function syncLabVisibility(theme) {
  if (!els.devLab) return;
  const shouldOpen = theme === "studio";
  els.devLab.open = shouldOpen;
  if (els.devLabToggle) {
    els.devLabToggle.setAttribute("aria-expanded", String(shouldOpen));
    els.devLabToggle.classList.toggle("active", shouldOpen);
  }
}

function setLabOpen(open) {
  if (!els.devLab) return;
  els.devLab.open = Boolean(open);
  if (els.devLabToggle) {
    els.devLabToggle.setAttribute("aria-expanded", String(Boolean(open)));
    els.devLabToggle.classList.toggle("active", Boolean(open));
  }
  if (open) {
    els.devLab.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function scheduleNextBlink() {
  if (state.blinkTimer) clearTimeout(state.blinkTimer);
  const delay = 2600 + Math.random() * 2800;
  state.blinkTimer = setTimeout(() => {
    if (state.voiceState !== "speaking" || Math.random() < 0.35) {
      triggerBlink(135);
    }
    scheduleNextBlink();
  }, delay);
}

function triggerBlink(durationMs = 135) {
  if (!els.imgBlink) return;
  state.blinking = true;
  els.imgBlink.style.opacity = "1";
  setTimeout(() => {
    state.blinking = false;
    if (els.imgBlink) els.imgBlink.style.opacity = "0";
  }, durationMs);
}

function setupPortraitParallax() {
  if (!els.portraitCard) return;
  const stage = els.portraitCard.closest(".companion-stage");
  if (!stage) return;
  stage.addEventListener("pointermove", (ev) => {
    const rect = stage.getBoundingClientRect();
    const nx = ((ev.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2;
    const ny = ((ev.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2;
    els.portraitCard.style.setProperty("--tilt-x", `${(-ny * 4.5).toFixed(2)}deg`);
    els.portraitCard.style.setProperty("--tilt-y", `${(nx * 5.5).toFixed(2)}deg`);
  });
  stage.addEventListener("pointerleave", () => {
    els.portraitCard.style.setProperty("--tilt-x", "0deg");
    els.portraitCard.style.setProperty("--tilt-y", "0deg");
  });
}

function drawCompanionHalo(ctx, w, h, t, level, vs) {
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;
  const baseR = Math.min(w, h) * 0.365;

  const palettes = {
    idle: ["rgba(226, 232, 240, 0.16)", "rgba(148, 163, 184, 0.08)", "rgba(255, 255, 255, 0.04)"],
    listening: ["rgba(186, 230, 253, 0.34)", "rgba(125, 211, 252, 0.18)", "rgba(224, 242, 254, 0.10)"],
    thinking: ["rgba(203, 213, 225, 0.30)", "rgba(148, 163, 184, 0.16)", "rgba(241, 245, 249, 0.08)"],
    speaking: ["rgba(253, 230, 196, 0.40)", "rgba(226, 232, 240, 0.20)", "rgba(255, 255, 255, 0.10)"],
    interrupted: ["rgba(248, 113, 113, 0.36)", "rgba(226, 232, 240, 0.16)", "rgba(254, 202, 202, 0.08)"],
  };
  const pal = palettes[vs] || palettes.idle;
  const breathe = Math.sin(t * 1.45) * 4.5;
  const energy = Math.min(1, level * 1.65);

  // Soft volumetric glow behind portrait
  const grad = ctx.createRadialGradient(cx, cy, baseR * 0.72, cx, cy, baseR * (1.32 + energy * 0.22));
  grad.addColorStop(0, pal[0]);
  grad.addColorStop(0.55, pal[1]);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, baseR * (1.35 + energy * 0.22), 0, Math.PI * 2);
  ctx.fill();

  // Audio-reactive harmonic rings
  const ringCount = vs === "speaking" || vs === "listening" ? 3 : 2;
  for (let rIdx = 0; rIdx < ringCount; rIdx++) {
    const rBase = baseR + 10 + rIdx * 13 + breathe * (0.6 + rIdx * 0.25) - state.recoil * 12;
    ctx.beginPath();
    const steps = 96;
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      const amp =
        vs === "speaking"
          ? (4.5 + energy * 14) * (1 - rIdx * 0.22)
          : vs === "listening"
            ? (3.0 + energy * 11) * (1 - rIdx * 0.2)
            : 1.6;
      const wave =
        Math.sin(a * (4 + rIdx * 2) + t * (2.2 + rIdx * 0.7)) * amp * 0.6 +
        Math.cos(a * (7 - rIdx) - t * 3.1) * amp * 0.4;
      const r = rBase + wave;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.strokeStyle = pal[rIdx] || pal[0];
    ctx.lineWidth = rIdx === 0 ? 1.2 : 0.7;
    ctx.stroke();
  }

  // Orbiting luminous beads during thinking
  if (vs === "thinking") {
    for (let k = 0; k < 4; k++) {
      const angle = t * 1.9 + (k * Math.PI) / 2;
      const r = baseR + 20 + Math.sin(t * 3 + k) * 3;
      const x = cx + Math.cos(angle) * r;
      const y = cy + Math.sin(angle) * r;
      ctx.beginPath();
      ctx.arc(x, y, 3.6, 0, Math.PI * 2);
      ctx.fillStyle = k % 2 === 0 ? "rgba(251, 191, 36, 0.92)" : "rgba(167, 139, 250, 0.92)";
      ctx.fill();
    }
  }
}

function drawAssistantOrb(ctx, w, h, t, level, vs) {
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2;
  const cy = h / 2;
  const energy = Math.min(1, level * 1.6);
  const scaleRecoil = 1 - state.recoil * 0.14;
  const R = Math.min(w, h) * 0.31 * scaleRecoil;

  const schemes = {
    idle: ["#1e40af", "#38bdf8", "#e0f2fe", "rgba(56, 189, 248, 0.18)"],
    listening: ["#0284c7", "#38bdf8", "#bae6fd", "rgba(14, 165, 233, 0.22)"],
    thinking: ["#334155", "#60a5fa", "#e2e8f0", "rgba(148, 163, 184, 0.20)"],
    speaking: ["#1d4ed8", "#60a5fa", "#dbeafe", "rgba(59, 130, 246, 0.24)"],
    interrupted: ["#475569", "#94a3b8", "#e2e8f0", "rgba(100, 116, 139, 0.20)"],
  };
  const [c1, c2, c3, glow] = schemes[vs] || schemes.idle;

  // Ambient halo glow
  const halo = ctx.createRadialGradient(cx, cy, R * 0.4, cx, cy, R * (1.62 + energy * 0.25));
  halo.addColorStop(0, glow);
  halo.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, R * 1.85, 0, Math.PI * 2);
  ctx.fill();

  // Outer listening/speaking ripple ring
  if (vs === "listening" || vs === "speaking") {
    const pulse = (t * 0.85) % 1;
    ctx.beginPath();
    ctx.arc(cx, cy, R * (1.08 + pulse * (0.45 + energy * 0.2)), 0, Math.PI * 2);
    ctx.strokeStyle = vs === "listening" ? `rgba(14, 165, 233, ${(1 - pulse) * 0.38})` : `rgba(59, 130, 246, ${(1 - pulse) * 0.36})`;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // 3 morphing organic fluid layers
  const layers = [
    { color: c1, freq1: 3, freq2: 5, speed: 1.4, amp: 5 + energy * 13, rot: t * 0.35, alpha: 0.92, rMul: 1.0 },
    { color: c2, freq1: 4, freq2: 6, speed: -1.8, amp: 6 + energy * 15, rot: -t * 0.48, alpha: 0.72, rMul: 0.93 },
    { color: c3, freq1: 5, freq2: 3, speed: 2.3, amp: 4 + energy * 11, rot: t * 0.62, alpha: 0.65, rMul: 0.82 },
  ];

  layers.forEach((layer) => {
    ctx.save();
    ctx.globalAlpha = layer.alpha;
    ctx.beginPath();
    const steps = 96;
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * Math.PI * 2;
      const deform =
        Math.sin(a * layer.freq1 + t * layer.speed + layer.rot) * layer.amp * 0.6 +
        Math.cos(a * layer.freq2 - t * layer.speed * 1.3) * layer.amp * 0.4;
      const r = R * layer.rMul + deform;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    const lg = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
    lg.addColorStop(0, layer.color);
    lg.addColorStop(1, c2);
    ctx.fillStyle = lg;
    ctx.fill();
    ctx.restore();
  });

  // Volumetric inner glass sheen
  const sheen = ctx.createRadialGradient(cx - R * 0.32, cy - R * 0.34, R * 0.06, cx, cy, R * 0.95);
  sheen.addColorStop(0, "rgba(255, 255, 255, 0.72)");
  sheen.addColorStop(0.32, "rgba(255, 255, 255, 0.16)");
  sheen.addColorStop(1, "rgba(255, 255, 255, 0)");
  ctx.fillStyle = sheen;
  ctx.beginPath();
  ctx.arc(cx, cy, R * 0.94, 0, Math.PI * 2);
  ctx.fill();

  // Thinking orbit nodes
  if (vs === "thinking") {
    for (let k = 0; k < 3; k++) {
      const a = t * 2.4 + (k * Math.PI * 2) / 3;
      const rx = cx + Math.cos(a) * (R * 1.28);
      const ry = cy + Math.sin(a) * (R * 1.28);
      ctx.beginPath();
      ctx.arc(rx, ry, 4.2, 0, Math.PI * 2);
      ctx.fillStyle = k === 0 ? "#f59e0b" : "#7c3aed";
      ctx.fill();
    }
  }
}

function tick() {
  state.t += 0.018;
  state.recoil *= 0.88;

  // Smooth audio energy + natural syllabic modulation when speaking
  const syntheticSpeech =
    state.voiceState === "speaking"
      ? Math.max(0, 0.38 + 0.34 * Math.sin(state.t * 9.5) + 0.22 * Math.sin(state.t * 16.3))
      : state.voiceState === "listening"
        ? Math.max(state.audioLevel, 0.12 + 0.08 * Math.sin(state.t * 5.2))
        : 0;
  const targetLevel = Math.max(state.audioLevel, syntheticSpeech);
  state.smoothLevel += (targetLevel - state.smoothLevel) * 0.22;
  state.audioLevel *= 0.92;

  // Drive Companion portrait talk layer opacity
  if (els.imgTalk) {
    const targetTalk = state.voiceState === "speaking" ? Math.min(1, Math.max(0.15, state.smoothLevel * 1.25)) : 0;
    state.talkBlend += (targetTalk - state.talkBlend) * 0.28;
    els.imgTalk.style.opacity = state.talkBlend.toFixed(3);
  }

  if (els.companionHalo && state.theme === "companion") {
    const ctx = els.companionHalo.getContext("2d");
    if (ctx) drawCompanionHalo(ctx, els.companionHalo.width, els.companionHalo.height, state.t, state.smoothLevel, state.voiceState);
  }
  if (els.assistantOrb && state.theme === "assistant") {
    const ctx = els.assistantOrb.getContext("2d");
    if (ctx) drawAssistantOrb(ctx, els.assistantOrb.width, els.assistantOrb.height, state.t, state.smoothLevel, state.voiceState);
  }

  requestAnimationFrame(tick);
}

window.__ovaStage = {
  setTheme(theme, { manual = false } = {}) {
    state.theme = theme;
    if (manual) state.manualThemeLocked = true;
    syncLabVisibility(theme);
  },
  setVoiceState(voiceState, label) {
    if (voiceState === "interrupted" && state.voiceState !== "interrupted") {
      state.recoil = 1.0;
    }
    state.voiceState = voiceState || "idle";
    if (label && els.stagePill) els.stagePill.textContent = label;
    if (label && els.assistantStatePill) els.assistantStatePill.textContent = label;
  },
  setAudioLevel(normLevel) {
    const clamped = Math.max(0, Math.min(1, Number(normLevel) || 0));
    state.audioLevel = Math.max(state.audioLevel, clamped);
  },
  onPersonaSelected(personaId) {
    if (state.manualThemeLocked) return null;
    if (COMPANION_PERSONAS.has(personaId)) return "companion";
    if (ASSISTANT_PERSONAS.has(personaId)) return "assistant";
    return null;
  },
  triggerBlink,
  setLabOpen,
};

if (els.devLabToggle && els.devLab) {
  els.devLabToggle.addEventListener("click", () => setLabOpen(!els.devLab.open));
}
document.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "d") {
    ev.preventDefault();
    if (els.devLab) setLabOpen(!els.devLab.open);
  }
});

setupPortraitParallax();
scheduleNextBlink();
syncLabVisibility(state.theme);
requestAnimationFrame(tick);

// Keyboard toggle for floating text bar in spatial stages
(() => {
  const btn = document.getElementById("textToggleButton");
  const bar = document.querySelector(".text-turn-bar");
  const input = document.getElementById("textTurnInput");
  if (!btn || !bar) return;
  btn.addEventListener("click", () => {
    const open = document.body.dataset.textInputOpen === "true";
    document.body.dataset.textInputOpen = open ? "false" : "true";
    btn.setAttribute("aria-pressed", open ? "false" : "true");
    if (!open && input) setTimeout(() => input.focus(), 60);
  });
})();
