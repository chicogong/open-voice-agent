/**
 * Spatial Voice Stage Engine — demand-driven, visibility-aware Canvas 2D + layered portrait animator.
 * Zero rAF work when tab is hidden or in Studio mode; 15fps breathing in idle; 60fps on active voice states.
 */
const COMPANION_PERSONAS = new Set(["nova", "coach", "concierge"]);
const ASSISTANT_PERSONAS = new Set(["interviewer", "product", "support", "briefing", "interpreter"]);
const STEPS = 64;
const ANGLES = Float32Array.from({ length: STEPS + 1 }, (_, i) => (i / STEPS) * Math.PI * 2);
const COS = Float32Array.from(ANGLES, Math.cos);
const SIN = Float32Array.from(ANGLES, Math.sin);

const HALO_PAL = {
  idle: ["rgba(226,232,240,.16)", "rgba(148,163,184,.08)", "rgba(255,255,255,.04)"],
  listening: ["rgba(186,230,253,.34)", "rgba(125,211,252,.18)", "rgba(224,242,254,.10)"],
  thinking: ["rgba(203,213,225,.30)", "rgba(148,163,184,.16)", "rgba(241,245,249,.08)"],
  speaking: ["rgba(253,230,196,.40)", "rgba(226,232,240,.20)", "rgba(255,255,255,.10)"],
  interrupted: ["rgba(248,113,113,.36)", "rgba(226,232,240,.16)", "rgba(254,202,202,.08)"],
};
const ORB_PAL = {
  idle: ["#1e40af", "#38bdf8", "#e0f2fe", "rgba(56,189,248,.18)"],
  listening: ["#0284c7", "#38bdf8", "#bae6fd", "rgba(14,165,233,.22)"],
  thinking: ["#334155", "#60a5fa", "#e2e8f0", "rgba(148,163,184,.20)"],
  speaking: ["#1d4ed8", "#60a5fa", "#dbeafe", "rgba(59,130,246,.24)"],
  interrupted: ["#475569", "#94a3b8", "#e2e8f0", "rgba(100,116,139,.20)"],
};

const $ = (s) => document.querySelector(s);
const els = {
  halo: $("#companionHaloCanvas"),
  orb: $("#assistantOrbCanvas"),
  card: $("#companionPortraitCard"),
  blink: $("#companionImgBlink"),
  talk: $("#companionImgTalk"),
  cPill: $("#companionStatePill"),
  aPill: $("#assistantStatePill"),
  lab: $("#developerLab"),
  labBtn: $("#devLabToggle"),
};
const haloCtx = els.halo?.getContext("2d") || null;
const orbCtx = els.orb?.getContext("2d") || null;

const state = {
  theme: document.body.dataset.uiTheme || "companion",
  voiceState: document.body.dataset.voiceState || "idle",
  audioLevel: 0,
  smoothLevel: 0,
  talkBlend: 0,
  lastTalkStr: "",
  manualLocked: false,
  t: 0,
  recoil: 0,
  rafId: 0,
  lastDraw: 0,
  blinkTimer: 0,
};

const syncLab = (open) => {
  if (!els.lab) return;
  els.lab.open = open;
  if (els.labBtn) {
    els.labBtn.setAttribute("aria-expanded", String(open));
    els.labBtn.classList.toggle("active", open);
  }
};
const setLabOpen = (open) => {
  syncLab(Boolean(open));
  if (open && els.lab) els.lab.scrollIntoView({ behavior: "smooth", block: "nearest" });
};

function triggerBlink(ms = 135) {
  if (!els.blink || document.hidden || state.theme !== "companion") return;
  els.blink.style.opacity = "1";
  setTimeout(() => { if (els.blink) els.blink.style.opacity = "0"; }, ms);
}
function scheduleBlink() {
  clearTimeout(state.blinkTimer);
  state.blinkTimer = setTimeout(() => {
    if (state.voiceState !== "speaking" || Math.random() < 0.35) triggerBlink(135);
    scheduleBlink();
  }, 2600 + Math.random() * 2800);
}

function drawCompanionHalo(ctx, w, h, t, level, vs) {
  ctx.clearRect(0, 0, w, h);
  const cx = w * 0.5, cy = h * 0.5, baseR = Math.min(w, h) * 0.365;
  const pal = HALO_PAL[vs] || HALO_PAL.idle;
  const energy = Math.min(1, level * 1.65);
  const breathe = Math.sin(t * 1.45) * 4.5;

  const grad = ctx.createRadialGradient(cx, cy, baseR * 0.72, cx, cy, baseR * (1.32 + energy * 0.22));
  grad.addColorStop(0, pal[0]);
  grad.addColorStop(0.55, pal[1]);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, baseR * (1.35 + energy * 0.22), 0, Math.PI * 2);
  ctx.fill();

  const rings = vs === "speaking" || vs === "listening" ? 3 : 2;
  for (let rIdx = 0; rIdx < rings; rIdx++) {
    const rBase = baseR + 10 + rIdx * 13 + breathe * (0.6 + rIdx * 0.25) - state.recoil * 12;
    const amp = vs === "speaking" ? (4.5 + energy * 14) * (1 - rIdx * 0.22)
      : vs === "listening" ? (3 + energy * 11) * (1 - rIdx * 0.2) : 1.6;
    const f1 = 4 + rIdx * 2, f2 = 7 - rIdx, sp1 = 2.2 + rIdx * 0.7;
    ctx.beginPath();
    for (let i = 0; i <= STEPS; i++) {
      const a = ANGLES[i];
      const r = rBase + Math.sin(a * f1 + t * sp1) * amp * 0.6 + Math.cos(a * f2 - t * 3.1) * amp * 0.4;
      const x = cx + COS[i] * r, y = cy + SIN[i] * r;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath();
    ctx.strokeStyle = pal[rIdx] || pal[0];
    ctx.lineWidth = rIdx === 0 ? 1.2 : 0.7;
    ctx.stroke();
  }
}

function drawAssistantOrb(ctx, w, h, t, level, vs) {
  ctx.clearRect(0, 0, w, h);
  const cx = w * 0.5, cy = h * 0.5, energy = Math.min(1, level * 1.6);
  const R = Math.min(w, h) * 0.31 * (1 - state.recoil * 0.14);
  const [c1, c2, c3, glow] = ORB_PAL[vs] || ORB_PAL.idle;

  const halo = ctx.createRadialGradient(cx, cy, R * 0.4, cx, cy, R * (1.62 + energy * 0.25));
  halo.addColorStop(0, glow);
  halo.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, R * 1.85, 0, Math.PI * 2);
  ctx.fill();

  if (vs === "listening" || vs === "speaking") {
    const p = (t * 0.85) % 1;
    ctx.beginPath();
    ctx.arc(cx, cy, R * (1.08 + p * (0.45 + energy * 0.2)), 0, Math.PI * 2);
    ctx.strokeStyle = vs === "listening" ? `rgba(14,165,233,${(1 - p) * 0.38})` : `rgba(59,130,246,${(1 - p) * 0.36})`;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  const layers = [
    [c1, 3, 5, 1.4, 5 + energy * 13, t * 0.35, 0.92, 1.0],
    [c2, 4, 6, -1.8, 6 + energy * 15, -t * 0.48, 0.72, 0.93],
    [c3, 5, 3, 2.3, 4 + energy * 11, t * 0.62, 0.65, 0.82],
  ];
  for (const [col, f1, f2, sp, amp, rot, alpha, rMul] of layers) {
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    for (let i = 0; i <= STEPS; i++) {
      const a = ANGLES[i];
      const r = R * rMul + Math.sin(a * f1 + t * sp + rot) * amp * 0.6 + Math.cos(a * f2 - t * sp * 1.3) * amp * 0.4;
      const x = cx + COS[i] * r, y = cy + SIN[i] * r;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.closePath();
    const lg = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
    lg.addColorStop(0, col);
    lg.addColorStop(1, c2);
    ctx.fillStyle = lg;
    ctx.fill();
    ctx.restore();
  }

  const sheen = ctx.createRadialGradient(cx - R * 0.32, cy - R * 0.34, R * 0.06, cx, cy, R * 0.95);
  sheen.addColorStop(0, "rgba(255,255,255,.72)");
  sheen.addColorStop(0.32, "rgba(255,255,255,.16)");
  sheen.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = sheen;
  ctx.beginPath();
  ctx.arc(cx, cy, R * 0.94, 0, Math.PI * 2);
  ctx.fill();
}

function shouldRun() {
  return !document.hidden && (state.theme === "companion" || state.theme === "assistant");
}

function ensureLoop() {
  if (shouldRun() && !state.rafId) {
    state.lastDraw = 0;
    state.rafId = requestAnimationFrame(tick);
  } else if (!shouldRun() && state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = 0;
  }
}

function tick(now) {
  if (!shouldRun()) { state.rafId = 0; return; }
  const minInterval = state.voiceState === "idle" && state.audioLevel < 0.01 && state.recoil < 0.01 ? 64 : 16;
  if (now - state.lastDraw >= minInterval) {
    state.lastDraw = now;
    state.t += minInterval >= 64 ? 0.055 : 0.018;
    state.recoil *= 0.88;
    const synth = state.voiceState === "speaking"
      ? Math.max(0, 0.38 + 0.34 * Math.sin(state.t * 9.5) + 0.22 * Math.sin(state.t * 16.3))
      : state.voiceState === "listening" ? Math.max(state.audioLevel, 0.12 + 0.08 * Math.sin(state.t * 5.2)) : 0;
    state.smoothLevel += (Math.max(state.audioLevel, synth) - state.smoothLevel) * 0.22;
    state.audioLevel *= 0.92;

    if (els.talk) {
      const target = state.voiceState === "speaking" ? Math.min(1, Math.max(0.15, state.smoothLevel * 1.25)) : 0;
      state.talkBlend += (target - state.talkBlend) * 0.28;
      const s = state.talkBlend < 0.002 ? "0" : state.talkBlend.toFixed(3);
      if (s !== state.lastTalkStr) { state.lastTalkStr = s; els.talk.style.opacity = s; }
    }
    if (haloCtx && state.theme === "companion") drawCompanionHalo(haloCtx, els.halo.width, els.halo.height, state.t, state.smoothLevel, state.voiceState);
    else if (orbCtx && state.theme === "assistant") drawAssistantOrb(orbCtx, els.orb.width, els.orb.height, state.t, state.smoothLevel, state.voiceState);
  }
  state.rafId = requestAnimationFrame(tick);
}

window.__ovaStage = {
  setTheme(theme, { manual = false } = {}) {
    state.theme = theme;
    if (manual) state.manualLocked = true;
    syncLab(theme === "studio");
    ensureLoop();
  },
  setVoiceState(voiceState, label) {
    if (voiceState === "interrupted" && state.voiceState !== "interrupted") state.recoil = 1;
    state.voiceState = voiceState || "idle";
    if (label && els.cPill) els.cPill.textContent = label;
    if (label && els.aPill) els.aPill.textContent = label;
    ensureLoop();
  },
  setAudioLevel(n) { state.audioLevel = Math.max(state.audioLevel, Math.max(0, Math.min(1, Number(n) || 0))); },
  onPersonaSelected(id) {
    if (state.manualLocked) return null;
    return COMPANION_PERSONAS.has(id) ? "companion" : ASSISTANT_PERSONAS.has(id) ? "assistant" : null;
  },
  triggerBlink,
  setLabOpen,
};

if (els.card) {
  const stage = els.card.closest(".companion-stage");
  stage?.addEventListener("pointermove", (e) => {
    const r = stage.getBoundingClientRect();
    els.card.style.setProperty("--tilt-x", `${(-(((e.clientY - r.top) / Math.max(1, r.height) - 0.5) * 9)).toFixed(2)}deg`);
    els.card.style.setProperty("--tilt-y", `${((((e.clientX - r.left) / Math.max(1, r.width) - 0.5) * 11)).toFixed(2)}deg`);
  });
  stage?.addEventListener("pointerleave", () => {
    els.card.style.setProperty("--tilt-x", "0deg");
    els.card.style.setProperty("--tilt-y", "0deg");
  });
}

els.labBtn?.addEventListener("click", () => els.lab && setLabOpen(!els.lab.open));
document.addEventListener("visibilitychange", ensureLoop);
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "d" && els.lab) { e.preventDefault(); setLabOpen(!els.lab.open); }
});
const textBtn = $("#textToggleButton"), textInput = $("#textTurnInput");
textBtn?.addEventListener("click", () => {
  const open = document.body.dataset.textInputOpen === "true";
  document.body.dataset.textInputOpen = open ? "false" : "true";
  textBtn.setAttribute("aria-pressed", open ? "false" : "true");
  if (!open && textInput) setTimeout(() => textInput.focus(), 60);
});

scheduleBlink();
syncLab(state.theme === "studio");
ensureLoop();
