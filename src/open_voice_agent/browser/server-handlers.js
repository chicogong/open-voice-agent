/**
 * Browser WebSocket server-message dispatch handlers (native ES module, zero build step).
 * Encapsulates O(1) protocol v1 message handling for voice, tools, vision, interpreter,
 * playback telemetry, and latency breakdown updates.
 */

export function createServerHandlers({
  protocolVersion,
  turnActionLabels,
  elements,
  audioCapture,
  audioPlayer,
  vision,
  getSocket,
  getActivePersona,
  getActiveMode,
  getTurnHasAudio,
  setTurnHasAudio,
  setTurnLlmFinal,
  activeToolCalls,
  incrementBargeIn,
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
}) {
  const handlers = {
    ready(message) {
      if (message.protocol_version !== protocolVersion) {
        setError(`协议版本不兼容：浏览器需要 v${protocolVersion}。`);
        getSocket()?.close(1002, "protocol version mismatch");
        return;
      }
      const persona = getActivePersona();
      setConnection("正在监听", true);
      if (elements.conversationTitle) elements.conversationTitle.textContent = `正在和 ${persona.name} 对话`;
      elements.sampleRate.textContent = `${message.input.sample_rate.toLocaleString()} Hz`;
      if (elements.orbTag) elements.orbTag.textContent = `采集 ${Math.round(message.input.sample_rate / 1000)} kHz → 16 kHz 推理`;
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
        ? timeAwareGreeting(persona)
        : "使用 --llm 启动服务后，回答会逐字出现在这里。";
      audioCapture.activateMicGraph();
    },

    persona_updated(message) {
      if (message.persona) updatePersonaUi(message.persona, { resetGreeting: true });
    },

    vad_config_updated(message) {
      const parts = [];
      if (Number.isFinite(message.end_silence_ms)) parts.push(`静默 ${message.end_silence_ms}ms`);
      if (Number.isFinite(message.min_barge_in_frames)) parts.push(`打断帧 ${message.min_barge_in_frames}`);
      if (typeof message.dynamic_silence_enabled === "boolean") {
        parts.push(message.dynamic_silence_enabled ? "动态静默开" : "动态静默关");
      }
      if (typeof message.interruptible === "boolean") {
        parts.push(message.interruptible ? "可打断" : "不可打断");
      }
      const summary = parts.join(" · ") || "参数已同步";
      if (elements.vadConfigStatus) {
        elements.vadConfigStatus.textContent = summary;
        elements.vadConfigStatus.classList.add("is-synced");
      }
      appendSafeEvent("event-tool-done", "VAD", "VAD 热更新已生效", summary);
    },

    mode_updated(message) {
      applyModeUi(message.mode, message.source_lang, message.target_lang);
    },

    translation(message) {
      if (getActiveMode() !== "interpreter") applyModeUi("interpreter", message.source_lang, message.target_lang);
      const isPre = Boolean(message.is_pre_translation);
      const latency = Number.isFinite(message.latency_ms) ? `${Math.round(message.latency_ms)} ms` : "";
      if (elements.liveTranslation) elements.liveTranslation.textContent = message.translated_text || "—";
      if (elements.translationBadge) {
        elements.translationBadge.textContent = (isPre ? `预译中 ${latency}` : `已定稿 ${latency}`).trim();
        elements.translationBadge.classList.toggle("is-pre", isPre);
        elements.translationBadge.classList.toggle("is-final", !isPre);
      }
      appendSafeEvent(
        isPre ? "event-backchannel" : "event-tool",
        `UTT ${message.utterance_id}`,
        isPre ? `预翻译 · ${message.target_lang}` : `定稿译文 · ${message.target_lang}`,
        `${message.translated_text} (${latency || "cache"})`,
      );
    },

    level(message) {
      elements.probability.textContent = message.probability.toFixed(3);
      elements.duration.textContent = `${(message.audio_duration_ms / 1000).toFixed(2)} s`;
      elements.vadState.textContent = message.state;
      elements.energy.textContent = `${message.energy_dbfs.toFixed(1)} dBFS`;
      window.__ovaStage?.setAudioLevel((message.energy_dbfs + 55) / 45);
    },

    vad_event(message) {
      addEvent(message);
      if (message.event === "speech_start" && vision.isSharing()) vision.captureNow(true);
    },

    screen_highlight(message) {
      vision.showHighlight(message.x, message.y, message.label || "");
    },

    vision_status(message) {
      vision.handleStatus(message);
    },

    transcript(message) {
      if (!message.is_final) {
        elements.liveTranscript.textContent = message.text;
        return;
      }
      setTurnLlmFinal(false);
      setTurnHasAudio(false);
      audioPlayer.clearFinishTimer();
      const text = message.text || "（未识别到文字）";
      appendHistoryLine(elements.transcriptList, `${(message.at_ms / 1000).toFixed(2)}s`, text);
      elements.liveTranscript.textContent = text;
      setVoiceState("thinking", "正在理解");
    },

    assistant(message) {
      const persona = getActivePersona();
      setTurnLlmFinal(Boolean(message.is_final));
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
      if (getTurnHasAudio() || audioPlayer.hasActivePlayback()) {
        setVoiceState("speaking", `${persona.name} 正在说`);
      } else {
        setVoiceState(message.text ? "speaking" : "thinking", message.text ? `${persona.name} 正在回答` : "正在思考");
      }
      if (!message.is_final) return;
      const finalText = message.text || "（模型未返回文字）";
      appendHistoryLine(elements.assistantList, `TURN ${message.turn_id}`, finalText);
      elements.liveAssistant.textContent = finalText;
      if (!audioPlayer.hasActivePlayback()) {
        if (elements.ttsStatus.classList.contains("enabled")) {
          if (getTurnHasAudio() || !message.text) {
            audioPlayer.scheduleCompletionCheck(420);
          } else {
            elements.ttsStatus.textContent = "正在合成首帧";
            setVoiceState("thinking", `${persona.name} 正在合成语音`);
            audioPlayer.scheduleCompletionCheck(15000);
          }
        } else {
          setVoiceState("listening", "继续听你说");
        }
      }
    },

    assistant_cancelled(message) {
      setTurnLlmFinal(true);
      setTurnHasAudio(false);
      audioPlayer.cancelTurn(message.turn_id);
      if (activeToolCalls.size > 0) {
        const names = Array.from(activeToolCalls.values()).map((entry) => entry.name).join(", ");
        activeToolCalls.clear();
        setToolCard({ state: "cancelled", title: "工具调用已取消", detail: `因用户打断中止：${names}` });
      }
      const total = incrementBargeIn();
      if (elements.bargeInCount) {
        elements.bargeInCount.textContent = `打断 ${total} 次`;
        elements.bargeInCount.classList.add("active");
      }
      if (elements.heroBargeIn) elements.heroBargeIn.textContent = `${total} 次`;
      appendSafeEvent("event-bargein", `TURN ${message.turn_id}`, "用户打断 (Barge-in)", "已取消当前生成与播放");
      elements.llmStatus.textContent = "已被新语音打断";
      if (elements.ttsStatus.classList.contains("enabled")) elements.ttsStatus.textContent = "播放已打断";
      elements.liveAssistant.textContent = "收到，你说，我听着呢。";
      setVoiceState("listening", "你说，我听着呢");
    },

    turn_decision(message) {
      const isInterrupt = message.action === "interrupt";
      const isBackchannel = message.action === "backchannel" || message.action === "ignore_echo";
      const cls = isInterrupt ? "event-bargein" : isBackchannel ? "event-backchannel" : "event-start";
      const turnLabel = message.turn_id != null ? `TURN ${message.turn_id}` : `${(message.decided_at_ms / 1000).toFixed(2)}s`;
      const actionLabel = turnActionLabels[message.action] || message.action;
      const detail = `${message.reason} · ${message.engine}`;
      appendSafeEvent(cls, turnLabel, `Smart Turn · ${actionLabel}`, detail);
      if (elements.heroTurnDecision) elements.heroTurnDecision.textContent = actionLabel;
      if (elements.heroTurnReason) elements.heroTurnReason.textContent = detail;
      if (elements.smartTurnText) elements.smartTurnText.textContent = `Smart Turn · ${actionLabel}`;
      if (elements.smartTurnBadge) {
        elements.smartTurnBadge.classList.toggle("decision-bargein", isInterrupt);
        elements.smartTurnBadge.classList.toggle("decision-backchannel", isBackchannel);
      }
    },

    tool_call(message) {
      const argsSummary = clipText(JSON.stringify(message.arguments || {}), 160);
      activeToolCalls.set(message.call_id, { name: message.name, argsSummary });
      setToolCard({ state: "running", title: `正在调用 ${message.name}`, detail: argsSummary });
      appendSafeEvent("event-tool", `TURN ${message.turn_id}`, `工具调用 · ${message.name}`, argsSummary);
    },

    tool_result(message) {
      activeToolCalls.delete(message.call_id);
      const outSummary = clipText(message.output || "", 160) || "（空返回）";
      const isErr = Boolean(message.is_error);
      setToolCard({ state: isErr ? "error" : "done", title: `${message.name} ${isErr ? "执行失败" : "返回结果"}`, detail: outSummary });
      appendSafeEvent(isErr ? "event-bargein" : "event-tool-done", `TURN ${message.turn_id}`, `工具${isErr ? "失败" : "返回"} · ${message.name}`, outSummary);
    },

    audio_frame: (message) => audioPlayer.schedule(message),

    playback_state(message) {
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
    },

    latency(message) {
      const d = message.durations_ms;
      const asrMs = Number.isFinite(d.asr_finalize_ms) ? Math.max(0, d.asr_finalize_ms) : 0;
      const llmMs = Number.isFinite(d.llm_ttft_ms) ? Math.max(0, d.llm_ttft_ms) : 0;
      const hasSentence = Number.isFinite(d.llm_first_sentence_ms) && Number.isFinite(d.llm_ttft_ms);
      const sentenceDelta = hasSentence ? Math.max(0, d.llm_first_sentence_ms - d.llm_ttft_ms) : 0;
      const ttsMs = Number.isFinite(d.tts_first_audio_ms) ? Math.max(0, d.tts_first_audio_ms) : 0;
      const playDelta = Number.isFinite(d.playback_start_ms) && Number.isFinite(d.server_first_audio_ms)
        ? Math.max(0, d.playback_start_ms - d.server_first_audio_ms)
        : 0;

      elements.asrLatency.textContent = formatLatencyMs(d.asr_finalize_ms);
      elements.llmLatency.textContent = formatLatencyMs(d.llm_ttft_ms);
      if (elements.sentenceLatency) elements.sentenceLatency.textContent = hasSentence ? formatLatencyMs(sentenceDelta) : "—";
      elements.ttsLatency.textContent = formatLatencyMs(d.tts_first_audio_ms);
      elements.playbackLatency.textContent = formatLatencyMs(Number.isFinite(d.playback_start_ms) ? playDelta : d.playback_start_ms);

      const vals = [asrMs, llmMs, sentenceDelta, ttsMs, playDelta];
      const stageSum = vals.reduce((acc, v) => acc + v, 0);
      const outputLatencyMs = audioCapture.getOutputLatencyMs();
      const rawE2eTotal = Number.isFinite(d.playback_start_ms)
        ? d.playback_start_ms
        : Number.isFinite(d.server_first_audio_ms)
          ? d.server_first_audio_ms
          : stageSum;
      const e2eTotal = rawE2eTotal > 0 ? rawE2eTotal + outputLatencyMs : 0;
      if (elements.outputLatency) elements.outputLatency.textContent = outputLatencyMs > 0 ? formatLatencyMs(outputLatencyMs) : "0 ms";
      if (e2eTotal > 0 && !message.interrupted) {
        const turnKey = message.turn_id ?? latencyHistory.size + 1;
        latencyHistory.set(turnKey, e2eTotal);
        const turnValues = Array.from(latencyHistory.values());
        const p50 = computePercentile(turnValues, 0.5);
        const p95 = computePercentile(turnValues, 0.95);
        if (elements.sessionPercentiles && p50 !== null && p95 !== null) {
          elements.sessionPercentiles.textContent = `${formatLatencyMs(p50)} / ${formatLatencyMs(p95)}`;
        }
        if (elements.turnCountMetric) elements.turnCountMetric.textContent = String(turnValues.length);
      }
      if (elements.latencyTotal) elements.latencyTotal.textContent = e2eTotal > 0 ? `总计 ${formatLatencyMs(e2eTotal)}` : "—";
      if (elements.heroLatency && e2eTotal > 0) elements.heroLatency.textContent = formatLatencyMs(e2eTotal);

      const segs = [elements.segAsr, elements.segLlm, elements.segSentence, elements.segTts, elements.segPlay];
      let offset = 0;
      segs.forEach((seg, idx) => {
        if (!seg) return;
        const w = stageSum > 0 ? (vals[idx] / stageSum) * 100 : 0;
        seg.setAttribute("x", offset.toFixed(2));
        seg.setAttribute("width", w.toFixed(2));
        offset += w;
      });
    },

    stopped(message) {
      elements.duration.textContent = `${(message.audio_duration_ms / 1000).toFixed(2)} s`;
      cleanup("已停止");
    },

    error(message) {
      setError(message.message);
      if (message.stage === "llm") elements.llmStatus.textContent = "LLM 错误";
    },
  };

  return function handleServerMessage(message) {
    handlers[message?.type]?.(message);
  };
}
