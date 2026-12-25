/**
 * Turn-scoped WebAudio PCM16LE playback scheduler with zero-dirty-frame barge-in cancellation.
 */

export function createAudioPlayer({
  getContext,
  isConnected,
  sendJson,
  isTurnLlmFinal,
  onAudioScheduled,
  onSpeaking,
  onSynthesizingNext,
  onCompleted,
}) {
  const sourcesByTurn = new Map();
  const nextTimeByTurn = new Map();
  const startTimersByTurn = new Map();
  let finishTimer = null;

  function clearFinishTimer() {
    if (finishTimer) {
      window.clearTimeout(finishTimer);
      finishTimer = null;
    }
  }

  function scheduleCompletionCheck(delayMs = 420) {
    clearFinishTimer();
    finishTimer = window.setTimeout(() => {
      finishTimer = null;
      if (sourcesByTurn.size === 0 && isTurnLlmFinal()) {
        onCompleted();
      }
    }, delayMs);
  }

  function cancelTurn(turnId) {
    clearFinishTimer();
    const sources = sourcesByTurn.get(turnId) || new Set();
    sourcesByTurn.delete(turnId);
    nextTimeByTurn.delete(turnId);
    const timers = startTimersByTurn.get(turnId) || new Map();
    startTimersByTurn.delete(turnId);
    for (const timer of timers.values()) window.clearTimeout(timer);
    for (const source of sources) {
      try { source.stop(); } catch (_) { /* already stopped */ }
    }
  }

  function cancelAll() {
    for (const turnId of sourcesByTurn.keys()) cancelTurn(turnId);
  }

  function schedule(message) {
    const context = getContext();
    if (!context || context.state === "closed") return;
    onAudioScheduled();
    clearFinishTimer();

    const binary = atob(message.payload);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    const view = new DataView(bytes.buffer);
    const sampleCount = bytes.byteLength / message.sample_width;
    const frameCount = sampleCount / message.channels;
    const buffer = context.createBuffer(message.channels, frameCount, message.sample_rate);
    for (let ch = 0; ch < message.channels; ch += 1) {
      const output = buffer.getChannelData(ch);
      for (let f = 0; f < frameCount; f += 1) {
        output[f] = view.getInt16((f * message.channels + ch) * 2, true) / 32768;
      }
    }

    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);

    const sources = sourcesByTurn.get(message.turn_id) || new Set();
    sources.add(source);
    sourcesByTurn.set(message.turn_id, sources);

    const startAt = Math.max(context.currentTime + 0.02, nextTimeByTurn.get(message.turn_id) || 0);
    nextTimeByTurn.set(message.turn_id, startAt + buffer.duration);

    const timers = startTimersByTurn.get(message.turn_id) || new Map();
    const timer = window.setTimeout(() => {
      timers.delete(message.frame_id);
      if (isConnected() && sourcesByTurn.get(message.turn_id)?.has(source)) {
        sendJson({ type: "playback_started", turn_id: message.turn_id, frame_id: message.frame_id });
      }
    }, Math.max(0, (startAt - context.currentTime) * 1000));
    timers.set(message.frame_id, timer);
    startTimersByTurn.set(message.turn_id, timers);

    onSpeaking();
    source.addEventListener("ended", () => {
      const active = sourcesByTurn.get(message.turn_id);
      if (!active?.has(source)) return;
      active.delete(source);
      const activeTimers = startTimersByTurn.get(message.turn_id);
      if (activeTimers?.has(message.frame_id)) {
        window.clearTimeout(activeTimers.get(message.frame_id));
        activeTimers.delete(message.frame_id);
      }
      if (active.size === 0) {
        sourcesByTurn.delete(message.turn_id);
        nextTimeByTurn.delete(message.turn_id);
        startTimersByTurn.delete(message.turn_id);
        if (isTurnLlmFinal()) scheduleCompletionCheck(420);
        else onSynthesizingNext();
      }
      if (isConnected()) {
        sendJson({ type: "playback_ack", turn_id: message.turn_id, frame_id: message.frame_id });
      }
    });
    source.start(startAt);
  }

  return {
    schedule,
    cancelTurn,
    cancelAll,
    clearFinishTimer,
    scheduleCompletionCheck,
    hasActivePlayback: () => sourcesByTurn.size > 0,
  };
}
