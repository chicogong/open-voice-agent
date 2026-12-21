# API compatibility for the `0.x` line

Open Voice Agent is pre-1.0 software. This policy defines what is public and
how changes are managed before `1.0.0`.

## Supported entrypoints

- The `ova` CLI (`info`, `demo`, `doctor`, `start`, `quickstart`, `browser`,
  `bench`, `vad`, `asr`, `llm`, `tts`, `replay`) is the primary user interface.
- Symbols exported from `open_voice_agent`, `open_voice_agent.runtime`, and
  `open_voice_agent.transport.config` (`BrowserServerConfig`) are public
  experimental Python API.
- Provider implementations in `open_voice_agent.asr`, `.llm`, and `.tts` are
  public when documented in [Provider contracts](providers.md).
- Any other module path is internal and may change without compatibility shims.

## Versioning rules

- Patch releases within one minor line preserve documented CLI flags, public
  import paths, and runtime semantics except for security or correctness fixes.
- During `0.x` pre-alpha development, deprecated wrappers are removed cleanly
  rather than accumulated; breaking changes update docs, examples, and tests in
  the same commit.
- Provider capability fields, cancellation semantics, playout-confirmed history
  reconciliation, playback accounting, and privacy defaults never change silently.
- Browser protocol compatibility is governed separately by the versioned rules
  in [Protocol](protocol.md).

## Removed pre-alpha shims

- `StreamingTurnCoordinator` (removed) — construct `AgentSession` via
  `AgentSession.from_config(...)` or use the high-level `VoiceAgent` facade.
- `SessionEmitter` (removed) — use `SessionEventSink`.
- `ASRProvider` (removed) — use `UtteranceASRProvider` for batch tests or
  `StreamingAsrProvider` / `AsyncStreamingAsrProvider` for live audio.
- Positional 13+ argument `run_browser_server(...)` (removed) — pass a typed
  `BrowserServerConfig` instance.

## Remaining explicit boundaries

- `SessionRuntime` retains the batch-ASR input boundary while browser, replay,
  `VoiceAgent`, and benchmark harnesses use `AgentSession` directly.

## Change checklist

Every public-surface change must update exports, strict typing, English and
Chinese READMEs, contract tests, and [API design](api-design.md). Changes to
turn identity, cancellation, stale-output rejection, event ordering, privacy,
or playback truth require explicit test coverage.
