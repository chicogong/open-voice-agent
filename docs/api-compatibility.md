# API compatibility for the `0.x` line

Open Voice Agent is pre-1.0 software. This policy makes experimentation
predictable without presenting the current Python facade as stable.

## Supported entrypoints

- The `ova` command and its documented subcommands are the primary supported
  interface.
- Symbols exported from `open_voice_agent` and `open_voice_agent.runtime` are
  public experimental Python API.
- Provider implementations in `open_voice_agent.asr`, `.llm`, and `.tts` are
  public only when named in the provider documentation.
- Any other module path is internal and may change without a compatibility
  shim.

## Versioning rules

- Patch releases within one minor line preserve documented CLI flags, public
  import paths, and runtime semantics except for security or correctness fixes.
- A minor release may make a breaking experimental API change only when the
  changelog names the old and new surface and provides a migration example.
- A removed public Python name receives at least one minor release of a
  compatibility import or a deprecation warning unless keeping it would be
  unsafe.
- Provider capability fields, cancellation meaning, playback accounting, and
  privacy defaults cannot change silently.
- Browser protocol compatibility is governed separately by the versioned rules
  in [Protocol](protocol.md); a Python package version does not override those
  wire rules.

## Current compatibility aliases

- `ASRProvider` remains an alias for the batch `UtteranceASRProvider`; new code
  should use the explicit name.
- `StreamingTurnCoordinator` remains a compatibility wrapper around
  `AgentSession` for the `0.1.x` line. New code should construct
  `AgentSession` with `AgentSessionConfig` and `AgentProviders`.
- `SessionRuntime` retains the batch-ASR input boundary while browser, replay,
  and new integrations use `AgentSession`.

## Change checklist

Every public-surface change must update exports, typing, English and Chinese
usage documentation, contract tests, and the changelog. A change to turn
identity, cancellation, stale-output rejection, event ordering, privacy, or
playback truth also requires an explicit compatibility review.

This policy is an engineering commitment for releases made from this
repository. It is not a claim that the `0.x` API is frozen.
