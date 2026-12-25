# Desktop Guide · open-source reuse review

**Build 8 desktop update.** [Assistant-first product direction and acceptance](assistant-build8.md) · [Nine upstream implementations and reuse decisions](assistant-research.md). Earlier entries retain their original scope.

**Build 5 update.** Direct imports and adaptations are tracked in the [pinned source inventory](desktop-upstreams.md). Earlier sections below record the selection history.

Reviewed upstream repositories on 2026-12-23. These are integration candidates, not installed dependencies or measured speedups. Licenses below are repository labels. Check the selected commit, model weights, redistributed binaries and notices independently before bundling.

| Project and repository license | Where it fits | Decision and acceptance test |
| --- | --- | --- |
| [KeyboardShortcuts](https://github.com/sindresorhus/KeyboardShortcuts) · MIT | User-configurable global shortcut | First small Swift package to evaluate if collisions recur. Compare remapping, persistence and conflict handling against the current fixed Carbon shortcut. |
| [WhisperKit / Argmax](https://github.com/argmaxinc/argmax-oss-swift) · MIT | Apple Silicon speech recognition | First ASR fallback candidate when system Mandarin dictation is unavailable. Test bilingual labels, final syllables, real-time factor, download size, cold start and memory on the same clips as X-ASR. Keep model downloads opt-in. |
| [FluidAudio](https://github.com/FluidInference/FluidAudio) · Apache-2.0 | Swift Core ML audio and voice activity detection | Compare endpoint timing on pauses, background speech and barge-in. Verify the particular model's Mandarin coverage. Keep turn policy in the runtime. |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) · MIT | Reproducible offline baseline | Run the CLI on the benchmark set using a multilingual model. Measure CPU cost and trailing-word errors before considering a packaged library. |
| [AXSwift](https://github.com/tmandry/AXSwift) · MIT | v0.5 structured element discovery | Prototype a read-only resolver behind an optional permission gate. Measure title, role and rectangle coverage in AppKit, browsers and Electron. Revalidate before any separately authorized action. |
| [Peekaboo](https://github.com/openclaw/Peekaboo) · MIT | External macOS comparison / MCP | Benchmark the same fixture via its CLI. Keep input-capable tools out of Guide. Compare target accuracy and permission footprint before considering an Assist adapter. |
| [Cua](https://github.com/trycua/cua) · MIT | Isolated desktop testing | Reproduce window moves, cancellation and focus races in a disposable environment for Assist. Score on real hardware separately. Avoid adding virtualization to the end-user install. |
| [Screenpipe](https://github.com/screenpipe/screenpipe) | Historical desktop context | Defer. Continuous logging changes Guide's question-triggered capture model. Any history experiment needs separate retention controls and license review. |

## Integration boundary

Keep ScreenCaptureKit, Vision OCR, AppKit and on-device Speech as the self-contained first path. Reuse this repository's AgentSession, OpenAICompatibleLlm, ScreenPoint and overlay canvas for opt-in vision. No new third-party Python or Swift dependency is needed for the basic guide.

Start evaluation with 30 utterances (10 Mandarin, 10 mixed technical terms, 10 corrections), both with and without a trailing pause. For structured grounding, reuse the [100-task plan](desktop-strategy.md). Adopt a dependency only after measuring the same inputs and reporting regressions, binary size, platform floor and permission changes. Use adapters so that disabling the experimental component restores the native baseline.

## Source-level review · build 3

- [Peekaboo ClickService, ac170818](https://github.com/openclaw/Peekaboo/blob/ac170818de0c06ef614b164d2e5bb3c7dfa156e6/Core/PeekabooAutomationKit/Sources/PeekabooAutomationKit/Services/UI/ClickService.swift#L181-L230) checks identity and rejects stale targets. Its [snapshot checks](https://github.com/openclaw/Peekaboo/blob/ac170818de0c06ef614b164d2e5bb3c7dfa156e6/Core/PeekabooAutomationKit/Sources/PeekabooAutomationKit/Services/UI/ClickService.swift#L456-L510) informed the split between proposing and dispatching an action.
- [AXSwift UIElement, e18a1845](https://github.com/tmandry/AXSwift/blob/e18a18453d135ad45809a384ee5139e05ea52def/Sources/UIElement.swift#L488-L590) wraps hit testing, enumeration of supported actions and AX action execution. The native implementation uses the macOS APIs directly. Neither library is bundled.

[Click.swift](../companions/macos-overlay/Guide/Click.swift) binds a six-second offer to one turn, process, window rectangle, point, image sample and button. Confirmation consumes it before awaiting another snapshot. The app rechecks the selected window, visible pixels and AX button identity, enabled state, role, title, frame and press capability. The click is a single AXPress request. Only the app-owned exercise permits direct voice commands.

## Autonomous mode · Build 4

Source review of Skydive alternatives on 2026-12-23. These links pin the inspected revisions. No upstream runtime or source was vendored.

| Source | Mechanism studied | Xiao O implementation |
| --- | --- | --- |
| [Freefall input interruption](https://github.com/walidboulanouar/freefall/blob/5eacc6ac6225f3ae2a6d122ddeb70dbf8dff1f9d/src/freefall/act/interrupt.py) | Observe real user input and cancel execution. | Global mouse, key and scroll monitor only while executing. Stop on voice onset and clear pending work. |
| [OpenSkydive executor](https://github.com/Anil-matcha/open-skydive/blob/ccca46659947037fbd21566807e83c683329b83c/app/Sources/OpenSkydiveClient/Executor.swift#L49-L99) | Separate planning and dispatch, distinguish guide and acting modes, inspect the target process. | Explicit opt-in, one plan review and verified AX operations. No coordinate click or keystroke fallback. |
| [OpenSky input guard](https://github.com/saadkamal/opensky/blob/841e939370745919cfcafa5df545ac159dd1b44d/app/input-guard.js#L12-L44) | Bound pointer motion and distinguish user intervention. | Stop when the pointer moves 28 points from its starting position. No simulated pointer. |
| [DiveSky local planner](https://github.com/pvasylets/DiveSky/blob/b47f58d1803210494dab5cf9ad069bfbcd09bb76/Sources/DiveSky/LocalPlanner.swift#L7-L58) | Typed operation proposals and local inference. | Deterministic grammar first. Optional local Ollama inference sees the request and slot count. Window contents stay out of its prompt. Check proposals before showing them for approval. |

A static reviewed sequence is less adaptive than replanning after each action. Each step resolves fresh controls, checks the front window and reads a postcondition. When a result is ambiguous, stop and let the user decide. The app cannot infer that an arbitrary business transaction succeeded.
