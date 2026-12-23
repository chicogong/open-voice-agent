# Desktop Guide validation · 2026-12-23

Development branch based on b7a5e90. Apple Silicon, macOS 27.2.1, Swift 6.4.4. Local ad-hoc build. No public release. See [user guide](desktop-guide.md) and [quality targets](desktop-strategy.md).

## Build 3 · single click

The practice test activates Preview through the confirmation control, runs “帮我点设置” through the direct command path and checks Stop invalidation. The controlled external test uses a separate AppKit process. A static Export label produced no action. Preview was disabled after highlighting and the stale click was rejected. Re-enabling and locating it again permitted a single AXPress. The fixture reported success by changing its window title to “Preview received”, independently read via ScreenCaptureKit. The offer was consumed before a second confirmation. No real user application was modified. The test process had Accessibility access. The installed app needs its own authorization.

## Build 5 · reuse verification

The local 0.5.0 (5) candidate passed signature checks and [pinned-source verification](desktop-upstreams.md), including the bundled notices. Native checks were run on the assembled app outside the source tree.

| Case | Result | Boundary |
| --- | --- | --- |
| Mini bar | 520 × 208 → 352 × 48 → original frame and draft. Stop cleared the active flag. Caption displayed the full Export label. | Native panel rendering, simulated running flag, plus separate continuous audio replay. |
| Display geometry | Negative screen origins, top edge selection, clamping, missing display, arrow at two corners and center passed. | Synthetic geometry. No physical second display was required. |
| Stop intent | 8 stop phrases and 7 non-stop inputs passed, including a quoted command. | Text-level rule tests. Speech recognition may transcribe the words differently. |
| Continuous speech | Five synthesized utterances entered the local worker. Two native targets and the final stop were verified in compact mode. The microphone indicator switched back to off. | PCM replay. No new live recording. |
| Vision | Local OCR identified the fixture in 379 ms. The Qwen model run took 2097 ms to first pointer. Chinese follow-up, cancellation and movement checks passed. | Single-run data on a synthetic window. |
| Compatibility | Standalone overlay compiled. Separate-process native click and disabled-target checks passed. Python 3.11 suite passed 414 with 11 opt-in skips, coverage 90.01%. | No new three-application run or full upstream application test. |

## Build 4 · three-application acceptance

Tested on macOS with Stage Manager. To reproduce, run `XIAO_TEST_VOICE=1 XIAO_AI=1 companions/macos-overlay/Scripts/test-real-apps.sh` from a trusted terminal. The test brings real windows to the foreground. Do not interact until it finishes unless testing takeover. It requires the installed worker, Tingting, ffmpeg, Chrome and local Ollama with qwen3:4b-instruct. Omit both variables to test just the deterministic sequence. Fixtures have a random identifier, an isolated Chrome profile and disposable documents. The script attempts to close only these windows and leaves the fixture directory for inspection.

- Chrome displayed a local HTML page. Preview then Next changed the title to the expected completion state. The second button explicitly records failure for the wrong order.
- TextEdit accepted “小O Test 42” in the blank file. The test checked all ten characters via AX and checked that another input could not overwrite the existing content. No save action was requested. Disk content is not an acceptance criterion.
- Preview opened a generated ten-page PDF. The main vertical scroll value moved from 0% to 15% and then 30%. The AX page title changed separately. The sidebar was not the scroll target.
- Two replay runs injected synthesized “请停止说话” after the first verified scroll. Cancellation was observed at approximately 257 and 238 ms from the start of paced PCM, including polling. The pending write was suppressed and the field was read back empty. These are not microphone latency percentiles. Manual takeover also cancelled runs before step one.
- The final controlled run used the same plan review button and app implementation compiled with a test entrypoint. A near-example natural-language request was expanded by local Qwen. The test required an exact match to the four expected operations before triggering the button. These checks do not demonstrate general planning accuracy. The installed bundle needs separate macOS permissions.

## Build 2 · duplex checks

- Native smoke now covers bilingual matching, repeated-label clarification, left/right disambiguation, conservative OCR refinement and a three-button practice window. Its close action is required to stop listening.
- Run `companions/macos-overlay/Scripts/duplex-replay.sh` with ffmpeg and the system Tingting voice. The native app consumes five synthetic commands over one 48 kHz stream. It checks both Export and Settings in AppKit coordinates and verifies that the final spoken stop closes the worker. “停一下” was transcribed as “听一下” on this voice, so both pause the answer.
- An explicit `--audio-check` opens the default microphone and plays a short prompt. Only use with permission. It does not save input, forward user audio to a provider or print transcript content. The optional OVA_INTERRUPT_PCM supplies a mono PCM16 synthetic interruption at the fallback input rate if no earlier speech interrupted the player. The injected stream temporarily substitutes for microphone bytes. It is not a human speaking test.
- On the development Mac, the built-in microphone and USB output failed voice-processing initialization with Core Audio -10875. Standard I/O fallback ran at 44.1 kHz. In a development build, 77 microphone packets arrived, the player clock advanced, and 38 non-silent mixer buffers were observed. A synthetic command reached onset detection in 188 ms. The last non-silent mixer callback was 103 ms after detection. Recognition confirmed cancellation 735 ms after detection. These are single-run callback measurements, not speaker latency or population percentiles.
- Python 3.11 suite: 414 passed, 11 opt-in skips, 90.01% branch-inclusive coverage. Ruff and mypy passed. The following build 1 baseline is retained separately.

## Repeat the native test

```bash
uv sync --frozen --extra llm --extra dev --extra test
.venv/bin/ova desktop --smoke --long
```

The smoke runner uses a self-owned 660×360 AppKit window, never requests microphone input and exits after its checks. Only the fixture with Export and Settings is eligible for capture. When the two [model variables](desktop-guide.md) are present, smoke mode automatically sends this synthetic fixture to the configured service. Unset them for a local-only run. Use a logged-in Mac desktop. Keep the fixture visible. No user typing is needed.

| Check | Evidence | Limit |
| --- | --- | --- |
| Native capture → Vision OCR → marker | 393 ms in the final long run. Export center inside its known rectangle. Window visible and ignores mouse events. | Warm system models. Cold compilation of the Vision model took tens of seconds on first use. |
| Still frame | Fresh submit after 31 seconds rendered Export. Browser buffer regression separately covers refresh, expiry, out-of-order duplicate and clear. | No claim about continuous video. |
| Model turn | Qwen3.5-4B-FP8 via AgentSession, 1369 ms to first marker on this run. Chinese Export request and “那设置呢？” both hit the expected rectangles using the actual overlay transform and submitted history. | Two controls on one fixture. Single-run timings, not percentiles or end-of-speech latency. |
| Cancellation and drift | Immediate cancel and in-flight worker cancellation left no pointer or saved turn. Moving the window removed a visible marker. Missing OCR label abstained. Synthetic changed target pixels failed the stability check. | Does not establish zero errors in other applications. |
| Speech | System Mandarin synthesizer wrote 57,202 PCM frames to memory. | No physical speaker or microphone assessment. |
| Browser | Headless Chromium passed three mock turns and a separate bundled WAV → Silero → X-ASR → Ollama qwen3:4b-instruct → Kokoro run with playback acknowledgements. | Browser automation used an available Chromium headless build. Separate from desktop dictation. |

## Cross-process check

Run `make -C companions/macos-overlay smoke-external` from a terminal with existing screen capture access. This test checks permission before spawning a separate, nonactivating AppKit process. It selects only the fixture PID and exact title. OCR runs locally. The measured ring center (456, 118.976) in window coordinates landed within the Export rectangle (365, 80, 180, 62), including the title-bar offset. An earlier 12-second fixture expired during cold recognition and the result was rejected. The final test allows up to 80 seconds for the fixture. This exercises cross-process capture and mapping without testing the interactive menu or arbitrary third-party apps.

## Short-command ASR regression

The X-ASR browser adapter discarded a final syllable on all eight tightly trimmed Tingting commands at 320 ms of internal decoder tail padding. Exact matches were 0/8, 4/8, 8/8, 8/8 and 8/8 at 320, 480, 640, 800 and 1070 ms respectively. Use the first complete setting (640 ms). These are synthetic samples from one voice. Extra zeros add decoding work without an equivalent wall-clock sleep.

```bash
uv sync --frozen --extra dev --extra test --extra asr
OVA_ASR_MODEL_DIR=.models/x-asr OVA_COMMAND_REGRESSION=1 \
  OVA_ASR_SAMPLE=src/open_voice_agent/browser/sample-question.wav \
  .venv/bin/pytest -q tests/model/test_sherpa_asr.py
```

Requires the X-ASR model files, macOS Tingting and ffmpeg. Both model tests passed. The main Python 3.11 quality run passed 412 tests, skipped 11 opt-in tests and measured 90.09% Python coverage. Swift is outside this percentage. Ruff, mypy, documentation, privacy checks and source/wheel build are independent gates.

## Before declaring v0.4 accepted

On a fresh user profile, test first-launch permissions, denial and restart, hotkey conflicts, real Mandarin/English microphone input, speaker interruption, Bluetooth, application switching during inference, window resizing, multiple displays and full-screen spaces. Use disposable documents. Confirm that a user can return to work without focus loss. Run the [100-task evaluation](desktop-strategy.md) before making accuracy or competitor comparisons. Signing, notarization and release remain separate work.

## Installation checks · build 2

- Verified ad-hoc signature, bundle version and icon. Local worker and model files live outside the worktree. The installed executable recognized all five sample phrases from PCM when launched outside the checkout without source environment variables.
- The installed quick run passed local OCR, model localization, cancellation, drift and all three practice targets. A later installed long run stopped on the 31-second visibility check with a system prompt overlapping the fixture. The unobstructed development long run passed the 31-second refresh, two spoken markers and spoken stop. The separate titled process was retested off-center and hit (456.6, 118.976) within the expected control.
- A Launch Services microphone request did not return during the attended test window. The waiting diagnostic was terminated to avoid delayed listening. The development executable captured real microphone buffers and produced non-silent mixer output. The installed app still requires user authorization for interactive microphone capture. Physical speaker output and human barge-in are unverified.

## Build 4 installation

The installed 0.5.0 (4) bundle passed ad-hoc signature verification and the long native check from outside the source directory, including 31-second idle refresh, synthetic continuous speech, vision follow-up, cancellation, moving-window rejection and practice controls. An earlier development run failed at the final practice visibility check and the short and installed long reruns passed. The separate AX smoke test rejected a disabled control and verified a successful press by its changed title. Python 3.11 tests reported 414 passed and 11 opt-in skips with 90.01% coverage. These figures do not cover Swift. No public release was created.
