# Xiao O Desktop Guide · v0.5 development preview

**Build 12** · [本机看屏、语音路径、真实应用验收与限制](assistant-build12.md)。当前安装版默认本机识别，L20 朗读。

**Build 11** · [真人外放基线和定位超时](assistant-build11.md)。

**Build 10** · [默认后台语音、语速、唤醒与测试边界](assistant-build10.md)。下文的旧版语音默认值仅作历史记录。

**Build 9** · [单框交互、语音指令与本机诊断](assistant-build9.md)。历史版本截图和操作说明见下文。

**Build 8 desktop update.** [Assistant-first product direction and acceptance](assistant-build8.md) · [Nine upstream implementations and reuse decisions](assistant-research.md). Earlier entries retain their original scope.

[Strategy](desktop-strategy.md) · [Validation](desktop-validation.md) · [Reuse review](desktop-reuse.md)

![Native panel rendered in the controlled Export fixture](assets/desktop-guide-panel.png)

## Mini bar and pointing · build 5

Choose **迷你** to keep the current session running in a 352 × 48 point bar. The left indicator shows microphone state, the center shows the target or task progress, and **停止** remains available. **展开** restores the original controls and draft. **隐藏** or ⌃⌥Space ends listening and cancels pending work. Reopening places an off-display panel on the pointer display. A curved arrow points to the ring without taking focus.

![Mini bar showing the located Export control](assets/desktop-mini.png)

Say “小O，马上停止”, “别再点了” or “please stop scrolling” to stop and close the microphone. “等一下” still interrupts the current answer while keeping the session open. Speech recognition must deliver the intended words for this distinction. Physical interruption can cancel pending actions before the final transcript is ready.

[Source inventory and license notices](desktop-upstreams.md) · [Guide arrow rendering](assets/desktop-arrow.png)

## Autonomous mode · build 4

1. Turn on **自主操作**. Allow Accessibility and Screen Recording when requested. For voice, grant microphone access. **开麦** stays off until selected.
2. Choose A with **选择窗口**. Add B or C using **＋ 窗口**. Choosing a new A resets the set. Use distinct window titles. Select on the current desktop.
3. Type or dictate a sequence such as “A 点击预览，再点下一步，B 输入「小O Test 42」，C 向下滚动”. Use Chinese punctuation and quote text containing commas. **本机 AI** optionally calls qwen3:4b-instruct on loopback Ollama for requests outside the grammar. This mode disables screenshot submission to the vision endpoint.
4. Review window titles, target labels and the exact proposed input. Press **执行** once for up to 12 steps. There is no unattended approval. External clicks use named navigation buttons. Only one unambiguous empty text field or the focused empty field accepts up to 500 characters. No password fields, clipboard, automatic Return or save. Scroll targets the widest supported scroll area.
5. Interrupt by speaking with the microphone on, clicking Stop, hiding the panel, moving the pointer, typing, clicking or scrolling in another app. Pending work is discarded. Previously dispatched effects remain. Check the application before resubmitting.

![Reviewed task on three controlled windows](assets/automation-plan.png)

Autonomous mode supports standard Accessibility controls. Custom canvases, ambiguous windows, unobservable results and unexpected focus changes can stop a plan. A changing site or document can require rebinding. This preview does not support arbitrary click targets, free-form desktop exploration, purchases, publishing, sending, deletion or login.

## Single-click guide mode · build 3

The **确认点击** control sits on the right above the input. It starts disabled. Open **练习** and say or type “帮我点预览” to activate the sample button. Asking “预览在哪里” only highlights it. Press **点击 Preview** within six seconds to try the confirmation path.

In another app, choose a visible window and ask for a named button. **授权点击** opens the macOS Accessibility permission request. Grant only if you want this feature and then locate the control again. Screen recording and Accessibility are separate permissions. In guide mode, external buttons require a manual confirmation. This preview recognizes standard buttons titled Preview, Settings, Preferences, Help or Search and their supported Chinese equivalents. Other controls remain **仅指引**. No automatic retry, synthetic mouse fallback or multi-step execution. A successful dispatch is not proof that an arbitrary application changed state.

## Installed duplex preview · build 2

Open XiaoO.app in your user Applications folder. The panel starts with its microphone closed and model transmission off. Use **练习** on macOS 14.4+ to open a private sample window, or **选择窗口** to pick an app. Choose **开麦** once. Ask “导出在哪里”, then interrupt with “那设置呢？”. Try “预览”. Say “等一下” to pause the response, or “停止” to close the microphone. The on-screen Stop, Hide, Quit and microphone controls work independently of recognition. The shortcut ⌃⌥Space also hides the panel and ends capture.

The installed runtime runs Silero and X-ASR locally on a bounded PCM pipe. It listens through visual inference and playback. Speech onset pauses the player. New words cancel the old response. An echo or a short acknowledgement can resume it. Input ends after three minutes without a detected voice onset. Continuous listening can pick up nearby conversations. Keep **视觉模型** off for local matching. When enabled, recognized questions can send new selected-window snapshots to the configured provider during the session.

Local matching supports bilingual control names and directional hints such as “右边的导出”. An ambiguous result asks for clarification. In model mode a nearby unambiguous matching OCR label can refine the model point. The system first attempts voice-processing I/O. If the device pair cannot initialize, it retries standard audio I/O with text-based echo filtering. Headphones can reduce false interruptions on that path.

### Reproduce a developer install

From the repository root with uv, Swift, the pinned Silero model and X-ASR files available in `.models`, run `companions/macos-overlay/Scripts/install-local.sh`. Set OVA_GUIDE_AUDIO to override the source model directory. Supply OVA_GUIDE_URL and OVA_GUIDE_MODEL only for a trusted loopback service. The installer refuses to overwrite an existing app. It uses an isolated Python environment and model copies under `~/Library/Application Support/XiaoO`. Keep the uv-managed Python installation available. This is an ad-hoc signed local preview, not a distributable package.

## Try from source on a Mac

macOS 14+, Xcode command line tools and a source checkout. The smoke fixture uses macOS 14.4+. The PyPI 0.3 package does not contain this Mac app.

```bash
uv sync --frozen --extra llm
.venv/bin/ova desktop
```

For text matching and one-shot system dictation, `make -C companions/macos-overlay guide` also builds a standalone ad-hoc-signed `companions/macos-overlay/.build/XiaoO.app`. The basic guide does not require Accessibility. Autonomous mode does.

1. Click **选择窗口**. Allow Screen Recording for the app or launching terminal if macOS requests it, then restart if needed. Select a visible window and keep it unobstructed. Opening the selector again clears the previous binding.
2. Enter a visible label such as **Export** and press Return. Vision recognizes Chinese and English labels locally. Use the full visible name. If the target is missing or ambiguous, narrow the request. Labels shorter than two characters and icon-only buttons are poor OCR targets.
3. Click **说话** for a single Mandarin question. This requires microphone and Speech authorization plus on-device Mandarin recognition. Pause for about 1.35 seconds after the last partial transcript or click **发送**. Recording has a 15-second limit. Toggle **朗读** for system speech.
4. The marker passes pointer events through and expires after about six seconds. Drag the panel by its background. **停止** clears speech, pending results and previous Q&A. **⌃⌥Space** or the menu-bar item toggles the panel. Hiding also stops the turn. **退出** quits.

## Optional model guidance

```bash
export OVA_GUIDE_URL=http://127.0.0.1:18303/v1
export OVA_GUIDE_MODEL=Qwen/Qwen3.5-4B-FP8
.venv/bin/ova desktop
```

These are example settings. Provide your own OpenAI-compatible vision endpoint with streaming chat completions, normalized top-left 0–1000 coordinates and JSON output. Supply OVA_GUIDE_KEY through the environment if required. A loopback URL may forward to another machine. Confirm the destination and retention policy before enabling **视觉模型**. The normal UI starts in OCR mode and asks before enabling transmission.

Ask “请帮我找到导出按钮”, then “那设置呢？”. A single isolated Python worker runs AgentSession for each model turn. The native panel passes the latest question, the last successful Q&A and one selected-window JPEG, with a 1280-pixel long edge and 288 KiB size cap. A second local snapshot checks for visible changes before display. The app does not save window captures or microphone audio. Closing a worker stops local delivery but cannot revoke data already sent.

## Known boundaries

Window selection enumerates visible window metadata. Only the selected window is captured on a question. Target validation compares window ID, PID, bounds, z-order and sampled grayscale differences. This is heuristic and can miss tiny updates or translucent overlays. After drawing, the guide monitors window visibility and geometry, not continuous in-window content. Ask again after navigation. Guide mode never types or runs a sequence. The optional single-button click uses the checks above.

A plain source build without the audio worker uses one-shot Speech dictation. To enable continuous mode from source, sync the asr, vad and llm extras and point OVA_GUIDE_AUDIO at the model directory when running the desktop CLI. Native playback does not yet produce word-level playback acknowledgements. A fixed shortcut can conflict with other apps. Use the menu bar in that case. Keep the terminal open for the CLI launch.

## Build 6 duplex diagnostics

The panel reports 系统消回声 when macOS voice processing is active. If the IO unit cannot start, 小O releases that graph and retries once with 软件抑回声. This fallback pairs the mic with queued 24 kHz synthesized audio, searches for correlated playback over eight 32 ms frames and subtracts the estimated leakage before Silero. It is a single-path estimate. Device drift, clipping and room reflections can still interrupt playback. The reference follows pause and cancellation. Microphone samples remain local. Change routes with listening off, then reopen the mic.

The desktop worker now uses a 96 ms onset window and 320 ms silence endpoint. A longer pause can split a sentence. A playback tail is measured from the end of speech. A new word can cancel the response after the initial pause. Both 嗯 and 嗯嗯 can resume playback. The click and scroll delay is 80 ms, with 250 ms retained before typing. Already dispatched operations cannot be undone.

Use a separate duplex-b6 runtime with this build. Keep duplex-040b2 intact for Build 5. For a local comparison run Scripts/compare-duplex.py with Python and NumPy, passing the five synthetic utterances from Scripts/duplex-replay.sh and a separately synthesized 帮我找设置 clip, both raw 48 kHz mono signed 16-bit little-endian with trailing silence. The script prints synthetic transcripts, so never use private recordings. It models a 90 ms delay and one-third amplitude. Compare the echo-only, overlap and clean results separately.

Run the installed executable with --audio-check only with consent for short microphone use and playback. OVA_INTERRUPT_PCM should point to a synthetic mono PCM16 clip at the actual input rate. The diagnostic counts nonzero packets, checks player progress and reports mixer callback times. These are software timings. Test human interruption and loudspeaker leakage separately. The test neither persists microphone samples nor submits speech to the vision endpoint.

## Build 7 desktop acceptance

Build 7 uses duplex-b7. Set XIAOO_SPEEX_PREFIX to the extracted SpeexDSP 1.2.1 prefix (lib/libspeexdsp.1.dylib and COPYING) at install time for the adaptive software path. With this library the app prefers software processing to avoid a failed system IO unit leaving capture silent. OVA_SYSTEM_AEC=1 requests the system path. The installed app still uses local Silero, X-ASR and macOS AVSpeechSynthesizer. The browser provider settings do not configure this desktop pipeline.

The model checkbox permits a visual request. An exact, unambiguous bilingual label at confidence 0.8 or higher stays local. Semantic location questions can use a compact point response. A fresh frame and visibility check still precede the ring. Partial speech can stop output and final corrections can change guide targets. Execution still requires review. Negative requests and unsupported actions are rejected before planning.

On the test Mac the final candidate passed the long self-owned window suite, including idle refresh, two spoken targets, stop, follow-up, model cancellation, drift, and practice clicks. The installed audio diagnostic with synthetic injection detected onset at 117 ms, last non-silent callback another 83 ms later. Real speech did not yield the expected keyword. Echo-only testing was inconsistent. External app trials stopped on input takeover before step one. These remain open acceptance items.

The local fast path took 244 ms on the long run. A separate three-trial synthetic image test hit Export in all trials on both workers, with median remote worker latency 1579 ms in Build 6 and 2139 ms in Build 7. Treat this as a regression pending more measurements. A dedicated service check on synthetic inputs verified L40 streaming Paraformer and L20 CosyVoice3. First returned PCM took 185 ms over the tunnel. Neither remote voice provider is selected by the installed desktop app.
