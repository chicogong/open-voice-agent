# Xiao O Desktop Guide · v0.4 development preview

[Strategy](desktop-strategy.md) · [Validation](desktop-validation.md) · [Reuse review](desktop-reuse.md)

![Native panel rendered in the controlled Export fixture](assets/desktop-guide-panel.png)

## Try on a Mac

macOS 14+, Xcode command line tools and a source checkout. The smoke fixture uses macOS 14.4+. The PyPI 0.3 package does not contain this Mac app.

```bash
uv sync --frozen --extra llm
.venv/bin/ova desktop
```

For local text matching only, `make -C companions/macos-overlay guide` also builds a standalone ad-hoc-signed `companions/macos-overlay/.build/XiaoO.app`. No installer, login item or Accessibility permission is required.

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

Window selection enumerates visible window metadata. Only the selected window is captured on a question. Target validation compares window ID, PID, bounds, z-order and sampled grayscale differences. This is heuristic and can miss tiny updates or translucent overlays. After drawing, the guide monitors window visibility and geometry, not continuous in-window content. Ask again after navigation. No click, typing, autonomous execution or Accessibility control path exists here.

The desktop app uses one-shot Speech recognition and native synthesis. It does not yet implement always-on duplex, native playback acknowledgements or voice-only barge-in while speaking. Start another question or press Stop to interrupt. A fixed shortcut can conflict with other apps. Use the menu bar in that case. Keep the terminal open for the CLI launch.
