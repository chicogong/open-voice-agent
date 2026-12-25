# macOS L1 Floating Guide Overlay (`ova-overlay`)

For the integrated v0.4 panel, follow the [Desktop Guide](../../docs/desktop-guide.md). This page documents the separate JSON-lines overlay utility.

A minimal, zero-dependency Swift/AppKit companion for `open-voice-agent` that
delivers an **OpenAI Skydive-style L1 screen guide**: it draws a smooth,
click-through glowing ring and tooltip directly above the target button on your
desktop **without stealing focus or moving your cursor**.

## Safety & Permissions

- **L1 Guide Mode (this companion)**:
  - **Zero Accessibility permission needed** (`ignoresMouseEvents = true`, never clicks or types).
  - **Screen Recording** permission is only needed when capturing the live display with `screencapture`; `--image <file>` works without any OS permission prompt.
  - Frames are captured to a temporary file that is deleted immediately after the request; nothing is retained on disk.
- **Planned L2 / L3 roadmap**:
  - **L2 Confirm-to-Click**: Inspect the real `AXUIElement` role/title under `(x, y)` and click only after explicit voice (`"click it"`) or Enter confirmation.
  - **L3 Desktop Control**: Fast local pointer (`mantis-v3-qwen3.5-0.8b` or `Cua` sandboxed VM) with instant mouse-move / double-`Esc` takeover via `RoundController`.

## Build

Requires Xcode Command Line Tools (`swiftc`). No external Swift packages.

```bash
cd companions/macos-overlay
make build
```

## Usage

### 1. Direct JSON-lines daemon

```bash
.build/ova-overlay
# Type on stdin:
{"type":"highlight","x":294,"y":800,"label":"Start","color":"#ef4444","ttl_ms":6000}
{"type":"clear"}
{"type":"quit"}
```

Coordinates `(x, y)` use normalized `[0, 1000]` top-left origin and map cleanly
to logical AppKit screen points (no Retina scaling mismatch).

### 2. Live VLM -> Overlay demo

```bash
# Dry run against a saved screenshot (prints normalized point JSON):
python3 point_cli.py "the Start button" --image ../../docs/assets/ui-studio-8ch.png --dry-run

# Live screen highlight against any OpenAI-compatible VLM endpoint:
python3 point_cli.py "the Settings icon" --base-url http://127.0.0.1:18303/v1 --model Qwen/Qwen3.5-4B-FP8
```

Press `Enter` or `Ctrl-C` to clear and dismiss the overlay immediately.
