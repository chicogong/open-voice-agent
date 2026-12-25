#!/bin/bash
# All samples are synthetic. No microphone access, and no model service unless configured.
set -euo pipefail
cd "$(dirname "$0")/.."
folder="$(mktemp -d)"
trap 'rm -f "$folder/input.aiff" "$folder/commands.pcm"; rmdir "$folder"' EXIT
for text in '请帮我找到导出按钮' '那设置在哪' '停一下' '打开设置' '请停止说话'; do
  say -v Tingting -o "$folder/input.aiff" "$text"
  ffmpeg -loglevel error -i "$folder/input.aiff" -af 'adelay=320:all=1,apad=pad_dur=1' -ar 48000 -ac 1 -f s16le -
done > "$folder/commands.pcm"
OVA_DUPLEX_FIXTURE="$folder/commands.pcm" "${1:-$HOME/Applications/XiaoO.app/Contents/MacOS/XiaoO}" --smoke --long
