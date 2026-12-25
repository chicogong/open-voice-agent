#!/bin/bash
# Local developer install. A versioned worker keeps Finder independent of the source checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
support="$HOME/Library/Application Support/XiaoO"
runtime="${XIAOO_RUNTIME:-duplex-b12}"
app="$HOME/Applications/XiaoO.app"
model_dir="${OVA_GUIDE_AUDIO:-../../.models}"
[[ "$runtime" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ ! -e "$app" && ! -L "$app" ]] || { echo "Existing XiaoO.app left intact."; exit 1; }
mkdir -p "$support/models" "$HOME/Applications"
for file in silero_vad.onnx x-asr; do
  if [[ ! -e "$support/models/$file" ]]; then cp -R "$model_dir/$file" "$support/models/"; fi
done
if [[ ! -e "$support/$runtime" ]]; then
  uv venv --python 3.12 "$support/$runtime"
  dist="$(mktemp -d)"
  (cd ../.. && uv build --wheel --out-dir "$dist")
  wheel=("$dist"/*.whl)
  uv pip install --python "$support/$runtime/bin/python" "${wheel[0]}[asr,vad,llm]"
fi
if [[ -n "${XIAOO_SPEEX_PREFIX:-}" ]]; then
  install -m 755 "$XIAOO_SPEEX_PREFIX/lib/libspeexdsp.1.dylib" "$support/$runtime/lib/"
  install -m 644 "$XIAOO_SPEEX_PREFIX/COPYING" "$support/$runtime/lib/SpeexDSP-COPYING"
fi
"$support/$runtime/bin/python" -I - "$support/models" <<'PY'
from pathlib import Path
import sys
from open_voice_agent.asr.model_store import ensure_x_asr_model
from open_voice_agent.vad import ensure_silero_model
from open_voice_agent.desktop_audio import DuplexInput
from open_voice_agent.desktop_guide import guide
directory = Path(sys.argv[1])
ensure_x_asr_model(directory / "x-asr")
ensure_silero_model(directory / "silero_vad.onnx")
PY
make guide
swift Scripts/AppIcon.swift
iconutil -c icns .build/XiaoO.iconset -o .build/XiaoO.icns
staging="$(mktemp -d .build/install.XXXXXX)/XiaoO.app"
ditto .build/XiaoO.app "$staging"
cp .build/XiaoO.icns "$staging/Contents/Resources/"
if [[ -f "$support/$runtime/lib/SpeexDSP-COPYING" ]]; then
  cp "$support/$runtime/lib/SpeexDSP-COPYING" "$staging/Contents/Resources/"
fi
if [[ -n "${XIAOO_CUES_DIR:-}" ]]; then
  for cue in review done cancelled front help; do
    install -m 644 "$XIAOO_CUES_DIR/voice-$cue.pcm" "$staging/Contents/Resources/"
  done
fi
plist="$staging/Contents/Info.plist"
plutil -insert CFBundleIconFile -string XiaoO.icns "$plist"
plutil -insert XiaoORuntime -string "$runtime" "$plist"
if [[ -n "${OVA_DESKTOP_MODEL:-}" ]]; then
  plutil -insert XiaoOAssistantModel -string "$OVA_DESKTOP_MODEL" "$plist"
fi
if [[ -n "${OVA_GUIDE_URL:-}" && -n "${OVA_GUIDE_MODEL:-}" ]]; then
  [[ "$OVA_GUIDE_URL" == http://127.0.0.1:* && "$OVA_GUIDE_URL" != *"@"* && "$OVA_GUIDE_URL" != *"?"* ]] || exit 2
  plutil -insert XiaoOEndpoint -string "$OVA_GUIDE_URL" "$plist"
  plutil -insert XiaoOModel -string "$OVA_GUIDE_MODEL" "$plist"
fi
if [[ -n "${XIAOO_ASR_HOST:-}" && -n "${XIAOO_TTS_HOST:-}" ]]; then
  plutil -insert XiaoOAsrHost -string "$XIAOO_ASR_HOST" "$plist"
  plutil -insert XiaoOTtsHost -string "$XIAOO_TTS_HOST" "$plist"
fi
codesign --force --timestamp=none --sign "${XIAOO_SIGN_IDENTITY:--}" "$staging"
codesign --verify --strict --deep "$staging"
ditto "$staging" "$app"
codesign --verify --strict --deep "$app"
echo "$app"
