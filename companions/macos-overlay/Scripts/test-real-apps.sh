#!/bin/bash
# Opt-in Mac acceptance, using only unique disposable documents and an isolated Chrome app.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .build/test
make .build/sonic.o
swiftc -import-objc-header Vendor/Sonic/sonic.h .build/sonic.o -target "$(uname -m)-apple-macos14.0" Sources/Canvas.swift $(ls Guide/*.swift | grep -v Smoke.swift) Tests/Real.swift -o .build/test/Real
swiftc Tests/CloseReal.swift -o .build/test/CloseReal
R=$(mktemp -d /tmp/xiao-flow.XXXXXX)
echo "Fixtures: $R"
tag="XiaoO-${R##*.}"
echo "$tag" > "$R/tag"
touch "$R/$tag.txt"
cat > "$R/test.html" <<HTML
<!doctype html><meta charset="utf-8"><title>$tag Web</title>
<style>body{font:26px system-ui;margin:60px}button,input{font:24px system-ui;padding:12px;margin:12px}</style>
<h2>$tag</h2><p>Orchid project · Status: Ready for review · Items: 37</p><button onclick="document.querySelector('output').textContent='First'; this.textContent='Ready'; document.title='$tag First'">Preview</button>
<button onclick="document.title=document.querySelector('output').textContent==='First'?'$tag Passed':'$tag Wrong'; this.textContent='Complete'">Next</button>
<input aria-label="Draft" placeholder="Draft"><output></output><div style="background:#18bd4c;width:400px;height:130px"></div>
HTML
swift - "$R/$tag.pdf" <<'SWIFT'
import AppKit
let out=CGContext(URL(fileURLWithPath:CommandLine.arguments[1]) as CFURL,mediaBox:nil,nil)!
for i in 1...10 {out.beginPDFPage(nil);out.setFillColor(NSColor(calibratedHue:CGFloat(i)/12,saturation:0.3,brightness:0.95,alpha:1).cgColor);out.fill(CGRect(x:20,y:20,width:555,height:738));out.endPDFPage()}
out.closePDF()
SWIFT
if [[ "${XIAO_TEST_VOICE:-0}" == 1 ]]; then
  export OVA_GUIDE_PYTHON="${OVA_GUIDE_PYTHON:-$HOME/Library/Application Support/XiaoO/duplex-b12/bin/python}"
  export OVA_GUIDE_AUDIO="${OVA_GUIDE_AUDIO:-$HOME/Library/Application Support/XiaoO/models}"
  say -v Tingting -o "$R/stop.aiff" '请停止说话'
  ffmpeg -loglevel error -i "$R/stop.aiff" -ar 48000 -ac 1 -af 'apad=pad_dur=1' -f s16le "$R/stop.pcm"
  export XIAO_STOP_PCM="$R/stop.pcm"
fi
if [[ -n "${XIAO_COMMANDS:-}" ]]; then
  export OVA_GUIDE_PYTHON="${OVA_GUIDE_PYTHON:-$HOME/Library/Application Support/XiaoO/duplex-b12/bin/python}"
  export OVA_GUIDE_AUDIO="${OVA_GUIDE_AUDIO:-$HOME/Library/Application Support/XiaoO/models}"
fi
open -a TextEdit "$R/$tag.txt"
open -a Preview "$R/$tag.pdf"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --user-data-dir="$R/chrome" --no-first-run --no-default-browser-check --disable-background-networking --disable-sync --force-renderer-accessibility --app="file://$R/test.html" >"$R/chrome.log" 2>&1 &
chrome=$!
finish() {
  .build/test/CloseReal "$tag" || true
  if ps -p "$chrome" -o command= | grep -Fq -- "--user-data-dir=$R/chrome "; then kill -TERM "$chrome" || true; fi
}
trap finish EXIT
sleep 3
XIAO_TEST_TAG="$tag" .build/test/Real --smoke
