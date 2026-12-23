#!/usr/bin/env python3
"""L1 Skydive-style screen-guide CLI: capture screen -> VLM point_2d -> floating macOS overlay."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from open_voice_agent.vision import ScreenPoint, parse_point_2d


def capture_screen_to_jpeg(output_path: Path, max_dim: int = 1280) -> Path:
    """Capture the main display via macOS ``screencapture`` and resize to ``max_dim`` JPEG."""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        raw_png = Path(tmp.name)
    try:
        subprocess.run(["screencapture", "-x", "-t", "png", str(raw_png)], check=True)
        subprocess.run(
            [
                "sips",
                "-Z",
                str(max_dim),
                "-s",
                "format",
                "jpeg",
                "-s",
                "formatOptions",
                "82",
                str(raw_png),
                "--out",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    finally:
        raw_png.unlink(missing_ok=True)
    return output_path


def query_vlm_point(
    *,
    image_path: Path,
    target_query: str,
    base_url: str,
    model: str,
    api_key: str | None = None,
) -> tuple[ScreenPoint | None, str]:
    """Ask any OpenAI-compatible VLM for a normalized ``[0, 1000]`` ``point_2d`` target."""
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "max_tokens": 96,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Locate the center of {target_query}. "
                            'Output strictly JSON: [{"point_2d": [x, y]}] where x and y are integers in [0, 1000].'
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "low"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_text = json.loads(resp.read())["choices"][0]["message"]["content"]
    return parse_point_2d(raw_text, label=target_query), raw_text


def send_highlight(
    binary: Path,
    point: ScreenPoint,
    *,
    color: str = "#ef4444",
    ttl_ms: int = 6000,
) -> dict[str, object]:
    """Spawn ``ova-overlay``, show one pulsing ring, wait for TTL, and return ack."""
    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        _ = proc.stdout.readline()  # ready line
        cmd = {
            "type": "highlight",
            "x": point.x,
            "y": point.y,
            "label": point.label,
            "color": color,
            "ttl_ms": ttl_ms,
        }
        proc.stdin.write(json.dumps(cmd, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        ack = json.loads(proc.stdout.readline())
        try:
            input("Overlay active — press Enter (or Ctrl-C) to clear immediately... ")
        except (EOFError, KeyboardInterrupt):
            pass
        proc.stdin.write(json.dumps({"type": "clear"}) + "\n")
        proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=3)
        return ack
    finally:
        if proc.poll() is None:
            proc.terminate()


def run_loop(
    binary: Path,
    *,
    base_url: str,
    model: str,
    api_key: str | None,
    color: str,
    ttl_ms: int,
) -> int:
    """Keep ``ova-overlay`` warm across repeated queries (<5 ms redraw overhead)."""
    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        ready = proc.stdout.readline().strip()
        print(f"Overlay ready: {ready} (empty Enter/'c' clears, 'q'/Ctrl-C quits)")
        while True:
            try:
                query = input("guide> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if query in {"q", "quit", "exit"}:
                break
            if not query or query == "c":
                proc.stdin.write(json.dumps({"type": "clear"}) + "\n")
                proc.stdin.flush()
                _ = proc.stdout.readline()
                continue
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_jpeg = Path(tmp.name)
            try:
                capture_screen_to_jpeg(tmp_jpeg)
                point, raw = query_vlm_point(
                    image_path=tmp_jpeg,
                    target_query=query,
                    base_url=base_url,
                    model=model,
                    api_key=api_key,
                )
            finally:
                tmp_jpeg.unlink(missing_ok=True)
            if point is None:
                print(json.dumps({"error": "no_point_2d", "raw": raw}, ensure_ascii=False))
                continue
            cmd = {
                "type": "highlight",
                "x": point.x,
                "y": point.y,
                "label": point.label,
                "color": color,
                "ttl_ms": ttl_ms,
            }
            proc.stdin.write(json.dumps(cmd, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            print(proc.stdout.readline().strip())
        proc.stdin.write(json.dumps({"type": "clear"}) + "\n")
        proc.stdin.write(json.dumps({"type": "quit"}) + "\n")
        proc.stdin.flush()
        proc.wait(timeout=3)
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="L1 Skydive-style floating guide for macOS.")
    parser.add_argument("target", nargs="?", default="", help="UI element description to locate")
    parser.add_argument("--image", type=Path, default=None, help="Existing screenshot path (skips screencapture)")
    parser.add_argument("--base-url", default="http://127.0.0.1:18303/v1", help="OpenAI-compatible VLM endpoint")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B-FP8", help="VLM model name")
    parser.add_argument("--api-key", default=None, help="Optional Bearer token")
    parser.add_argument("--overlay-bin", type=Path, default=Path(__file__).parent / ".build" / "ova-overlay")
    parser.add_argument("--color", default="#ef4444", help="Hex highlight color")
    parser.add_argument("--ttl-ms", type=int, default=6000, help="Auto-fade TTL in milliseconds")
    parser.add_argument("--dry-run", action="store_true", help="Print normalized point JSON without opening overlay")
    parser.add_argument("--loop", action="store_true", help="Keep overlay daemon warm for interactive queries")
    args = parser.parse_args(argv)

    if args.loop:
        if not args.overlay_bin.exists():
            print(f"Overlay binary missing at {args.overlay_bin}; run `make build` first.", file=sys.stderr)
            return 2
        return run_loop(
            args.overlay_bin,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            color=args.color,
            ttl_ms=args.ttl_ms,
        )
    if not args.target:
        parser.error("target is required unless --loop is set")

    tmp_jpeg: Path | None = None
    image_path = args.image
    try:
        if image_path is None:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_jpeg = Path(tmp.name)
            image_path = capture_screen_to_jpeg(tmp_jpeg)

        point, raw = query_vlm_point(
            image_path=image_path,
            target_query=args.target,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
        )
        if point is None:
            print(json.dumps({"error": "no_point_2d", "raw": raw}, ensure_ascii=False))
            return 1

        if args.dry_run:
            out = {"type": "highlight", "x": point.x, "y": point.y, "label": point.label}
            print(json.dumps(out, ensure_ascii=False))
            return 0

        if not args.overlay_bin.exists():
            print(f"Overlay binary missing at {args.overlay_bin}; run `make build` first.", file=sys.stderr)
            return 2

        ack = send_highlight(args.overlay_bin, point, color=args.color, ttl_ms=args.ttl_ms)
        print(json.dumps(ack, ensure_ascii=False))
        return 0
    finally:
        if tmp_jpeg is not None:
            tmp_jpeg.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
