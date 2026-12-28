"""One-command offline model bootstrapper for Open Voice Agent v2 (.models/)."""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

MODELS: dict[str, dict[str, str]] = {
    "vad": {
        "kind": "file",
        "url": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        "target": "silero_vad.onnx",
        "desc": "Silero VAD ONNX (~2.2 MB)",
    },
    "x-asr": {
        "kind": "tar_bz2",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2",
        "target": "x-asr",
        "marker": "tokens.txt",
        "desc": "Sherpa-ONNX streaming bilingual ZH/EN transducer int8",
    },
    "kokoro": {
        "kind": "tar_bz2",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2",
        "target": "kokoro",
        "marker": "voices.bin",
        "desc": "Sherpa-ONNX Kokoro multi-lingual TTS int8",
    },
}


def _download_file(url: str, dest: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// model URLs are permitted: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "open-voice-agent-bootstrap/2.0"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:  # noqa: S310
        shutil.copyfileobj(resp, fh)


def _extract_tar_bz2(archive: Path, target_dir: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="ova_extract_") as tmp:
        tmp_path = Path(tmp)
        with tarfile.open(archive, "r:bz2") as tf:
            tf.extractall(tmp_path, filter="data")
        children = [p for p in tmp_path.iterdir() if p.is_dir()]
        src = children[0] if len(children) == 1 else tmp_path
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(src), str(target_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download local ONNX models for Open Voice Agent v2.")
    parser.add_argument("--models-dir", default=".models", help="Target directory (default: .models)")
    parser.add_argument("--only", default="vad,x-asr,kokoro", help="Comma-separated subset: vad,x-asr,kokoro")
    parser.add_argument("--force", action="store_true", help="Re-download even if target already exists")
    parser.add_argument("--dry-run", action="store_true", help="Print planned downloads without fetching")
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir).expanduser().resolve()
    selected = [k.strip() for k in args.only.split(",") if k.strip()]
    unknown = [k for k in selected if k not in MODELS]
    if unknown:
        raise SystemExit(f"Unknown model key(s): {', '.join(unknown)}. Valid: {', '.join(MODELS)}")

    print(f"Target models directory: {models_dir}")
    for key in selected:
        spec = MODELS[key]
        target = models_dir / spec["target"]
        marker = target / spec["marker"] if spec["kind"] == "tar_bz2" else target
        if marker.exists() and not args.force:
            print(f"[skip] {key}: already present at {target}")
            continue
        if args.dry_run:
            print(f"[plan] {key} ({spec['desc']}) -> {target}")
            continue
        print(f"[fetch] {key} ({spec['desc']})...")
        if spec["kind"] == "file":
            _download_file(spec["url"], target)
        else:
            with tempfile.TemporaryDirectory(prefix="ova_dl_") as tmp:
                arc = Path(tmp) / f"{key}.tar.bz2"
                _download_file(spec["url"], arc)
                _extract_tar_bz2(arc, target)
        print(f"[done] {key} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
