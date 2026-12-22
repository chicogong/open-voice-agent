#!/usr/bin/env python3
"""Fail CI if tracked files contain personal paths, hostnames, private IPs, or tokens."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("personal_mac_path", re.compile(r"(?<![A-Za-z0-9.])/Users/(?!<)[A-Za-z0-9._-]+/")),
    ("personal_linux_path", re.compile(r"(?<![A-Za-z0-9.])/home/(?!<)[A-Za-z0-9._-]+/")),
    ("corporate_domain", re.compile(r"\b(?:tencent|woa)\.com\b|\bdevcloud\b", re.IGNORECASE)),
    ("internal_hostname", re.compile(r"\bVM-\d+|chico-mac\b|\bl40:183\d\d\b|\bl20:182\d\d\b")),
    (
        "private_ip",
        re.compile(
            r"\b(?:9\.135\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
            r"192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
        ),
    ),
    ("api_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{24,})\b")),
)

SKIP_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".wav", ".lock", ".onnx"})


def tracked_files() -> list[Path]:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    return [ROOT / line for line in out.splitlines() if line.strip()]


def audit() -> list[str]:
    findings: list[str] = []
    for path in tracked_files():
        if path.suffix.lower() in SKIP_SUFFIXES or not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel == "scripts/audit_privacy.py":
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            for label, pattern in PATTERNS:
                if pattern.search(line):
                    findings.append(f"{rel}:{lineno}: [{label}] {line.strip()[:120]}")
    return findings


def main() -> int:
    findings = audit()
    if findings:
        print("Privacy audit failed:", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("Privacy audit passed: zero personal paths, hostnames, private IPs, or tokens detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
