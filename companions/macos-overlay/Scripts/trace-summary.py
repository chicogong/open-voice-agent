"""Summarize local XiaoO diagnostics without displaying request or response text."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def summarize(directory: Path, session: str | None = None, tests: bool = False) -> None:
    counts: Counter[str] = Counter()
    timings: dict[str, list[int]] = defaultdict(list)
    sessions = set()
    skipped = 0
    for name in ["previous.jsonl", "events.jsonl"]:
        path = directory / name
        if not path.is_file() or path.is_symlink():
            continue
        with path.open(encoding="utf-8", errors="replace") as file:
            for line in file:
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(row.get("session"), str):
                        raise ValueError
                    if session and row["session"] != session:
                        continue
                    if not session and row["session"].startswith("test-") != tests:
                        continue
                    event = row.get("event")
                    if not isinstance(event, str) or not event.isascii() or not event.isalpha() or len(event) > 32:
                        raise ValueError
                    sessions.add(row["session"])
                    counts[event] += 1
                    elapsed = row.get("elapsedMs")
                    if type(elapsed) is int and elapsed >= 0:
                        timings[event].append(elapsed)
                except ValueError:
                    skipped += 1
    print(f"Sessions {len(sessions)}   malformed rows {skipped}")
    print("Event                   Count    p50 ms    p95 ms")
    for event in sorted(counts):
        values = sorted(timings[event])
        n = len(values)
        median = values[(n - 1) // 2] if n else "-"
        tail = values[math.ceil(0.95 * n) - 1] if n >= 20 else "-"
        print(f"{event:<23} {counts[event]:5} {median:9} {tail:9}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", help="Only summarize one session ID from events.jsonl")
    parser.add_argument("--directory", type=Path, default=Path.home() / "Library/Logs/XiaoO")
    parser.add_argument("--tests", action="store_true", help="Only include tagged diagnostic sessions")
    args = parser.parse_args()
    summarize(args.directory, args.session, args.tests)
