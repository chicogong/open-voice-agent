"""Structured session and per-round telemetry logger (TaskId / RoundId JSONL)."""

from __future__ import annotations

import datetime
import json
import secrets
from pathlib import Path
from typing import Any


def default_log_dir() -> Path:
    return Path.home() / ".open-voice-agent" / "logs"


def generate_task_id() -> str:
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"task_{stamp}_{secrets.token_hex(3)}"


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")


class SessionTelemetry:
    """Append-only JSONL logger tracking every session (task_id) and turn (round_id)."""

    def __init__(
        self,
        *,
        log_dir: Path | None = None,
        task_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.log_dir = log_dir or default_log_dir()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.task_id = task_id or generate_task_id()
        self.log_path = self.log_dir / f"session_{self.task_id}.jsonl"
        self.latest_path = self.log_dir / "latest.jsonl"
        self.latest_meta_path = self.log_dir / "latest_meta.json"
        self._rounds: list[dict[str, Any]] = []
        self._barge_in_count = 0
        self._error_count = 0
        self._tool_call_count = 0
        self._event_count = 0
        self._init_latest_pointer()
        self.log_event("session_start", **(meta or {}))

    def _init_latest_pointer(self) -> None:
        self.log_path.touch(exist_ok=True)
        try:
            self.latest_path.write_text("", encoding="utf-8")
            self.latest_meta_path.write_text(
                json.dumps(
                    {
                        "task_id": self.task_id,
                        "log_path": str(self.log_path),
                        "started_at": _utc_iso(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass

    def log_event(
        self,
        event: str,
        *,
        round_id: int | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Append one structured JSONL record for the session and mirror to latest.jsonl."""
        record: dict[str, Any] = {
            "ts": _utc_iso(),
            "task_id": self.task_id,
            "round_id": round_id,
            "round_tag": f"R{round_id:03d}" if round_id is not None and round_id > 0 else None,
            "event": event,
        }
        for key, value in fields.items():
            if value is not None:
                record[key] = value

        self._event_count += 1
        if event == "barge_in":
            self._barge_in_count += 1
        elif event == "error":
            self._error_count += 1
        elif event == "tool_call":
            self._tool_call_count += 1

        line = json.dumps(record, ensure_ascii=False) + "\n"
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            with self.latest_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass
        return record

    def record_round_summary(
        self,
        *,
        round_id: int,
        user_text: str,
        assistant_text: str,
        asr_ms: float,
        llm_ttft_ms: float,
        tts_ttfa_ms: float,
        e2e_ttfa_ms: float,
        interrupted: bool = False,
        tools_used: list[str] | None = None,
        mode: str = "remote",
        rss_mb: float = 0.0,
        error: str = "",
    ) -> dict[str, Any]:
        """Write a single-line per-round summary ideal for AI and dashboard diagnostics."""
        summary: dict[str, Any] = {
            "round_id": round_id,
            "round_tag": f"R{round_id:03d}",
            "user_text": user_text[:200],
            "assistant_text": assistant_text[:240],
            "asr_ms": round(asr_ms, 1),
            "llm_ttft_ms": round(llm_ttft_ms, 1),
            "tts_ttfa_ms": round(tts_ttfa_ms, 1),
            "e2e_ttfa_ms": round(e2e_ttfa_ms, 1),
            "interrupted": interrupted,
            "tools_used": list(tools_used or []),
            "mode": mode,
            "rss_mb": round(rss_mb, 1),
            "status": "error" if error else ("interrupted" if interrupted else "ok"),
        }
        if error:
            summary["error"] = error[:200]
        self._rounds.append(summary)
        if len(self._rounds) > 100:
            del self._rounds[:-100]
        self.log_event("round_summary", round_id=round_id, **{k: v for k, v in summary.items() if k != "round_id"})
        return summary

    def get_snapshot(self) -> dict[str, Any]:
        """Return structured metrics and recent rounds for UI and AI self-optimization."""
        e2e_vals = sorted(
            float(r["e2e_ttfa_ms"])
            for r in self._rounds
            if r.get("status") == "ok" and float(r.get("e2e_ttfa_ms", 0)) > 0
        )
        p50 = round(e2e_vals[len(e2e_vals) // 2], 1) if e2e_vals else 0.0
        avg = round(sum(e2e_vals) / len(e2e_vals), 1) if e2e_vals else 0.0
        return {
            "task_id": self.task_id,
            "log_path": str(self.log_path),
            "latest_path": str(self.latest_path),
            "stats": {
                "round_count": len(self._rounds),
                "event_count": self._event_count,
                "p50_e2e_ms": p50,
                "avg_e2e_ms": avg,
                "barge_in_count": self._barge_in_count,
                "error_count": self._error_count,
                "tool_call_count": self._tool_call_count,
            },
            "rounds": list(self._rounds[-30:]),
        }


def load_latest_log(log_dir: Path | None = None, *, limit: int = 80) -> dict[str, Any]:
    """Read the latest JSONL session log from disk for AI assistants or admin inspection."""
    base = log_dir or default_log_dir()
    latest = base / "latest.jsonl"
    meta_path = base / "latest_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}

    events: list[dict[str, Any]] = []
    rounds: list[dict[str, Any]] = []
    if latest.exists():
        try:
            lines = latest.read_text(encoding="utf-8").splitlines()
            for raw in lines[-max(1, limit) :]:
                if not raw.strip():
                    continue
                obj = json.loads(raw)
                events.append(obj)
                if obj.get("event") == "round_summary":
                    rounds.append(obj)
        except (OSError, json.JSONDecodeError):
            pass

    return {
        "task_id": meta.get("task_id", ""),
        "log_path": meta.get("log_path", str(latest)),
        "latest_path": str(latest),
        "rounds": rounds[-30:],
        "events": events[-limit:],
    }


def list_session_logs(log_dir: Path | None = None, *, limit: int = 20) -> list[dict[str, Any]]:
    """List recent session JSONL log files sorted newest-first."""
    base = log_dir or default_log_dir()
    if not base.exists():
        return []
    files = sorted(
        base.glob("session_*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    for path in files[:limit]:
        stat = path.stat()
        items.append(
            {
                "task_id": path.stem.removeprefix("session_"),
                "path": str(path),
                "size_bytes": stat.st_size,
                "modified_at": datetime.datetime.fromtimestamp(
                    stat.st_mtime, tz=datetime.UTC
                ).isoformat(timespec="seconds"),
            }
        )
    return items
