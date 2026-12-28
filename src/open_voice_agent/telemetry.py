"""High-speed structured session & round telemetry logger (TaskId / RoundId JSONL)."""

from __future__ import annotations

import datetime
import json
import os
import secrets
from pathlib import Path
from typing import Any, TextIO


def default_log_dir() -> Path:
    return Path.home() / ".open-voice-agent" / "logs"


def generate_task_id() -> str:
    return f"task_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"


def _utc_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")


class SessionTelemetry:
    """Line-buffered JSONL logger with symlinked latest.jsonl for zero-overhead AI inspection."""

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
        self._barge_in_count = self._error_count = self._tool_call_count = self._event_count = 0
        self._failed_sentence_count = self._zero_audio_round_count = 0
        self._fh: TextIO | None = None
        self._init_files()
        self.log_event("session_start", **(meta or {}))

    def _init_files(self) -> None:
        try:
            self._fh = self.log_path.open("a", encoding="utf-8", buffering=1)
            tmp_link = self.log_dir / f".latest_{secrets.token_hex(3)}.tmp"
            try:
                tmp_link.symlink_to(self.log_path.name)
                os.replace(tmp_link, self.latest_path)
            except OSError:
                tmp_link.unlink(missing_ok=True)
            self.latest_meta_path.write_text(
                json.dumps(
                    {"task_id": self.task_id, "log_path": str(self.log_path), "started_at": _utc_iso()},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except OSError:
            self._fh = None

    def log_event(self, event: str, *, round_id: int | None = None, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts": _utc_iso(),
            "task_id": self.task_id,
            "round_id": round_id,
            "round_tag": f"R{round_id:03d}" if round_id and round_id > 0 else None,
            "event": event,
        }
        for k, v in fields.items():
            if v is not None:
                record[k] = v

        self._event_count += 1
        if event == "barge_in":
            self._barge_in_count += 1
        elif event == "error":
            self._error_count += 1
        elif event == "tool_call":
            self._tool_call_count += 1
        elif event == "sentence_failed":
            self._failed_sentence_count += 1
        elif event == "zero_audio_round":
            self._zero_audio_round_count += 1

        if self._fh is not None and not self._fh.closed:
            try:
                self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except OSError:
                pass
        return record

    def record_playback_start(
        self,
        *,
        round_id: int,
        text_idx: int = 0,
        playback_start_ms: float,
    ) -> dict[str, Any]:
        val = round(max(0.0, float(playback_start_ms)), 1)
        for item in reversed(self._rounds):
            if item.get("round_id") == round_id:
                item["playback_start_ms"] = val
                break
        return self.log_event("playback_start", round_id=round_id, text_idx=text_idx, playback_start_ms=val)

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
        first_sentence_ms: float | None = None,
        tn_first_ms: float | None = None,
        first_audio_ms: float | None = None,
        playback_start_ms: float | None = None,
        sentence_count: int = 0,
        failed_sentence_count: int = 0,
        zero_audio: bool = False,
    ) -> dict[str, Any]:
        eff_error = error or ("zero_audio_round" if zero_audio else "")
        if eff_error:
            status = "error"
        elif failed_sentence_count > 0:
            status = "degraded"
        elif interrupted:
            status = "interrupted"
        else:
            status = "ok"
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
            "sentence_count": int(sentence_count),
            "failed_sentence_count": int(failed_sentence_count),
            "zero_audio": bool(zero_audio),
            "status": status,
        }
        if first_sentence_ms is not None:
            summary["first_sentence_ms"] = round(first_sentence_ms, 1)
        if tn_first_ms is not None:
            summary["tn_first_ms"] = round(tn_first_ms, 1)
        if first_audio_ms is not None:
            summary["first_audio_ms"] = round(first_audio_ms, 1)
        if playback_start_ms is not None:
            summary["playback_start_ms"] = round(playback_start_ms, 1)
        if eff_error:
            summary["error"] = eff_error[:200]
        self._rounds.append(summary)
        if len(self._rounds) > 100:
            del self._rounds[:-100]
        self.log_event("round_summary", round_id=round_id, **{k: v for k, v in summary.items() if k != "round_id"})
        return summary

    def get_snapshot(self) -> dict[str, Any]:
        e2e = sorted(float(r["e2e_ttfa_ms"]) for r in self._rounds if r.get("status") == "ok" and r.get("e2e_ttfa_ms", 0) > 0)
        return {
            "task_id": self.task_id,
            "log_path": str(self.log_path),
            "latest_path": str(self.latest_path),
            "stats": {
                "round_count": len(self._rounds),
                "event_count": self._event_count,
                "p50_e2e_ms": round(e2e[len(e2e) // 2], 1) if e2e else 0.0,
                "avg_e2e_ms": round(sum(e2e) / len(e2e), 1) if e2e else 0.0,
                "barge_in_count": self._barge_in_count,
                "error_count": self._error_count,
                "tool_call_count": self._tool_call_count,
                "failed_sentence_count": self._failed_sentence_count,
                "zero_audio_round_count": self._zero_audio_round_count,
            },
            "rounds": list(self._rounds[-30:]),
        }

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            try:
                self._fh.flush()
                self._fh.close()
            except OSError:
                pass
        self._fh = None


def load_latest_log(log_dir: Path | None = None, *, limit: int = 80) -> dict[str, Any]:
    base = log_dir or default_log_dir()
    latest, meta_path = base / "latest.jsonl", base / "latest_meta.json"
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
            raw_lines = latest.read_text(encoding="utf-8").splitlines()[-max(1, limit) :]
        except OSError:
            raw_lines = []
        for raw in raw_lines:
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            events.append(obj)
            if obj.get("event") == "round_summary":
                rounds.append(obj)
    task_id = str(meta.get("task_id", ""))
    if not task_id and events:
        task_id = str(events[-1].get("task_id", ""))
    return {
        "task_id": task_id,
        "log_path": meta.get("log_path", str(latest)),
        "latest_path": str(latest),
        "rounds": rounds[-30:],
        "events": events[-limit:],
    }


def list_session_logs(log_dir: Path | None = None, *, limit: int = 20) -> list[dict[str, Any]]:
    base = log_dir or default_log_dir()
    if not base.exists():
        return []
    items: list[tuple[float, int, Path]] = []
    for p in base.glob("session_*.jsonl"):
        try:
            st = p.stat()
            items.append((st.st_mtime, st.st_size, p))
        except OSError:
            continue
    items.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "task_id": p.stem.removeprefix("session_"),
            "path": str(p),
            "size_bytes": size,
            "modified_at": datetime.datetime.fromtimestamp(mtime, tz=datetime.UTC).isoformat(timespec="seconds"),
        }
        for mtime, size, p in items[:limit]
    ]
