"""Safe, local built-in assistant tools: time, AST math, voice notes, timers, hardware status."""

from __future__ import annotations

import ast
import asyncio
import datetime
import math
import operator
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .hardware import HardwareProfile, get_resource_snapshot

TimerNotifyFn = Callable[[str], Awaitable[None]]

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_TOOL_SPECS: tuple[tuple[str, str, dict[str, Any], list[str]], ...] = (
    ("get_current_time", "获取本机当前日期、星期和具体时间。", {}, []),
    ("calculate", "计算四则运算或幂运算数学表达式。", {"expression": {"type": "string", "description": "纯数字数学表达式，如 (125 * 8) / 4"}}, ["expression"]),
    ("save_note", "记录一条语音备忘、灵感或待办事项到本地笔记。", {"content": {"type": "string", "description": "备忘内容"}}, ["content"]),
    ("list_notes", "查看最近记录的本地语音备忘和待办事项。", {"limit": {"type": "integer", "description": "返回最近几条，默认5条"}}, []),
    ("system_status", "查看本机硬件规格、当前语音运行模式与内存占用情况。", {}, []),
    ("set_timer", "设置倒计时提醒，到点后语音提醒用户。", {"seconds": {"type": "integer", "description": "倒计时秒数（1到3600）"}, "label": {"type": "string", "description": "提醒事项"}}, ["seconds"]),
)


def format_local_datetime(now: datetime.datetime | None = None) -> str:
    dt = now if now is not None else datetime.datetime.now().astimezone()
    wd = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")[dt.weekday()]
    return f"{dt.strftime('%Y年%m月%d日')} {wd} {dt.strftime('%H点%M分')}"


def _to_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val))) if val is not None else default
    except (TypeError, ValueError):
        return default


def safe_calculate(expression: str) -> str:
    expr = expression.strip()
    if not expr or len(expr) > 80:
        return "表达式太长或为空，请说一个简短的算式。"

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("幂运算超出安全范围")
            return _BIN_OPS[type(node.op)](left, right)
        raise ValueError("不支持的运算")

    try:
        val = _eval(ast.parse(expr, mode="eval"))
        if not math.isfinite(val):
            raise ValueError("结果溢出")
        return str(int(val)) if val.is_integer() else f"{val:.4f}".rstrip("0").rstrip(".")
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"无法计算该表达式：{exc}"


class AssistantToolbox:
    """Local productivity tools with zero external dependencies."""

    def __init__(
        self,
        *,
        notes_path: Path | None = None,
        hw_profile: HardwareProfile | None = None,
        active_mode: str = "remote",
        on_timer: TimerNotifyFn | None = None,
    ) -> None:
        self._notes_path = notes_path or (Path.home() / ".open-voice-agent" / "notes.md")
        self._hw_profile = hw_profile
        self._active_mode = active_mode
        self._on_timer = on_timer
        self._timer_tasks: set[asyncio.Task[None]] = set()

    def set_mode(self, mode: str) -> None:
        self._active_mode = mode

    @property
    def tool_names(self) -> list[str]:
        return [spec[0] for spec in _TOOL_SPECS]

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {"type": "object", "properties": props, **({"required": req} if req else {})},
                },
            }
            for name, desc, props, req in _TOOL_SPECS
        ]

    async def execute(self, name: str, args: dict[str, Any]) -> str:
        if name == "get_current_time":
            return f"现在是 {format_local_datetime()}。"
        if name == "calculate":
            return f"计算结果是 {safe_calculate(str(args.get('expression', '')))}。"
        if name == "save_note":
            content = " ".join(str(args.get("content", "")).split())[:500]
            if not content:
                return "备忘内容为空，未保存。"
            self._notes_path.parent.mkdir(parents=True, exist_ok=True)
            with self._notes_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- [{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}] {content}\n")
            return f"已记下：{content}"
        if name == "list_notes":
            limit = _to_int(args.get("limit"), 5, 1, 20)
            if not self._notes_path.exists():
                return "目前还没有任何备忘记录。"
            lines = [ln.strip().lstrip("- ").strip() for ln in self._notes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return "最近记录：" + "；".join(lines[-limit:]) if lines else "目前还没有任何备忘记录。"
        if name == "system_status":
            s = get_resource_snapshot(hw=self._hw_profile, mode=self._active_mode)
            return f"当前运行在 {s['mode']} 模式（{s['tier']} 档），设备 {s['chip']}，总内存 {s['ram_gb']} GB，服务进程占用约 {s['process_rss_mb']} MB。"
        if name == "set_timer":
            sec = _to_int(args.get("seconds"), 60, 1, 3600)
            label = str(args.get("label") or "倒计时").strip()
            self._schedule_timer(sec, label)
            return f"好的，已设置 {sec // 60} 分钟的{label}提醒。" if sec >= 60 and sec % 60 == 0 else f"好的，已设置 {sec} 秒的{label}提醒。"
        return f"未知工具：{name}"

    def _schedule_timer(self, seconds: int, label: str) -> None:
        if self._on_timer is None:
            return
        notify = self._on_timer

        async def _fire() -> None:
            try:
                await asyncio.sleep(seconds)
                await notify(f"时间到了，{label}提醒已触发。")
            except asyncio.CancelledError:
                return

        t = asyncio.create_task(_fire())
        self._timer_tasks.add(t)
        t.add_done_callback(self._timer_tasks.discard)

    async def close(self) -> None:
        for t in list(self._timer_tasks):
            t.cancel()
        self._timer_tasks.clear()
