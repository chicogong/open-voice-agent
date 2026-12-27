"""Safe, local built-in assistant tools so the voice agent can both chat and get tasks done."""

from __future__ import annotations

import ast
import asyncio
import datetime
import operator
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .hardware import HardwareProfile, get_resource_snapshot

TimerNotifyFn = Callable[[str], Awaitable[None]]

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def safe_calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely using Python AST (no eval)."""
    expr = expression.strip()
    if not expr or len(expr) > 80:
        return "表达式太长或为空，请说一个简短的算式。"

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("指数过大")
            return _BINARY_OPS[type(node.op)](left, right)
        raise ValueError("不支持的运算")

    try:
        tree = ast.parse(expr, mode="eval")
        val = _eval(tree)
        if val.is_integer():
            return str(int(val))
        return f"{val:.4f}".rstrip("0").rstrip(".")
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return f"无法计算该表达式：{exc}"


class AssistantToolbox:
    """Local productivity tools (time, calculator, voice notes, timers, system status)."""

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

    @property
    def tool_names(self) -> list[str]:
        return [
            "get_current_time",
            "calculate",
            "save_note",
            "list_notes",
            "system_status",
            "set_timer",
        ]

    def openai_schemas(self) -> list[dict[str, Any]]:
        """OpenAI-compatible function-calling schemas for LLM tool use."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_current_time",
                    "description": "获取本机当前日期、星期和具体时间。",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "计算四则运算或幂运算数学表达式。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "纯数字数学表达式，例如 (125 * 8) / 4",
                            }
                        },
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "save_note",
                    "description": "帮用户记录一条语音备忘、灵感或待办事项到本地笔记。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "description": "要记录的备忘内容"}
                        },
                        "required": ["content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_notes",
                    "description": "查看用户最近记录的本地语音备忘和待办事项。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer", "description": "返回最近几条，默认5条"}
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "system_status",
                    "description": "查看本机硬件规格、当前语音运行模式与内存占用情况。",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_timer",
                    "description": "设置一个倒计时提醒，到点后语音提醒用户。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "seconds": {"type": "integer", "description": "倒计时秒数（1到3600）"},
                            "label": {"type": "string", "description": "提醒事项名称"},
                        },
                        "required": ["seconds"],
                    },
                },
            },
        ]

    async def execute(self, name: str, args: dict[str, Any]) -> str:
        """Execute a registered tool safely and return a concise plain-text result."""
        if name == "get_current_time":
            now = datetime.datetime.now().astimezone()
            weekdays = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
            return f"现在是 {now.strftime('%Y年%m月%d日')} {weekdays[now.weekday()]} {now.strftime('%H点%M分')}。"

        if name == "calculate":
            expr = str(args.get("expression", ""))
            return f"计算结果是 {safe_calculate(expr)}。"

        if name == "save_note":
            content = str(args.get("content", "")).strip()
            if not content:
                return "备忘内容为空，未保存。"
            self._notes_path.parent.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
            with self._notes_path.open("a", encoding="utf-8") as fh:
                fh.write(f"- [{stamp}] {content}\n")
            return f"已记下：{content}"

        if name == "list_notes":
            limit = max(1, min(20, int(args.get("limit") or 5)))
            if not self._notes_path.exists():
                return "目前还没有任何备忘记录。"
            lines = [
                ln.strip().lstrip("- ").strip()
                for ln in self._notes_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not lines:
                return "目前还没有任何备忘记录。"
            recent = lines[-limit:]
            return "最近记录：" + "；".join(recent)

        if name == "system_status":
            snap = get_resource_snapshot(hw=self._hw_profile, mode=self._active_mode)
            return (
                f"当前运行在 {snap['mode']} 模式（{snap['tier']} 档），"
                f"设备 {snap['chip']}，总内存 {snap['ram_gb']} GB，"
                f"语音服务进程当前占用约 {snap['process_rss_mb']} MB 内存。"
            )

        if name == "set_timer":
            seconds = max(1, min(3600, int(args.get("seconds") or 60)))
            label = str(args.get("label") or "倒计时").strip()
            self._schedule_timer(seconds, label)
            if seconds >= 60 and seconds % 60 == 0:
                return f"好的，已设置 {seconds // 60} 分钟的{label}提醒。"
            return f"好的，已设置 {seconds} 秒的{label}提醒。"

        return f"未知工具：{name}"

    def _schedule_timer(self, seconds: int, label: str) -> None:
        if self._on_timer is None:
            return
        notify = self._on_timer

        async def _wait_and_fire() -> None:
            try:
                await asyncio.sleep(seconds)
                await notify(f"时间到了，{label}提醒已触发。")
            except asyncio.CancelledError:
                return

        task = asyncio.create_task(_wait_and_fire())
        self._timer_tasks.add(task)
        task.add_done_callback(self._timer_tasks.discard)

    async def close(self) -> None:
        for task in list(self._timer_tasks):
            task.cancel()
        self._timer_tasks.clear()
