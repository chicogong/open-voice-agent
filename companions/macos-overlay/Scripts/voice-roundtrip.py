"""Replay fixed synthetic Mandarin commands through both installed desktop decoders.

Requires Xiao O's two authorized loopback tunnels. No microphone, playback,
desktop control, stored audio or live user content. Run with the app runtime.
"""

import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import aiohttp
import numpy as np
import soxr

COMMANDS = (
    "帮我点预览",
    "帮我点一下预览按钮",
    "为什么天空是蓝色的",
    "帮我点击设置按钮",
    "停一下",
    "打开计算器",
    "帮我找设置",
    "请向下滚动",
)


async def render(session: aiohttp.ClientSession, text: str) -> bytes:
    async with session.ws_connect("ws://127.0.0.1:28202/v1/audio/stream") as socket:
        key = uuid.uuid4().hex
        started = time.monotonic()
        await socket.send_json(
            {"action": "continue-task", "task_id": key, "voice": "zh_ref_studio_vivian", "text": text}
        )
        await socket.send_json({"action": "finish-task", "task_id": key})
        audio = bytearray()
        async for event in socket:
            if isinstance(event.data, bytes):
                if not audio:
                    print(text, "first packet ms", round((time.monotonic() - started) * 1000))
                audio.extend(event.data)
                if len(audio) > 48000 * 15:
                    raise ValueError("unexpected audio length")
            elif event.type == aiohttp.WSMsgType.TEXT and event.json().get("event") == "task-finished":
                if not audio:
                    raise ValueError("empty audio")
                return soxr.resample(np.frombuffer(audio, dtype="<i2"), 24000, 48000).tobytes()
            else:
                break
    raise RuntimeError("incomplete TTS response")


async def replay(data: bytes, remote: bool) -> None:
    models = Path.home() / "Library/Application Support/XiaoO/models"
    args = [sys.executable, "-I", "-m", "open_voice_agent.desktop_audio", str(models), "48000"]
    if remote:
        args.append("--remote-asr")
    proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        output, _ = await asyncio.wait_for(proc.communicate(data), timeout=60)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode:
        raise RuntimeError("decoder failed")
    events = [json.loads(line) for line in output.splitlines()]
    finals = [row["text"] for row in events if row["type"] == "final"]
    print("L40" if remote else "local", finals)
    if len(finals) != len(COMMANDS):
        raise RuntimeError("segmentation mismatch")
    print("exact", sum(a == b for a, b in zip(COMMANDS, finals, strict=True)), "/", len(COMMANDS))


async def main() -> None:
    data = bytearray()
    async with aiohttp.ClientSession(trust_env=False) as session:
        for text in COMMANDS:
            punctuation = "？" if text.startswith("为什么") else "。"
            pcm = await asyncio.wait_for(render(session, text + punctuation), timeout=20)
            data.extend(bytes(48000) + pcm + bytes(96000))
    for remote in (True, False):
        await replay(bytes(data), remote)


if __name__ == "__main__":
    asyncio.run(main())
