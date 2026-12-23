"""Minimal runnable example: live screen vision + L1 Skydive-style highlight tool.

Run against any OpenAI-compatible VLM endpoint (OpenAI, Gemini, Qwen3.5-4B-FP8, etc.):

    python3 examples/screen_vision_guide.py docs/assets/ui-studio-8ch.png \\
        --base-url http://127.0.0.1:18303/v1 --model Qwen/Qwen3.5-4B-FP8
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import time
from pathlib import Path

from open_voice_agent import LatestFrameBuffer, ScreenPoint, VisionFrame, build_screen_point_tool
from open_voice_agent.llm.openai_compat import OpenAICompatibleLlm
from open_voice_agent.runtime.providers import ToolCall


async def run(image_path: Path, base_url: str, model: str, question: str) -> None:
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    frame = VisionFrame(
        mime_type=mime,
        data_base64=base64.b64encode(image_path.read_bytes()).decode("ascii"),
        captured_at_ms=int(time.time() * 1000),
        source="screen",
    )
    buffer = LatestFrameBuffer(max_frames=4, max_age_ms=60_000)
    buffer.push(frame)

    async def on_highlight(point: ScreenPoint) -> None:
        print(f"[OVERLAY] x={point.x} y={point.y} label={point.label!r}")

    tool = build_screen_point_tool(on_highlight)
    llm = OpenAICompatibleLlm(
        base_url=base_url,
        model=model,
        system_prompt="You are a concise voice screen guide. Call highlight_screen_element to point at UI controls.",
        max_tokens=160,
        temperature=0.0,
        vision_detail="low",
    )
    llm.set_image_supplier(lambda: buffer.latest(1))
    try:
        async for item in llm.stream_with_tools((), question, (tool,)):
            if isinstance(item, ToolCall):
                raw_result = tool.handler(item.arguments)
                result_text = await raw_result if not isinstance(raw_result, str) else raw_result
                print("[TOOL RESULT]", result_text)
            else:
                print(item, end="", flush=True)
        print()
    finally:
        await llm.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen vision + highlight_screen_element example.")
    parser.add_argument("image", type=Path, help="Screenshot path (PNG/JPEG)")
    parser.add_argument("--base-url", default="http://127.0.0.1:18303/v1")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B-FP8")
    parser.add_argument("--question", default="Point to the main Start button using highlight_screen_element.")
    args = parser.parse_args()
    asyncio.run(run(args.image, args.base_url, args.model, args.question))


if __name__ == "__main__":
    main()
