#!/usr/bin/env python3
"""Dual-protocol sherpa-onnx streaming ASR WebSocket server (for l40:18302).

Exposes two WebSocket endpoints on the same server with zero GPU VRAM usage:
1. ``/v1/realtime`` (``?intent=transcription``): Standard OpenAI Realtime
   Transcription API (``transcription_session.update``, ``input_audio_buffer.append``,
   ``input_audio_buffer.commit``, ``input_audio_buffer.clear``).
2. ``/ws/asr``: Low-overhead binary PCM16LE profile with ``utterance_id`` correlation
   (raw binary PCM16LE frames + JSON ``end`` / ``reset``).

Explicitly pins fp32 ``encoder.onnx`` and ``decoder.onnx`` (avoiding int8 drift)
and exposes ``--tail-pad-s`` (default ``0.25``) to benchmark tail-silence latency.
"""

from __future__ import annotations

import argparse
import base64
import json
import uuid
from pathlib import Path
from typing import Any


def build_paraformer_recognizer(
    *,
    model_dir: Path,
    encoder: Path | None = None,
    decoder: Path | None = None,
    tokens: Path | None = None,
    num_threads: int = 4,
    sample_rate: int = 16_000,
) -> Any:
    """Create a sherpa-onnx OnlineRecognizer explicitly pinned to fp32 encoder/decoder."""
    import sherpa_onnx

    enc_path = encoder or (model_dir / "encoder.onnx")
    dec_path = decoder or (model_dir / "decoder.onnx")
    tok_path = tokens or (model_dir / "tokens.txt")
    for label, path in (("encoder", enc_path), ("decoder", dec_path), ("tokens", tok_path)):
        if not path.is_file():
            raise FileNotFoundError(f"missing pinned {label} file: {path}")

    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=str(tok_path),
        encoder=str(enc_path),
        decoder=str(dec_path),
        num_threads=num_threads,
        sample_rate=sample_rate,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
    )


def create_asr_server_app(
    recognizer: Any,
    *,
    sample_rate: int = 16_000,
    tail_pad_s: float = 0.25,
) -> Any:
    """Create an aiohttp app serving ``/health``, ``/ws/asr``, and ``/v1/realtime``."""
    import numpy as np
    from aiohttp import WSMsgType, web

    tail_samples = np.zeros(int(sample_rate * tail_pad_s), dtype=np.float32)

    def _decode_stream(stream: Any) -> str:
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return str(recognizer.get_result(stream)).strip()

    async def health(_: Any) -> Any:
        return web.json_response(
            {
                "status": "ok",
                "sample_rate": sample_rate,
                "tail_pad_s": tail_pad_s,
                "endpoints": ["/v1/realtime", "/ws/asr"],
            }
        )

    async def ws_json_pcm(request: Any) -> Any:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        stream = recognizer.create_stream()
        utterance_id = 1
        last_text = ""

        async for msg in ws:
            if msg.type is WSMsgType.BINARY:
                if not msg.data:
                    continue
                samples = np.frombuffer(msg.data, dtype="<i2").astype(np.float32) / 32768.0
                stream.accept_waveform(sample_rate, samples)
                text = _decode_stream(stream)
                if text and text != last_text:
                    last_text = text
                    await ws.send_json({"type": "partial", "text": text, "utterance_id": utterance_id})
            elif msg.type is WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                msg_type = payload.get("type")
                req_uid = payload.get("utterance_id")
                if isinstance(req_uid, int) and not isinstance(req_uid, bool):
                    utterance_id = req_uid
                if msg_type == "end":
                    if tail_samples.size > 0:
                        stream.accept_waveform(sample_rate, tail_samples)
                    stream.input_finished()
                    text = _decode_stream(stream)
                    await ws.send_json({"type": "final", "text": text, "utterance_id": utterance_id})
                    stream = recognizer.create_stream()
                    utterance_id += 1
                    last_text = ""
                elif msg_type == "reset":
                    stream = recognizer.create_stream()
                    last_text = ""
        return ws

    async def ws_openai_realtime(request: Any) -> Any:
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        await ws.send_json(
            {
                "type": "transcription_session.created",
                "session": {"id": session_id, "input_audio_format": "pcm16"},
            }
        )
        stream = recognizer.create_stream()
        item_id = f"item_{uuid.uuid4().hex[:12]}"
        last_text = ""

        async for msg in ws:
            if msg.type is not WSMsgType.TEXT:
                continue
            try:
                payload = json.loads(msg.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            msg_type = payload.get("type")
            if msg_type == "transcription_session.update":
                await ws.send_json(
                    {
                        "type": "transcription_session.updated",
                        "session": payload.get("session", {}),
                    }
                )
            elif msg_type == "input_audio_buffer.append":
                raw_b64 = payload.get("audio")
                if not isinstance(raw_b64, str) or not raw_b64:
                    continue
                pcm_bytes = base64.b64decode(raw_b64)
                samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
                stream.accept_waveform(sample_rate, samples)
                text = _decode_stream(stream)
                if text and text != last_text:
                    delta = text[len(last_text) :] if text.startswith(last_text) else text
                    last_text = text
                    if delta:
                        await ws.send_json(
                            {
                                "type": "conversation.item.input_audio_transcription.delta",
                                "item_id": item_id,
                                "content_index": 0,
                                "delta": delta,
                            }
                        )
            elif msg_type == "input_audio_buffer.commit":
                if tail_samples.size > 0:
                    stream.accept_waveform(sample_rate, tail_samples)
                stream.input_finished()
                text = _decode_stream(stream)
                await ws.send_json(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item_id,
                        "content_index": 0,
                        "transcript": text,
                    }
                )
                stream = recognizer.create_stream()
                item_id = f"item_{uuid.uuid4().hex[:12]}"
                last_text = ""
            elif msg_type == "input_audio_buffer.clear":
                stream = recognizer.create_stream()
                item_id = f"item_{uuid.uuid4().hex[:12]}"
                last_text = ""
        return ws

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/ws/asr", ws_json_pcm)
    app.router.add_get("/v1/realtime", ws_openai_realtime)
    return app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dual-protocol sherpa-onnx streaming ASR server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18302)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, help="Explicit fp32 encoder.onnx path")
    parser.add_argument("--decoder", type=Path, help="Explicit fp32 decoder.onnx path")
    parser.add_argument("--tokens", type=Path, help="Explicit tokens.txt path")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--sample-rate", type=int, default=16_000)
    parser.add_argument(
        "--tail-pad-s",
        type=float,
        default=0.25,
        help="Tail silence padding in seconds on utterance commit (default: 0.25s, down from 0.50s)",
    )
    return parser


def main() -> None:
    from aiohttp import web

    args = build_parser().parse_args()
    recognizer = build_paraformer_recognizer(
        model_dir=args.model_dir,
        encoder=args.encoder,
        decoder=args.decoder,
        tokens=args.tokens,
        num_threads=args.num_threads,
        sample_rate=args.sample_rate,
    )
    app = create_asr_server_app(
        recognizer,
        sample_rate=args.sample_rate,
        tail_pad_s=args.tail_pad_s,
    )
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
