# Open Voice Agent v2

极简、低延迟实时流式语音管线：

`麦克风 (16 kHz PCM) -> Silero VAD (ONNX) -> 流式 ASR -> 流式 LLM (SSE) -> 首句急发分句 -> 流式 TTS (24 kHz PCM) -> 连续 AudioWorklet 播放`

## 架构概览

共 12 个核心文件，约 2,100 行代码，前端零框架、零打包器：

- `config.py`：单一配置 dataclass，支持 `OVA_*` 环境变量覆盖。
- `vad.py`：Silero VAD ONNX v5（32 ms 帧、256 ms Pre-roll 防吞字、`speech_start` / `speech_chunk` / `speech_end` / `speech_abort`）。
- `asr.py`：持久化 WebSocket 流式 ASR 客户端（`json-pcm` 二进制帧 → 实时 `partial` / `final`）。
- `llm.py`：OpenAI 兼容 SSE 流式客户端 + 首句急发 `SentenceChunker`（自动清洗 Markdown 符号）。
- `tts.py`：CosyVoice3 双向流式 WebSocket 客户端（预连接、闲置断连无感重连、PCM16 偶数字节对齐）。
- `session.py`：单类 `VoiceSession` 状态机（`idle` / `listening` / `thinking` / `speaking`），通过 4 字节 `turn_id` 音频帧头实现零脏帧打断。
- `server.py`：`aiohttp` HTTP + `/ws` + `/health` 服务，内置优雅停机回收与 `Cache-Control: no-store` 防缓存头。
- `web/`：单屏深色语音界面，内置相位连续 16 kHz AudioWorklet 采集与 70 ms 抖动缓冲 24 kHz 连续环形播放。

## 快速启动

```bash
PYTHONPATH=src python -m open_voice_agent --host 127.0.0.1 --port 8766
```

常用环境变量：

- `OVA_ASR_URL`（流式 ASR WebSocket 地址）
- `OVA_LLM_BASE_URL` / `OVA_LLM_MODEL` / `OVA_LLM_API_KEY`
- `OVA_TTS_URL` / `OVA_TTS_SAMPLE_RATE` / `OVA_TTS_VOICE`
- `OVA_VAD_MODEL` / `OVA_SILENCE_MS`

## 质量门禁

```bash
ruff check src tests scripts examples
mypy src/open_voice_agent
python scripts/check_docs.py
python scripts/audit_privacy.py
node --check src/open_voice_agent/web/app.js
PYTHONPATH=src pytest -v tests
```
