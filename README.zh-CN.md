# Open Voice Agent v2

[English](README.md) | [中文](README.zh-CN.md)

自适应、低延迟、多模式实时流式语音助手工作台，一条命令即可在笔记本或工作站运行：

`麦克风 (16 kHz PCM) -> Silero VAD (ONNX) -> ASR (本地 ONNX / 远端 WS) -> LLM + 本地工具 (Ollama / OpenAI 兼容 SSE) -> 首句急发分句 -> TTS (Kokoro ONNX / macOS Say / 远端 WS) -> 连续 AudioWorklet 播放 (WSOLA)`

## 核心亮点

- **多模式硬件自适应**：自动探测 CPU / 内存 / GPU（`lite` / `standard` / `pro`），在 `auto`、`remote`、`local-onnx`、`local-lite`、`local-mlx` 与 `hybrid` 之间自动选择最佳管线。
- **真正可用的离线本地后端**：内置 Sherpa-ONNX `x-asr` 流式 Transducer ASR、Kokoro-82M int8 24 kHz TTS、零下载 `macOS Say` 兜底，以及本地 Ollama 自动路由（`11434/v1`）。
- **内置语音工具箱**：支持语音触发本地工具（`get_current_time`、`calculate`、`save_note`、`list_notes`、`set_timer`、`system_status`），内置 AST 沙箱与参数安全裁剪。
- **TaskId / RoundId / TextIdx 结构化遥测**：零开销行缓冲 JSONL 日志（通过原子软链指向 `~/.open-voice-agent/logs/latest.jsonl`），完整记录四段首句时延（`first_sentence_ms`、`tn_first_ms`、`first_audio_ms`、`playback_start_ms`）及 `asr_ms`、`llm_ttft_ms`、`tts_ttfa_ms`、`e2e_ttfa_ms`、`rss_mb`。
- **流畅 Web 工作台与管理台（`⌘K`）**：零打包 60/120fps Canvas 2D 声波可视化、AudioWorklet WSOLA 互相关变速播放（`1.0x–1.35x`）、4 字节 `turn_id` 零脏帧打断，以及 AI 一键参数调优。

## 环境要求与安装

- **Python 版本**：`>= 3.11`（详见 `pyproject.toml`）。
- **版本说明**：当前仓库 `main` 源码版本为 **`v2.0.0`**，而 PyPI / GitHub Release 上最新已发布版本仍为 `0.4.0`。如需体验 v2 本地离线模型、管理台与 `TextIdx` 遥测，请直接从源码安装：

```bash
# 从源码安装 v2.0.0（注册 `ova` 命令行入口）
pip install -e .

# 可选：为 `local-onnx` 离线模式安装本地 ONNX 语音运行时
pip install sherpa-onnx onnxruntime

# 下载离线模型（Silero VAD + x-asr + Kokoro int8）到 `.models/`
python scripts/download_models.py
```

## 快速启动

```bash
# 1. 检测硬件规格、已安装运行时与推荐模式
PYTHONPATH=src python -m open_voice_agent --doctor

# 2. 按硬件与本地服务自动适配启动（源码安装后也可直接运行 `ova --port 8766 --mode auto`）
PYTHONPATH=src python -m open_voice_agent --port 8766 --mode auto
```

浏览器打开 `127.0.0.1:8766`，按 `Space` 开始对话，`Esc` 随时打断，按 `⌘K` / `Ctrl+K` 打开管理台与 AI 参数调优器。

### 常用环境变量

- `OVA_MODE`（`auto` | `remote` | `local-onnx` | `local-lite` | `local-mlx` | `hybrid`）
- `OVA_MODELS_DIR`（包含 `silero_vad.onnx`、`x-asr/`、`kokoro/` 的本地模型目录）
- `OVA_OLLAMA_BASE_URL` / `OVA_OLLAMA_MODEL`（用于 `local-*` 模式）
- `OVA_ASR_URL` / `OVA_LLM_BASE_URL` / `OVA_LLM_MODEL` / `OVA_LLM_API_KEY` / `OVA_TTS_URL`
- `OVA_TTS_VOICE` / `OVA_TTS_CLAUSE_QUEUE_SIZE`（默认 `16`） / `OVA_PLAYBACK_SPEED` / `OVA_SILENCE_MS` / `OVA_VAD_THRESHOLD` / `OVA_BARGE_IN_FRAMES`

管理台保存的默认配置（`~/.open-voice-agent/config.json`）会在启动时自动加载，并可被显式 `OVA_*` 环境变量覆盖。

## 架构概览

精简 Python 模块 + 3 个零框架前端文件（`web/index.html`、`web/style.css`、`web/app.js`）：

- `config.py`：单一 `VoiceConfig` dataclass，支持 `~/.open-voice-agent/config.json` 持久化与 `OVA_*` 环境变量覆盖（含 `tts_clause_queue_size=16` 与 `svad_veto_wait_ms=200`）。
- `hardware.py`：零依赖 Apple Silicon / NVIDIA / CPU 探测、档位分级、异步端口探活与 RSS 监控。
- `backends.py`：线程安全的 `LocalSherpaAsr`、`LocalKokoroTts`、`MacOsSayTts` 以及按模式路由的 `build_*_backend` 工厂。
- `vad.py`：零分配 Silero VAD ONNX v5（`91.4 µs/帧`，`350x` 实时率）。
- `asr.py` / `llm.py` / `tts.py`：持久化流式 WS/SSE 客户端（带重连锁）、并行 ASR 热词/上下文注入、带 Markdown 状态机的双轨 `SentenceChunker`、Ollama 工具调用兼容与 `Pcm16Aligner`。
- `session.py`：`VoiceSession` 状态机，支持动态静音保持、回声收敛打断宽限、可选异步 SVAD 噪声否决（默认关闭）、热切模式与 4 字节 `turn_id` 二进制帧。
- `tools.py` / `optimizer.py` / `telemetry.py`：沙箱本地工具箱、遥测驱动的 AI 配置调优器与原子 JSONL 会话日志。
- `server.py`：`aiohttp` HTTP + `/ws` + 管理台 REST API（`/health`、`/api/hardware`、`/api/config`、`/api/ai-optimize`、`/api/logs/latest`）。

深入架构与遥测设计详见：
- [docs/voice-architecture-upgrades.md](docs/voice-architecture-upgrades.md)
- [docs/streaming-telemetry-and-relay-boundary.md](docs/streaming-telemetry-and-relay-boundary.md)

## 实测基准（Apple M3 Pro · 36 GB RAM）

| 组件 | 指标 | 实测结果 |
| --- | --- | --- |
| 基础服务启动（`--doctor`） | 进程 RSS | `48.4 MB` |
| Silero VAD ONNX（零分配） | 500 帧（16s 音频） | `45.7 ms`（`91.4 µs/帧`，`350.2x` RT） |
| `SessionTelemetry` JSONL | 1,000 条事件 | `6.0 ms`（`6.0 µs/事件`） |
| AudioWorklet WSOLA（±48 互相关） | 15s @ 48 kHz | `109.8 ms`（`136.7x` RT，`0` NaN） |
| 本地 `x-asr` + `Kokoro` int8 | 离线闭环 | `2.5x` RT ASR / `1.5x` RT TTS（合计 `840 MB` RSS） |

## 质量门禁

```bash
PYTHONPATH=src pytest --cov=open_voice_agent -v tests
ruff check src tests scripts examples
mypy src/open_voice_agent
python scripts/check_docs.py
python scripts/audit_privacy.py
node --check src/open_voice_agent/web/app.js
```
