# 小O · Open Voice Agent

<p align="center">
  <img src="docs/assets/xiao-o-mascot.svg" alt="小O (Xiao O) — 看得见、听得着的桌面语音助理" width="136" height="136" />
</p>

**v0.5 桌面自主操作开发预览** · 在 macOS 源码目录运行 `uv sync --frozen --extra llm`，再运行 `.venv/bin/ova desktop`。按 ⌃⌥空格唤醒小O，点击「练习」或选择窗口。安装本地语音运行环境后，点「开麦」即可连续提问并打断播报。默认本机识字，开启视觉模型后可连续追问。勾选「自主操作」，绑定最多三个窗口，核对计划后可连续点击、输入空白字段、滚动和切换窗口。插话可中止剩余步骤。[使用说明](docs/desktop-guide.md) · [实测记录](docs/desktop-validation.md) · [后续规划](docs/desktop-strategy.md)

**Build 5** · 点「迷你」保留会话并缩小面板，点「停止」关麦。现在也能说「别再点了」「小O，马上停止」。[开源复用清单](docs/desktop-upstreams.md) · [第三方许可与署名](companions/macos-overlay/THIRD_PARTY_NOTICES.txt)

[English](https://github.com/chicogong/open-voice-agent#readme) | [简体中文](https://github.com/chicogong/open-voice-agent/blob/main/README.zh-CN.md)

[![PyPI](https://img.shields.io/pypi/v/open-voice-agent?color=0284c7&label=pypi)](https://pypi.org/project/open-voice-agent/)
[![Release](https://img.shields.io/github/v/release/chicogong/open-voice-agent?color=111827&label=release)](https://github.com/chicogong/open-voice-agent/releases)
[![CI](https://github.com/chicogong/open-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/chicogong/open-voice-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10--3.13-2563eb.svg)](pyproject.toml)
[![Core Deps](https://img.shields.io/badge/core%20deps-0%20(stdlib)-16a34a.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b.svg)](LICENSE)

一个零核心依赖、Provider 无关的 **全双工语音 × 实时屏幕理解** Python 运行时内核，并配套超轻原生 **macOS L1 悬浮指路伴生端（Skydive 体验，`123 KB`，无需辅助功能权限）**。

Open Voice Agent 专注解决语音 Demo 与可信对话运行时之间最难的工程边界：一轮对话何时开始和结束、如何区分附和（backchannel）/回声与真实插话（barge-in）、哪些迟到输出必须丢弃，以及用户端究竟听到了哪些音频。

<p align="center">
  <img src="docs/assets/studio-hero.png" alt="Open Voice Agent Studio — 实时波形、端到端首帧与 100% 播放事实对齐" width="100%" />
  <br />
  <em>本机真实 4 模型零 Mock 浏览器实测（Silero VAD + X-ASR + Ollama Qwen3 + Kokoro TTS，100% 离线，$0/min），支持多场景人设热切换与播放事实（Playout Truth）闭环校验。</em>
</p>

## 核心特点

| 能力 | 这里的不同点 |
| --- | --- |
| 零核心依赖内核 | `dependencies = []` — 纯 Python 异步核心（`AgentSession`、`RoundController`、`PlaybackLedger`、`TurnDecisionEngine`），不引入 `numpy` 或重型推理框架即可导入 |
| 播放事实级打断 | 分开记账“已生成、已发送、浏览器确认播放”；被打断的轮次严格按用户实际听到的文本回写对话历史 |
| 默认开启 Smart Turn | `TurnDecisionEngine`（`LocalRuleTurnEngine`、`SmartTurnEngine` 含 `LinguisticEotPredictor` / 可选 `OnnxEotPredictor`、`TurnPilotBridgeAdapter`）开箱支持附和忽略、回声抑制、思考停顿等待与真实打断 |
| 流式工具调用 | `ToolCallingLLMProvider` 支持流式 Function Calling、工具执行中实时打断取消（`0` 脏事件）与 `TurnPolicy.max_response_chars` 口语长度护栏 |
| 双流式 WebSocket TTS/ASR | 零核心依赖 `WebSocketStreamingTTSProvider` 与 `WebSocketStreamingAsrProvider`，Ollama + L20 CosyVoice-Turbo 真实端到端首音压至 **692.0 ms P50**（较 Kokoro CPU `1,574.2 ms` 降 `56.0%`），取消延迟 `0.82 ms` |
| 原生 S2S 与本地/云端 LLM | 原生支持本地 Ollama（`qwen3:4b-instruct`）、任意 OpenAI-compatible SSE（OpenAI、DeepSeek、通义千问、Groq、SiliconFlow、vLLM）及零依赖 `WebSocketRealtimeSpeechProvider`（OpenAI Realtime / Gemini Live） |
| 8 套真实场景 Agent | 内置 `Nova`、`林工`（面试官）、`Alex`（英语陪练）、`苏总监`（产品顾问）、`小安`（售后专家）、`译者`（实时同传）、`小途`（接待/导览）、`纪要官`（摘要简报），含默认模式、VAD 档案与热词元数据 |
| 3 套可切换控制台 UI | 通过顶栏或 `?ui=studio\|minimal\|broadcast` 实时切换（8 通道硬件 `控制台`、暖米色陪伴感 `极简`、高对比度暗色 `导播台`），实时展示多轮 P50/P95 与 `outputLatency` |
| 实时同声传译与预翻译 | 零依赖 `IncrementalSentenceSegmenter` + `SimultaneousTranslator`（140ms 防抖投机预翻译、LRU 缓存、滚动上下文、术语表、数字精确保真护栏）及 `ova interpret` CLI |
| 混合检索 RAG、长期记忆与 Skill | 本地 SQLite FTS5 增量索引（`ova kb`）、可插拔 `HybridKnowledgeRetriever`（`0.85 vector + 0.15 lexical` 线性融合）、带来源/置信度/TTL 的持久化记忆（`ova memory`）、原生工具（`build_memory_tools` / `build_knowledge_tools`）与 [`skills/open-voice-agent/SKILL.md`](skills/open-voice-agent/SKILL.md) |
| 中立四路基准横评 | `ova bench --four-way --suite barge-in-800ms --turn-engine smart-turn` 一键横评本地零成本、海外级联、国内云端与原生 S2S 及 `+800 ms` 动态打断；详见 [行业基准测试与框架对比](docs/benchmarks-and-comparison.md) |

## 典型应用场景

- **开发者语音副驾**：对接 MCP 工具服务器，免手操作查文档、派任务、听执行进展。
- **实时双语同声传译**：`broadcast` 导播台模式提供防抖预翻译字幕、数字保真校对与低延迟目标语种 TTS。
- **技术面试与外语陪练**：使用 `interviewer` 与 `coach` 角色配合 SmartTurn EOT 练习自然打断与追问。
- **知识库简报与客服接待**：将 `briefing` / `support` / `concierge` 与本地混合 RAG、长期记忆工具和慢工具垫场话术组合使用。

## 安装、Docker 快速启动与发布

```bash
# 从 PyPI 安装零核心依赖运行时
pip install open-voice-agent
# 如需浏览器工作台与流式 LLM 扩展：
pip install "open-voice-agent[browser,llm]"

# 或通过 Docker 一键启动：
docker compose up --build
python3 scripts/deploy_smoke.py --url http://127.0.0.1:8765
```

已通过 OIDC Trusted Publishing 正式发布至 [PyPI](https://pypi.org/project/open-voice-agent/)（`.github/workflows/publish-pypi.yml`，零密钥 + 数字签名证明）。记忆来源与 TTL 设计详见 [知识库与记忆架构](docs/knowledge-and-memory.md)。

## 实时屏幕理解与 macOS L1 悬浮指路（开源 Skydive 体验）

- **浏览器端屏幕共享（默认关闭，仅内存不落盘）**：`getDisplayMedia` 自适应采样（`1280px JPEG q=0.82`，说话 `1 fps` / 静默 `0.33 fps` + **16×16 亮度帧差去重**），停止共享或断开 WS 立即清空。
- **多模态 `OpenAICompatibleLlm` + `point_2d` 定位工具**：零依赖 `LatestFrameBuffer`、`ScreenPoint`、`parse_point_2d()`、`build_screen_point_tool()`（可运行示例见 [`examples/screen_vision_guide.py`](examples/screen_vision_guide.py)）。
- **原生 macOS 伴生端（`companions/macos-overlay/`）**：**123 KB** Swift 6 / AppKit 透明鼠标穿透悬浮圆环（**无需辅助功能权限**）：

```bash
make -C companions/macos-overlay build
python3 companions/macos-overlay/point_cli.py "屏幕上的某个按钮名" \
  --base-url http://127.0.0.1:18303/v1 --model Qwen/Qwen3.5-4B-FP8
```

<p align="center">
  <img src="docs/assets/vision-grounding-demo.png" alt="4K 界面截图 GUI 定位实测 — 4/4 point_2d 命中按钮中心" width="100%" />
  <br />
  <em>实测 <code>Qwen/Qwen3.5-4B-FP8</code> 在 4K 截图上的 <code>point_2d</code> 定位：4/4 正中目标按钮（1.1–1.5 s），看屏到 CosyVoice3 双流式开口首音 <code>457.3 ms</code>。</em>
</p>

## 实测延迟与热路径性能（2026-12）

| 链路 | 首音 / TTFT | 说明 |
| --- | ---: | --- |
| **L40 `Qwen3-4B` + L40 Sherpa ASR + L20 CosyVoice3** | **`343.3 ms`** | 全链路双流式实时语音（多人设 `263–475 ms`） |
| **L40 `Qwen3.5-4B-FP8` VLM + L20 CosyVoice3** | **`457.3 ms`** | 1280px 截图 TTFT `107–184 ms`，11px OCR 与 4K 定位均 4/4 |
| **本地 Ollama `qwen3:4b` + L20 CosyVoice3** | **`692.0 ms P50`** | 较 Kokoro CPU 降 `56.0%`，取消延迟 `0.82 ms` |
| **100% 本地离线 CPU（`$0/min`）** | **`1,574.2 ms`** | Silero + X-ASR + Ollama + Kokoro，零云端调用 |

本地热路径微基准（`scripts/bench_hotpath.py`，LRU 缓存 + WAL + 预分词快照）：
`kb_fts5_search` **`378.1 → 1.1 µs`（`344×`）** · `memory_recall` **`188.8 → 0.8 µs`（`236×`）** · `segmenter_push` **`0.55 µs`**。

## 3 套可切换控制台 UI（8 场景 Agent）

可在顶栏或通过 `?ui=studio|minimal|broadcast` 实时切换：

| `studio`（硬件控制台 · 8 通道） | `minimal`（暖色极简陪伴） | `broadcast`（暗色导播台） |
| :---: | :---: | :---: |
| ![Studio 8-channel console](docs/assets/ui-studio-8ch.png) | ![Warm minimal companion](docs/assets/ui-minimal-warm.png) | ![Dark broadcast interpreter desk](docs/assets/ui-broadcast-desk.png) |

## 架构与播放事实级打断

<p align="center">
  <img src="docs/assets/barge-in-sequence.svg" alt="播放事实级打断、Smart Turn 与 Turn 级取消架构图" width="100%" />
</p>

所有阶段均通过 `open_voice_agent.runtime` 中的类型化协议解耦，并已预留原生端到端语音协议（`RealtimeSpeechProvider`）。

## 端到端延迟拆解与 Developer Lab

<p align="center">
  <img src="docs/assets/latency-waterfall.svg" alt="真实 4 模型端到端延迟瀑布图与双流式 TTS 提速对比" width="100%" />
</p>

<details>
<summary><strong>展开查看 Developer Lab 实时观测面板（本机真实 4 模型实测截图）</strong></summary>

<p align="center">
  <img src="docs/assets/developer-lab.png" alt="Open Voice Agent Developer Lab — 5 段延迟瀑布、播放事实与 Smart Turn 决策时间线" width="100%" />
</p>

</details>

## 快速开始

### 1. 10 行 Python 接入（零下载体验）

```python
import asyncio
from open_voice_agent import VoiceAgent


async def main() -> None:
    async with VoiceAgent.mock() as agent:
        reply = await agent.ask("你好，请简短介绍一下你自己。")
        print(reply.assistant_text, len(reply.audio_frames))


asyncio.run(main())
```

切换到任意 OpenAI-compatible 接口（未设置 API Key 时自动回退本地 Ollama）：

```bash
export OVA_LLM_API_KEY="sk-..."
export OVA_LLM_BASE_URL="https://api.deepseek.com/v1"
export OVA_LLM_MODEL="deepseek-chat"
```

```python
async with VoiceAgent.from_env() as agent:
    reply = await agent.ask("语音 Agent 里最难处理的打断问题是什么？")
```

### 2. 零下载浏览器演示

```bash
uv sync --frozen --extra browser
uv run ova browser --mock
```

打开 <http://127.0.0.1:8765>，点击 **用示例音频测试**，即可查看实时 VAD 事件、Smart Turn 决策、播放记账与单轮延迟时间线。

### 3. 运行多轮打断与故障注入基准测试

```bash
uv run ova bench --suite default
uv run ova bench --suite barge-in-stress
uv run ova bench --suite fault-injection --json
```

### 4. 启动完整本地 ASR + LLM + TTS 语音链路

环境要求：Python 3.10–3.13、[uv](https://docs.astral.sh/uv/)、以及本地 [Ollama](https://ollama.com/)（或使用 `--llm-provider openai` 接入云端/vLLM）。

```bash
uv sync --frozen --extra dev --extra browser --extra asr --extra llm --extra tts
uv run ova vad download
uv run ova asr download
uv run ova tts download

ollama pull qwen3:4b-instruct
ollama serve
```

先通过 60 秒热启动软件门禁，再运行预检与启动：

```bash
uv run ova quickstart --golden-run --json
uv run ova doctor
uv run ova start
```

或使用 OpenAI-compatible 云端 / vLLM 后端启动：

```bash
uv run ova browser --asr --llm --llm-provider openai \
  --llm-base-url https://api.deepseek.com/v1 \
  --llm-model deepseek-chat --tts
```

Smart Turn 默认开启，如需关闭可传 `--no-smart-turn`。当前诊断服务仅监听 `127.0.0.1`，没有认证和 TLS，请勿直接暴露到公网。

## 常用 CLI 命令

| 目标 | 命令 |
| --- | --- |
| 零下载浏览器演示 | `uv run ova browser --mock` |
| 确定性 4 轮打断演示 | `uv run ova demo` |
| 多轮打断 / 故障注入基准测试 | `uv run ova bench --suite barge-in-stress` |
| 增量索引 / 检索本地知识库 | `uv run ova kb index ./docs` / `uv run ova kb search "关键词"` |
| 添加 / 查询 / 遗忘长期记忆 | `uv run ova memory add key val` / `list` / `forget key` |
| 实时文本同声传译 CLI | `uv run ova interpret --target en-US` |
| 检查推荐本地环境 | `uv run ova doctor` |
| 60 秒热缓存完整链路门禁 | `uv run ova quickstart --golden-run --json` |
| 启动完整本地语音对话 | `uv run ova start` |
| 接入 OpenAI-compatible LLM 启动浏览器 | `uv run ova browser --asr --llm --llm-provider openai --tts` |
| 单阶段验证 VAD / ASR / LLM / TTS | `uv run ova {vad,asr,llm,tts} validate ...` |
| 校验 Replay 语料校验和 | `uv run ova replay check manifest.json` |

## 代码装配与自定义 Adapter

使用声明式 `BrowserServerConfig` 启动浏览器服务：

```python
from open_voice_agent.transport import BrowserServerConfig, run_browser_server

run_browser_server(
    BrowserServerConfig(
        host="127.0.0.1",
        port=8765,
        enable_asr=True,
        enable_llm=True,
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        enable_tts=True,
        smart_turn=True,
    )
)
```

如需自定义传输层或第三方模型，通过 `AgentSession.from_config(AgentSessionConfig(...), AgentProviders(...), ...)` 组合核心运行时。完整可运行且通过严格类型检查的第三方示例见 [`examples/custom_llm.py`](examples/custom_llm.py)。

## 代码结构

```text
src/open_voice_agent/
├── agent.py       # 高层 VoiceAgent 外观（10 行接入）
├── personas.py    # 8 套内置真实语音人设（模式、VAD 档案、热词、Prompt、TTS）
├── knowledge.py   # SQLite FTS5 增量知识库、HTTP RAG 与 HybridKnowledgeRetriever
├── memory.py      # 带来源/置信度/TTL 的 SQLite 持久化记忆与原生工具
├── interpreter.py # 增量分句器与防抖实时同声传译
├── vision.py      # 零依赖画面帧缓冲、parse_point_2d 与 highlight_screen_element 工具
├── runtime/       # AgentSession、RoundController、PlaybackLedger、TurnDecisionEngine、事件与契约
├── audio/         # 与 Transport 无关的有状态 PCM 标准化
├── vad/           # Silero VAD、自适应端点策略、Profile 与评测
├── asr/           # StreamingAsr / AsyncStreamingAsr 契约与本地/WS Adapter
├── llm/           # OllamaStreamingLlm 与零依赖 OpenAICompatibleLlm
├── tts/           # 分句/双流式 TTS 契约与 Kokoro/WS Adapter
├── evaluation/    # SessionScenarioRunner、ova bench、Replay、精度与 VAD 语料评测
├── protocol/      # 版本化浏览器 WebSocket v1 类型化消息
├── transport/     # 零依赖 BrowserServerConfig 与惰性加载浏览器服务
└── browser/       # 本地对话界面（3 套主题、1024-sample AudioWorklet + Developer Lab）
```

## 文档导航

建议从 [文档总览](docs/README.md) 进入：

- **基准测试与战略**：[行业基准测试与框架对比 (2026)](docs/benchmarks-and-comparison.md)、[语音技术栈战略 RFC (2026-12)](docs/rfc-voice-stack-strategy-2026-12.md)、[开源生态调研 (2026)](docs/open-source-landscape.md)、[路线图](docs/roadmap.md)
- **架构与接口**：[架构说明](docs/architecture.md)、[知识库与记忆架构](docs/knowledge-and-memory.md)、[API 与包结构设计](docs/api-design.md)、[API 兼容策略](docs/api-compatibility.md)、[Provider 契约](docs/providers.md)、[WebSocket 协议](docs/protocol.md)
- **测试与验证**：[测试策略](docs/testing.md)、[15 分钟首次物理语音对话](docs/first-conversation.md)、[TurnPilot 集成与基准设计](docs/turnpilot-integration-and-benchmarks.md)、[确定性 Replay](docs/replay.md)
- **工程规范**：[贡献指南](CONTRIBUTING.md)、[安全策略](SECURITY.md)

## License

MIT。可选依赖和模型文件各自保留原许可证。
