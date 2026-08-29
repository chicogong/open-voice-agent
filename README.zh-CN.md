# Open Voice Agent

[English](https://github.com/chicogong/open-voice-agent#readme) | [简体中文](https://github.com/chicogong/open-voice-agent/blob/main/README.zh-CN.md)

一个本地优先、Provider 无关、支持可靠打断的实时 Voice Agent Runtime。

Open Voice Agent 关注语音 Demo 和可信对话运行时之间最难的边界：一轮对话何时开始和结束、用户插话应该取消哪些任务、哪些迟到输出必须丢弃，以及用户端究竟播放了哪些音频。

> 当前状态：Pre-alpha（`0.1.0.dev0`）。本地级联链路已经能够真实运行并通过模型测试，但 Python API 和 WebSocket 协议尚未稳定。

## 当前能做什么

| 已实现 | 当前边界 |
| --- | --- |
| 本地对话界面：VAD -> 流式 ASR -> LLM -> 流式 TTS，并支持音频文件测试输入 | 只监听本机回环，没有认证和 TLS；文件测试不能证明物理麦克风 |
| Turn 级插话打断和迟到输出拒绝 | 尚未实现语义结束判断与误打断恢复 |
| 已生成/已发送/已播放音频记账和延迟事件 | 无头浏览器播放不等于真实扬声器、回声验证 |
| 可替换的类型化 Provider，以及 warmup/close 生命周期 | Python 公共接口仍是实验性 |
| 确定性 Replay 和已标注 VAD 报告 | 当前标注控制样本为本地合成，仍需经授权的真实设备语料 |
| Python 3.10–3.13 CI，以及可选真实模型/浏览器门禁 | CI 不下载模型，也不调用真实 Provider |

功能 TODO 与发布门槛只在[路线图](docs/roadmap.md)维护；证据分层和精确复现命令见[测试说明](docs/testing.md)。

## 项目优势

| 能力 | 这里的不同点 |
| --- | --- |
| 正确打断 | ASR、LLM、TTS 和传输任务按 turn 隔离，迟到输出不会污染下一轮 |
| 播放事实 | 分开记录“已生成、已发送、浏览器确认播放”，不把发送成功当成用户听到 |
| 可测延迟 | 使用同一条单调时钟时间线覆盖 VAD 结束到浏览器播放 |
| 真实本地验证 | Silero、X-ASR、Qwen3、Kokoro 都有真实模型门禁，不只有 Fake Provider |
| 模块可替换 | ASR、LLM、TTS、VAD 策略和 Transport 保持独立边界 |
| 可复现模型 | 本地模型使用固定版本、下载地址和 SHA-256 校验 |

本项目目前比 LiveKit Agents、Pipecat、TEN 更聚焦。它尚未提供生产级 WebRTC、电话、部署编排或大量 Provider 集成。

## 当前链路

```mermaid
flowchart LR
    Mic["浏览器麦克风"] --> PCM["PCM 标准化"]
    PCM --> VAD["Silero VAD + 端点策略"]
    VAD --> ASR["X-ASR / sherpa-onnx"]
    ASR --> LLM["Qwen3 / Ollama"]
    LLM --> Split["流式分句"]
    Split --> TTS["Kokoro / sherpa-onnx"]
    TTS --> Audio["Web Audio"]
    Audio --> Ack["播放确认"]
    VAD -. "用户插话" .-> Cancel["Turn 级取消"]
    Cancel -.-> LLM
    Cancel -.-> TTS
```

图中的模型和传输都是 Adapter，运行时契约将支持替换实现。

## 快速开始

### 不下载模型先体验完整交互链路

安装浏览器依赖后，一条命令即可启动显式的零下载演示：

```bash
uv sync --frozen --extra browser
uv run ova browser --mock
```

打开 <http://127.0.0.1:8765>，点击“用示例音频测试”。你可以反复输入内置
音频、选择自己的音频、在同一连接中连续多轮，并查看发送/确认播放音频和延迟
证据。页面会醒目标注“Mock 演示”。该模式只使用确定性能量 VAD、固定转写、
固定回答和有效合成 PCM；不会读取凭据、调用外部 API 或下载模型。它只证明
浏览器、WebSocket、Turn 和播放记账的软件交互链路，不证明真实识别质量、真实
Provider、物理麦克风/扬声器或用户接受度。

### 环境要求

- Python 3.10–3.13
- [uv](https://docs.astral.sh/uv/)
- 本地 LLM 链路需要 [Ollama](https://ollama.com/)
- macOS 或 Linux；当前真实模型基线来自 Apple Silicon

### 启动完整本地链路

```bash
git clone https://github.com/chicogong/open-voice-agent.git
cd open-voice-agent

uv sync --frozen --extra dev --extra browser --extra asr --extra llm --extra tts
uv run ova vad download
uv run ova asr download
uv run ova tts download

ollama pull qwen3:4b-instruct
ollama serve
```

模型已缓存后，先用 60 秒热启动预算验证完整软件链路：

```bash
uv run ova quickstart --golden-run --json
```

该命令使用 60 秒硬超时，覆盖本地 Provider 构建、warmup、内置音频 -> ASR
-> LLM -> TTS，以及可解码的输出 WAV；超时或任一阶段不完整都会以非零状态退出。
级联链路运行在受限子进程中，因此同步模型加载也不能悄悄突破预算。
超时会清理 Worker 进程树；已经独立运行的 Ollama 不属于该进程树，不会被停止。
这是软件就绪门禁，不会打开麦克风、播放物理扬声器，也不能替代下方设备验收。

随后另开一个终端，使用固定的预检和启动入口：

```bash
uv run ova doctor
uv run ova start
```

打开 <http://127.0.0.1:8765>，点击“开始对话”，允许麦克风权限，然后说话并停顿。同一连接会保留最近 6 个完整问答，可直接连续追问；失败或被打断的半轮不写入上下文。也可以反复使用内置示例或自选音频做同连接软件回归；VAD、播放和延迟指标收在 Developer Lab 中。
[15 分钟首次物理语音对话](docs/first-conversation.md)规定了缓存冷热、物理输入输出路由、人耳完整回答和真人打断的记录方式；浏览器或 CI 证据不能替代物理设备结果。

服务默认只监听本机回环地址。当前诊断 Transport 没有认证和 TLS，不要直接暴露到公网。

### 按需运行

| 目标 | 命令 |
| --- | --- |
| 零下载、零凭据体验完整交互 | `uv run ova browser --mock` |
| 检查固定完整本地配置 | `uv run ova doctor` |
| 在 60 秒内验证热缓存级联链路 | `uv run ova quickstart --golden-run --json` |
| 启动固定完整本地配置 | `uv run ova start` |
| 仅 VAD 诊断 | `uv run ova browser` |
| VAD + 流式 ASR | `uv run ova browser --asr` |
| VAD + ASR + LLM | `uv run ova browser --asr --llm` |
| 完整 ASR + LLM + TTS | `uv run ova browser --asr --llm --tts` |
| 确定性打断 Demo | `uv run ova demo` |
| 用一个 WAV 验证 VAD | `uv run ova vad validate sample.wav` |
| 评测已标注 VAD Corpus | `uv run ova vad benchmark manifest.json --output-dir reports` |
| 用一个 WAV 验证 ASR | `uv run ova asr validate sample.wav` |
| 实时测量可选 ffvoice ASR | `uv run ova asr validate sample.wav --provider ffvoice-live --model-path model.bin --realtime` |
| 测量一次 LLM 请求 | `uv run ova llm validate "只回答两个字：你好"` |
| 测量 TTS 并输出 WAV | `uv run ova tts validate "你好"` |
| 校验 Replay Corpus | `uv run ova replay check manifest.json` |

## Python 接入（实验性）

目前 CLI 是推荐入口。Provider 和 Runtime API 已有类型约束，但在 1.0 前仍可能调整。核心使用不可变配置和类型化 Provider 组合；浏览器辅助入口仍可直接接入自定义 Provider：

```python
from aiohttp import web

from open_voice_agent.runtime import (
    CancellationMode,
    ProviderCapabilities,
    ProviderStage,
)
from open_voice_agent.transport import create_browser_app


class EchoLlm:
    capabilities = ProviderCapabilities(
        stage=ProviderStage.LLM,
        streaming_input=False,
        streaming_output=True,
        cancellation=CancellationMode.COOPERATIVE,
    )

    async def stream(self, transcript: str):
        yield f"你刚才说：{transcript}"


app = create_browser_app(enable_asr=True, llm_provider=EchoLlm())
web.run_app(app, host="127.0.0.1", port=8765)
```

自定义 Transport 可通过 `AgentSession.from_config(AgentSessionConfig(...), AgentProviders(...), ...)` 构造核心。`TurnPolicy` 只管理语音打断、程序化 Turn 替换和 TTS 分句上限，不混入声学 VAD 阈值。完整示例见[可执行的自定义 LLM Adapter](examples/custom_llm.py)。

单消费者 `SessionEventSink` 接收不可变、带 Session 内连续序号的 `SessionEvent`：覆盖 Session 生命周期、Turn 状态、回答文本、播放、取消、策略拒绝、延迟和 Provider 错误。事件按 FIFO 投递；慢 sink 或失败 sink 不会拖慢 Provider，也不会被误报成 Provider 故障。用户 transcript 不进入事件载荷；played text 和原始 Provider 错误默认隐藏，必须显式选择公开。Transport 只映射自身协议支持的事件；核心事件不包含 JSON 消息名或传输字段。

该示例需要安装 `browser` 和 `asr` extras。计划中的稳定 API 见 [API 与包结构设计](docs/api-design.md)。

## 当前验证范围

- 生命周期、打断、播放、VAD、类型化协议、Replay Manifest 和 Adapter 的确定性测试；
- 只读 GitHub CI，覆盖 Python 3.10–3.13、Lint、严格类型、覆盖率、构建与隔离导入；
- 严格 Ruff 和 mypy 检查；
- 源码覆盖率不低于 90%；
- Silero、X-ASR、Ollama/Qwen3、Kokoro 可选真实模型门禁；
- 使用真实 Chromium 假麦克风，通过 Web Audio 播放的 E2E；
- wheel 构建和全新虚拟环境安装验证。

复现命令和“单测、模型、浏览器、真实物理设备”证据边界见 [测试说明](docs/testing.md)。

## 代码结构

```text
src/open_voice_agent/
├── runtime/      # turn 生命周期、取消、播放、延迟、契约
├── audio/        # 与 Transport 无关的 PCM 标准化
├── vad/          # 声学 VAD、端点策略、Profile、评测
├── asr/          # 流式 ASR 契约、本地 Adapter、模型验证
├── llm/          # 流式 LLM Adapter 和 Coordinator 兼容导入
├── tts/          # 流式分句、本地 TTS Adapter、模型验证
├── transport/    # 浏览器 WebSocket Adapter
└── browser/      # 本地对话 UI 与按需展开的 Developer Lab
```

`AgentSession` 现在统一管理流式 ASR utterance 和完整浏览器 turn：Round 身份、LLM/TTS 任务、打断、播放、延迟以及共享 Provider 生命周期。`BrowserVadSession` 只产生类型化语音动作，不再持有识别器；确定性 Replay 也使用同一个公开 Session Core。`SessionRuntime` 的旧批量 ASR 输入契约仍作为明确的兼容边界保留。

## 文档

- [文档导航](docs/README.md)
- [架构](docs/architecture.md)
- [API 与包结构设计](docs/api-design.md)
- [API 兼容策略](docs/api-compatibility.md)
- [Provider 契约与能力声明](docs/providers.md)
- [WebSocket 协议](docs/protocol.md)
- [路线图](docs/roadmap.md)
- [贡献与工程规范](CONTRIBUTING.md)
- [安全策略](SECURITY.md)
- [测试策略](docs/testing.md)
- [确定性 Replay](docs/replay.md)
- [VAD 验证](docs/vad-validation.md)
- [本地 VAD 控制语料](docs/vad-corpus.md)
- [ASR 验证](docs/asr-validation.md)
- [LLM 验证](docs/llm-validation.md)
- [TTS 与播放验证](docs/tts-validation.md)
- [单轮延迟验证](docs/latency-validation.md)
- [开源项目调研](docs/open-source-landscape.md)
- [Provider 与模型资源](docs/resources.md)

## 下一阶段方向

当前里程碑是 **M1：稳定 Session 接口**：类型化配置、统一事件/指标边界、拆分浏览器与 CLI 装配模块，并增加第三方 Adapter 契约测试。M2 会并行补充经授权的真实设备 VAD 证据和可复现的分阶段延迟百分位。

详细验收标准见 [路线图](docs/roadmap.md)。

## 贡献

修改公共契约、协议消息、模型固定版本或 turn 语义前，请先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。欢迎小而清晰的 Adapter，但每个 Adapter 都必须验证流式输出、取消、延迟、失败行为和许可证。

## License

MIT。可选依赖和模型文件保留各自许可证。
