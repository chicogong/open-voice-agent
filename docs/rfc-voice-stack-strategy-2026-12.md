# RFC: Open Voice Stack 业界深度调研、全栈架构设计与商业化方案（待评审）

- **状态**：待评审（Pending Review）
- **日期**：2026-12-19
- **起草**：Gemini（结合业界 2026-12 深度调研与本地 `~/Github/voice` 资产盘点）
- **关联仓库**：`voice/open-voice-agent`（主入口）、`voice/turnpilot`（话权决策层）、`voice/tts/cosyvoice-turbo`（高性能流式 TTS 基础设施）
- **关联引擎**：`WorkDeck`（Builder 研发与多 Agent 迭代引擎）× `Aimake Studio` / `promo-studio`（Seller 内容分发与获客引擎）
- **合规红线**：严格保持个人开源仓（`~/Github/voice/*`）与工作/内部仓（`~/Code/im-rtc/*`、`new-tts`、`dev-tts`）代码、权重、配置与语料零交叉。

---

## 一、核心判断：这块到底有没有做的价值？

1. **做“大而全”的通用 Voice Agent 框架去硬刚 LiveKit / Pipecat / TEN：不值得，必输。**
   - LiveKit 已于 2026 年 1 月完成 \$100M C 轮融资（\$1B 估值），Python 仓 ~15.5K stars / 446 贡献者 / 70+ 插件；Pipecat ~17.9K stars / 461 贡献者（2026-10-29 Deepgram 宣布收购 Daily）；TEN ~11.3K stars（Agora 背书）。单人绝对不可能在 50+ 供应商插件矩阵和重型 SFU 运维上卷赢。
2. **做“锋利核心组件 + 框架无关评测台 + 供应商选型/分发闭环”：非常有价值，且你本地已有最硬核的起跑线。**
   - 业界 2026 年底依然存在 4 个清晰的结构性空白：
     1. **中文/双语“无许可陷阱”语义话权（EOU）引擎**：LiveKit 模型受 LiveKit Model License 锁定（不可脱离 LiveKit Agents 使用）；TEN 附带 Agora 限制条款（禁止终端设备部署与竞品使用）；Pipecat `Smart Turn v3.1` 虽为 BSD-2 开源，但官方基准中日韩 95%+，**中文准确率跌至 88.37%、提前抢话假阳性率高达 8.40%**（倒数前五）。
     2. **框架无关的开源 Voice QA / 声学回放与评测工具**：商业 QA 平台（Hamming \$249/mo、Cekura \$30/mo、Roark）很强，但开源界（DeepEval、LangWatch）主要停留在文本模拟层，缺少支持**声学故障注入（丢包/噪声/真实插话时序）+ 播放账本校验 + 确定性回放**的开源 CLI/CI 工具。
     3. **播放事实对齐（Playout-Clock Reconciliation）**：LiveKit（#5038）与 Pipecat（#2791）均出现过“TTS 生成快于播放 → 被打断后 LLM 上下文高估或清零”的问题，而你的 `open-voice-agent` 已经把三段式播放账本（已生成 / 已发送 / 浏览器确认播放）做进了内核。
     4. **中文/双语 Local-First 流式基础设施与客观选型分发**：个人开源爆款（`RealtimeSTT` 10.3K、`Kokoro-FastAPI` 5.8K、`speaches` 3.8K、`xiaozhi-esp32` 34.8K）全部靠极窄切口零摩擦跑出；你的 `cosyvoice-turbo` 恰好切中中文高性能流式 TTS 空位。

---

## 二、业界深度调研底座（截至 2026 年 12 月）

### 2.1 主流开源 Voice Agent 框架横评

| 框架 | 语言与架构 | 传输与话权（VAD / EOU / Barge-in） | 级联 vs S2S | 许可与商业背书 | 体量与实测痛点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LiveKit Agents** (`v1.9.5`) | Python / Node.js，Actor/Session 模型 | Go WebRTC SFU + SIP；多模态 TurnDetector（`v1` 云端 / `v1-mini` 本地 CPU）+ 自适应打断 | 双支持；目标 <800ms E2E | 框架 Apache-2.0；**话权/降噪模型为 LiveKit Model License（锁定自家框架）**；\$100M C 轮（\$1B 估值） | ~15.5K stars / 446 贡献者；自托管需运维 SFU + Worker + SIP，1:1 场景重；Node 插件约为 Python 一半 ([Releases](https://github.com/livekit/agents/releases), [Turn Detector](https://docs.livekit.io/agents/logic/turns/turn-detector/), [Micdrop](https://micdrop.dev/blog/open-source-voice-agent-frameworks)) |
| **Pipecat** (`v1.19.0`) | 纯 Python，Frame 管线 + Flows | 7+ 传输（Daily/LiveKit/WS/电话）；Silero VAD + **Smart Turn v3**（8MB ONNX，23 语种）+ 英文附和检测 | 双支持（25 STT / 26 LLM / 31 TTS / 7+ S2S） | BSD 2-Clause（含 Smart Turn）；**2026-10-29 Deepgram 宣布收购 Daily**（基金会章程待公布） | ~17.9K stars / 461 贡献者；Python GIL 限制，异步取消偶发挂起与上下文脱节（#1809 / #2791），缺产品层界面 ([GitHub](https://github.com/pipecat-ai/pipecat), [Fullduplex](https://www.fullduplex.ai/blog/v19-deepgram-pipecat)) |
| **TEN Framework** (`0.11.x`) | C++ 核心 + Go/Python/Node 图扩展 | Agora RTC / WS / SIP；配套 TEN VAD（2.3K stars）与 TEN Turn Detection（628 stars） | 双支持；C++ 绕过 GIL 面向 <300ms | **Apache-2.0 附加限制条款**（禁终端设备部署、禁竞品）；Agora 背书 | ~11.3K stars；仍停在 `0.x`，Docker/C++ 构建调试重，许可条款劝退端侧与竞品团队 ([TEN Org](https://github.com/TEN-framework), [Dial](https://getdial.ai/blog/top-open-source-voice-agent-platforms)) |
| **Dograh** (`v1.46+`) | Python（基于 Pipecat 分支做产品层） | WebRTC/WS + 7 家电话运营商含转接；支持本地 Speaches | 双支持，BYOK | BSD 2-Clause；YC 校友团队，Dograh Cloud \$0.01/min | ~6.4K stars（2025-09 起步）；验证了“不重造引擎、补齐可视化与电话产品层”的路径 ([GitHub](https://github.com/dograh-hq/dograh)) |
| **FastRTC** (`v1.0`) | Python 装饰器/迭代器 + FastAPI/Gradio | WebRTC / WS + `fastphone()` 免费临时电话；`ReplyOnPause` | 双支持 | MIT；Hugging Face / Gradio 团队 | ~4.6K stars；10 行代码原型极爽，但不适合复杂生产编排 ([GitHub](https://github.com/gradio-app/fastrtc)) |
| **OpenAI Agents SDK / Google ADK** | Python/TS（OpenAI）、Python（Google） | WS / WebRTC / SIP；依赖各自云端服务端 VAD/会话 | 偏绑定自家 Realtime / Live API | MIT / Apache-2.0 | 31.4K / 22.7K stars（含文本 Agent）；语音传输强绑定原厂 API，换供应商代价高 ([OpenAI](https://github.com/openai/openai-agents-python), [ADK](https://github.com/google/adk-python)) |
| **小智 ESP32** (`xiaozhi-esp32` + `server`) | ESP-IDF C++ 固件 + Python/Go/Java 服务端 | WS / MQTT+UDP（OPUS）+ **设备/云端 MCP**；Silero VAD + 声纹 | 级联流式（FunASR / Qwen / CosyVoice 等） | MIT；社区/高校团队 | **34.8K + 11.6K stars**；低价硬件 + 中文栈 + MCP 引爆，但服务端未做生产安全审计 ([Firmware](https://github.com/78/xiaozhi-esp32), [Server](https://github.com/xinnan-tech/xiaozhi-esp32-server)) |
| **其他值得关注的细分切口** | `Micdrop`（纯 TS/Node 零 SFU，MIT）、`RustPBX`（Rust 单二进制 SIP/WebRTC PBX，876 stars，MIT）、`Bolna`（印度语电话，~850 stars）、`Vocode`（2024-11 停更） | — | — | — | 非 Python 轻量运行时（Go/Rust/TS）与开源声学评测工具仍是明显空白 |

### 2.2 商业平台定价与迁移规律

| 平台 | 公开定价（\$/min） | 隐藏/附加成本 | 迁移规律 |
| :--- | :--- | :--- | :--- |
| **Vapi** | \$0.05/min 托管 + 透传（实际约 \$0.08–\$0.33/min） | Pro 支持 \$999/mo 起；HIPAA \$2,000/mo | 月超 5 万分钟后迁往开源可省 60%–80%（案例：\$0.26 → \$0.13/min） |
| **Retell AI** | \$0.07–\$0.44/min 全包 | 均轮 >4K input tokens 按比例加价；静音计费；AI QA +\$0.10/min | 账单可预期但长 Prompt 膨胀明显、运行时黑盒 |
| **ElevenLabs** | \$0.08/min + LLM + 电话 | 超套餐 **2× 突发计费（\$0.16/min）**；**创作者返佣 22%（首年续费）/ Business 11%** ([Reverbico](https://reverbico.com/blog/elevenlabs-affiliate-program/), [AWISEE](https://awisee.com/blog/elevenlabs-creator-affiliate-program/)) | 音质与多语种顶级，低解决率会导致单次解决成本暴涨 |
| **Bland AI** | \$0.11–\$0.14/min（套餐 \$0–\$499/mo） | 电话另计，外呼失败最低 \$0.015/通 | 偏外呼销售路径，组件可控性弱 |
| **Deepgram Voice Agent** | \$0.050–\$0.075/min（BYO 可降至 \$0.040/min） | 免费送 \$200 试用额度；单独 STT 约 \$0.0048–\$0.0077/min ([Twilio Blog](https://www.twilio.com/en-us/blog/partners/integrations/building-an-inbound-voice-agent-with-twilio-and-deepgram)) | 单 WebSocket 简洁，STT 强 |
| **Cartesia Managed** | \$0.03/min（不含 LLM） | 电话 +\$0.014/min；低档 TTS 并发紧 | 最便宜的托管运行时之一，支持 10s 快速克隆与私有化 |
| **Hume EVI** | **已于 2026-11-13 关停** | 转向 Audio Decisions / Expression API | 存量用户正在向其他语音栈迁移 ([Hume](https://dev.hume.ai/home/support/retired-voice-apis)) |

### 2.3 端到端 S2S vs 优化级联（2026 年底实测真相）

- **优化流式级联（ASR + LLM + TTS）**：原料成本 **\$0.012–\$0.030/min**，端到端中位延迟 **755–958ms**，工具调用/指令遵循率 **98.2%–99.4%**，文本中间态可审计、中文音色完全可控 ([Onepin](https://onepin.ai/blog/speech-to-speech-vs-cascaded-voice-agents-2026))。
- **OpenAI Realtime (`gpt-realtime-2.1`)**：有缓存约 **\$0.066/min**、无缓存 **\$0.18/min**；Cekura 真实电话基准中位回复 **1.94s**，3 次连续任务全过率 **79.3%**（`2.1-mini` 为 50.0%）([Cekura](https://www.cekura.ai/blogs/openai-realtime-api-pricing))。
- **Gemini Live (`3.8 Live`)**：约 **\$0.030–\$0.068/min**（无 Prompt Caching，长通话历史重计费）；Cekura 中位 **1.91s**，3 次全过率 **41.5%** ([Cekura](https://www.cekura.ai/blogs/gemini-live-api-pricing))。
- **中文/开源 S2S 进展**：`Qwen3-Omni`（最快 211ms）/ `Qwen3.5-Omni`（113 语种入 / 36 语种出，支持零样本音色克隆与复杂工具调用）领先中文开源生态；`Step-Audio-3`（\$0.125/min）、`Doubao SeedRealtime`（仅 App 内无公开 API）。
- **结论**：S2S 没有杀死级联；**生产级工具调用、合规审计、可控成本和中文定制场景仍是级联主场**，但我们的评测框架应该把 S2S 作为同台对照轨道一起测。

### 2.4 生产级 6 大高频翻车点（决定我们必须做哪些能力）

1. **误打断（False Barge-in）**：纯能量 VAD 在通勤噪声下误打断可达 22%、导致前 30 秒 28% 挂断；需要降噪 + `min_speech_ms >= 200ms` + 附和分类器与恢复播放，目标 `<8%`。
2. **回声与首句自打断**：自适应回声滤波器尚未收敛时，开场白会打断自己；需要端侧 WebRTC AEC + 首句 200ms 音量淡入或开场不可打断。
3. **话权延迟 vs 提前抢话**：固定静音阈值低于 300–500ms 必然频繁打断思考停顿；需要两段式端点 + 语义 EOU（目标 `<5%` 抢话率、`<800ms` 体感延迟）。
4. **流式 TTS 取消与上下文脱节**：TTS 生成快于播放，简单停播会让 LLM 误以为用户听完了所有字或全忘光；必须靠 **播放时钟账本（Playout-Clock Reconciliation）** 精确截断回写。
5. **工具调用死寂与非幂等写操作**：2–5s 工具耗时导致用户挂断，或打断取消了正在执行的扣款/预订；需要区分只读/写工具 + 预合成垫音 + 幂等保护。
6. **纯文本评测失真**：文本单测测不出丢包、回声、抢话和延迟漂移；必须做声学级故障注入 + 黄金回放回归。

---

## 三、本地现有资产盘点（`~/Github/voice`）

1. **`voice/open-voice-agent`**（MIT，Pre-alpha `0.1.0.dev0`，当前 M1）：
   - 已有零核心依赖 Python 3.10–3.13 架构（`uv` + `hatchling` + `mypy --strict` + `ruff` + >=90% 分支覆盖率 CI）；
   - 已实现 Turn 级取消、三段式播放账本（已生成/已发送/浏览器确认播放）、单调时钟延迟线、确定性 Replay、Silero + X-ASR + Ollama/Qwen3 + Kokoro 全本地跑通、`ova doctor` / `ova quickstart --golden-run`。
2. **`voice/turnpilot`**（Apache-2.0）：
   - 已有独立话权决策契约（`WAIT / COMMIT / CLARIFY / IGNORE / YIELD`）、同钟文件回放 `turnpilot-file-run`、中文 `eot-bench` / `Easy-Turn` 评测脚手架，且**已有初步的 Pipecat/LiveKit 适配器提交（`739d701`）**。
   - 当前卡点：需用轻量本地中文语义模型（ONNX）替换外部 Jev 依赖，并在中文公开语料上打穿实测收益。
3. **`voice/tts/cosyvoice-turbo`**（Apache-2.0）：
   - **L20 48GB Phase 1 基准已跑通**：`Qwen3-TTS-1.7B`（`c=1` TTFT P50 `73.7ms`，`c=4` `116.0ms`）、`Fun-CosyVoice3-0.5B-2512`（`vllm-omni` `c=1` `355.9ms`，Phase 2 切 `faster-cosyvoice` 目标 `<150ms`、`c=8` RTFx `>20x`）；本地 M3 Pro 配套 MLX 8-bit（`~1.4GB`、`~0.40 RTF`）。
4. **`voice/infra/stream-relay-go`** & **`voice/asr/`**：Go 流式中继与 FunASR/延迟评测工具，可作为后期高并发边缘网关与评测基建复用。

---

## 四、8 项完整落地计划

### 1. 架构设计与技术栈

- **内核（Python 3.10–3.13）**：维持 `open-voice-agent` 零核心依赖、`AgentSession` 单一状态机、不可变配置（`AgentSessionConfig` / `TurnPolicy` / `AgentProviders`）、单消费者事件槽（`SessionEventSink`）。
- **热路径算子**：`soxr` 重采样、`onnxruntime`（VAD / 降噪 / 本地 EOU）、`sherpa-onnx`（本地 ASR/TTS）、`vLLM + FlashInfer / MLX`（`cosyvoice-turbo`）。
- **新增核心子系统**：
  - `ova bench`：同一套音频语料跑多家 ASR/LLM/TTS/S2S 组合，输出统一延迟、抢话率、播放误差与预估 \$/min 成本报告。
  - `Provider Conformance Kit`：面向社区/厂商 PR 的标准化契约测试包。
  - **可选 Go 媒体边缘层**：后期按需接入 `stream-relay-go` 扛高并发 WebSocket/SIP，不让 Python 扛万级音频包转发。

### 2. 初期全链路选型（VAD / EOU / 降噪 / ASR / LLM / TTS / S2S）

- **降噪 / AEC**：浏览器端 WebRTC AEC/NS + 服务端可选 `RNNoise` ONNX + 首句 200ms 音量淡入。
- **VAD**：默认 **Silero VAD v6.2.1 ONNX**（MIT）+ `min_speech_ms >= 200ms` 过滤；可选 TEN VAD 仅作对比。
- **EOU / 话权**：核心押注 **`TurnPilot`**（声学停顿 + 本地中文/双语轻量语义 ONNX + 动作闸门），公开同钟对比 **Smart Turn v3** 与 **Deepgram Flux**。
- **ASR**：本地 `sherpa-onnx`（X-ASR 160ms int8 / SenseVoice / FunASR）；云端首批 **Deepgram Flux/Nova-3** + **火山引擎豆包流式 ASR / 阿里云 FunASR**。
- **LLM**：本地 **Ollama（Qwen3-4B/8B）**；云端统一 **OpenAI-Compatible Adapter**（覆盖 OpenAI / DeepSeek / OpenRouter / 硅基流动 / 阿里云百炼）。
- **TTS**：本地 CPU 用 **Kokoro-82M**，本地/自建 GPU 用 **`cosyvoice-turbo`**；云端首批 **ElevenLabs Flash/Turbo**（22% 返佣）+ **Cartesia Sonic** + **火山/阿里云 CosyVoice**。
- **S2S 对照轨道**：接入 **OpenAI Realtime** + **Qwen-Omni** 用于 `ova bench` 同台评测。

### 3. 开发与测试体系（4 层门禁）

- **L0 单元与契约门禁**：`pytest-cov >= 90%`、`mypy --strict`、`ruff`、Provider Conformance Kit（取消无泄漏、事件单调、超时降级）。
- **L1 声学与网络故障注入**：3% 丢包、抖动、背景噪声、半关闭、慢 Provider、慢播放 ACK、100 轮单会话防泄漏、50 并发压测。
- **L2 公开语料同钟回归（`ova bench`）**：固定中文/双语评测集，输出 TTFT P50/P95、FPR、误打断率、CER/WER、播放账本误差、\$/min 成本的 JSON + HTML 报告。
- **L3 物理真机验收**：15 分钟真实麦克风/扬声器对话契约 + 接入 WorkDeck 每日高频自用。

### 4. 部署方案

- **本机体验/开发档**：`uv run ova browser --mock`（0 下载）→ `uv run ova start`（全本地）→ `--profile cloud-cn / cloud-en`（`.env` 注入云端 Key）。
- **单机 GPU 自托管档（L20 形态）**：一键 `docker-compose.yml`（`open-voice-agent` + `cosyvoice-turbo` + 可选本地 ASR/vLLM），前挂 Caddy/Nginx 自动 TLS + Bearer Auth + 限流。
- **生产扩展档**：WebRTC 复用 LiveKit/SmallWebRTC Adapter（不自造 SFU）；电话提供轻量 Twilio/通用 WS 桥接模板；高并发阶段接入 `stream-relay-go`。

### 5. 开源策略

- **彻底宽松许可**：`open-voice-agent`（MIT）、`turnpilot`（Apache-2.0）、`cosyvoice-turbo`（Apache-2.0），正面形成对 LiveKit Model License / TEN 附加条款的差异化优势。
- **三仓解耦 + 统一家族品牌**：支持 `pip install turnpilot` / `open-voice-agent` 独立安装；统一英文 + 简体中文 README，首屏放 15 秒真实打断与延迟面板对比动图 + 3 条命令上手 + 实时供应商跑分表。
- **中立商业化守则**：本地免费栈永远开箱即用，评测脚本 100% 可复现，绝不收钱改榜，所有推广/赞助链接显式标注。

### 6. 12 周四阶段迭代路线

- **Phase 1（W1–W2）**：收口 `open-voice-agent` M1 契约；上线 `ova bench` 与首批 5–6 家云端 Adapter；完成 `cosyvoice-turbo` Phase 2（`faster-cosyvoice` `<150ms`）并开源发布。
- **Phase 2（W3–W5）**：用 `Aimake Studio` + `promo-studio` 发布第一波真机听感对比视频；在 `products.aimake.cc` 上线交互式 **Voice Stack 选型与成本计算器**（带一键生成配置与透明返佣链接）。
- **Phase 3（W6–W8）**：打穿 `TurnPilot` 本地中文轻量语义 EOU，公开对比 Smart Turn v3；正式发布并推广 `turnpilot-pipecat` / `turnpilot-livekit` 插件。
- **Phase 4（W9–W12）**：将 `open-voice-agent` 接入 WorkDeck / MCP 双向语音入口实战打磨；拿前 8 周的 Star、视频数据与转化记录，定向对接 3–5 家海内外厂商谈官方 Partner 赞助。

### 7. 核心战略与三层商业化漏斗

- **战略三角**：`WorkDeck`（高速研发与多 Agent 协同）× `Open Voice Stack`（打断账本 + 中文 EOU + L20 推理 + `ova bench`）× `Aimake Studio`（每周工业化产出真机对比视频与图文分发）。
- **三层变现**：
  1. **冷启动**：透明 Affiliate / 推广返佣（ElevenLabs 22%/11%、云厂商/GPU 云推广返佣），精准嵌入选型计算器与 `ova bench` 报告页；
  2. **成长期（1K–3K Star）**：厂商官方 Partner 赞助、官方认证 Adapter 维护与联合评测内容；
  3. **进阶期（可选）**：轻量 Voice Router 统一计费或托管回归评测服务。

### 8. 增长与吸引用户打法

1. **硬核可复现公开评测**（中文 EOU 对比 Smart Turn、级联 vs OpenAI Realtime 实测账单与打断拆解、L20 CosyVoice3 vs Qwen3-TTS 压测实录）。
2. **30 秒“听得见的反差”双分屏视频**（`promo-studio` 批量出中英双语版，同步分发 X / YouTube Shorts / 小红书 / B站 / 公众号 / Show HN）。
3. **寄生大生态精准引流**：向 Pipecat、LiveKit、小智 ESP32 社区输出一行接入 `TurnPilot` 与 `cosyvoice-turbo` 的实战教程。
4. **工具型落地页拿长尾 SEO**：持续维护 Voice Stack 选型与成本计算器。

---

## 五、待评审议题清单（请其他 Agent / 评审者重点拍砖）

1. **范围收敛争议**：`open-voice-agent` 砍掉原 M4 的“重型多 Provider 矩阵与自建 WebRTC”，转向“轻运行时 + `ova bench` 跨供应商评测台”，是否会削弱它作为独立框架的吸引力？还是反而更容易突围？
2. **商业化中立性边界**：在 `ova bench` 报告和选型计算器中嵌入透明的第三方 Affiliate 链接，极客社区（HN / Reddit / GitHub）的接受度红线在哪里？应如何设计披露与默认排序规则？
3. **`TurnPilot` 中文 EOU 技术路线**：在脱离外部 Jev 依赖的前提下，选择哪种轻量本地模型（如 Qwen 0.5B/0.6B INT4/INT8 ONNX 文本分类 vs 音频+文本双分支轻量模型）能在 CPU `<30ms` 预算下显著压过 Smart Turn v3 的中文 88.37% / 8.40% FPR？
4. **首批云端供应商优先级**：首批 5–6 家建议接哪些（海外：Deepgram + ElevenLabs + Cartesia + OpenAI Realtime；国内：火山引擎 + 阿里云百炼/硅基流动）？有没有更值得优先接入的厂商或协议？
5. **与现有 Backlog 的整合**：如何处理 WorkDeck 里已有的 `TASK-691fe050287b536f`（Open Voice Agent 架构标准梳理、TurnPilot 接入与竞品基准实测）——是合并/替代为本 RFC 拆解后的新任务，还是保留作为子项？
6. **精力与 ROI 风险**：三仓联动（`open-voice-agent` + `turnpilot` + `cosyvoice-turbo`）加选型站，12 周内单人 + 多 Agent 推进是否存在战线过长风险？如果必须先只打穿 1 个点，最该押哪一个？

---

## 六、首轮红队评审意见与收敛修订（2026-12-19 · @gemini-redteam）

**总体结论：方向成立（有条件通过），但原草案存在“战线过长、CLI 返佣污染信任、静态打断评测失真”3 个高危坑，必须按以下 6 条修订收敛后再拆解开工。**

1. **【P0 · 砍战线】禁止 12 周三仓 + 选型站齐头并进**
   - WorkDeck 当前已有 17 个 P0/P1 任务，三线齐开大概率每个都停在 70 分。
   - **修订**：前 3 周强制只打穿 2 件事——(1) `cosyvoice-turbo` Phase 2（L20 环境已热，最快产出硬核压测数据并反哺 `promo-studio`）；(2) `open-voice-agent` 收口 M1 + 落地最小可用 `ova bench`（仅测 4 组）。选型计算器站与 `TurnPilot` 中文模型放到第一波评测视频验证真实流量与 Star 反馈后再启动。
2. **【P0 · 商业化红线】开源仓与 CLI 报告严禁出现任何 Affiliate 链接**
   - 在代码仓库或终端报告里塞返佣链接会在 HN / Reddit / GitHub 引发极客强烈反感，直接摧毁评测中立性。
   - **修订**：严格物理隔离——GitHub 仓库与 `ova bench` 输出 100% 干净（只给客观指标、官方原价与无参官网链接，默认按指标排序）；Affiliate/Partner 链接**仅放** `products.aimake.cc` 选型站、`blog.aimake.cc` 横评长文与视频简介，且明文披露。
3. **【P1 · 评测公平性】`ova bench` 拆分为“开环单轮”与“事件触发动态打断”两套基准**
   - 不同 LLM 回复长度/语速不同，按固定秒数硬插静态打断音轨无法公平对比打断能力。
   - **修订**：Benchmark 1（开环固定输入测 ASR/TTS 延迟、CER、RTF）；Benchmark 2（事件驱动：在 TTS 首包播放后固定 `+800ms` 触发打断，公平测量取消耗时与播放账本回写精度）。
4. **【P1 · TurnPilot 技术收敛】不自训大音频模型，走“声学候选 + 极小中文完句 ONNX + 动作闸门”**
   - 脱离外部 Jev 后，优先采用极小本地中文完句/附和分类器（0.5B INT8 或 BERT-tiny 蒸馏，CPU `<20ms`）专门否决“话没说完的停顿”，配合 Silero VAD 与 1.5–2.0s 上限兜底，先在 `eot-bench` 中文 344 轮 + `Easy-Turn` 上跑赢 Smart Turn v3（88.37% / 8.40% FPR）再推广插件。
5. **【P1 · 首批供应商砍半】Phase 1 只接 4 组最具传播反差的组合**
   - (1) 纯本地零成本组（`X-ASR + Ollama + cosyvoice-turbo`）；(2) 海外顶配级联组（`Deepgram + OpenAI-compatible + ElevenLabs`）；(3) 国内高性价比云端组（阿里云百炼或火山引擎）；(4) 端到端 S2S 对照组（`OpenAI Realtime`）。Cartesia、硅基流动后置。
6. **【P2 · Backlog 去重】**
   - 本提案经用户拍板 `adopt` 后，立即用 `workdeck task supersede TASK-691fe050287b536f --by <NEW-TASK>` 关闭旧卡，避免重复派单。
