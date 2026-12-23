# 行业基准测试与框架对比（Benchmarks & Framework Comparison）

> 本文基于 **2026 年 12 月** 在本机 Apple Silicon (local Apple Silicon Mac) 上的**真实 4 模型零 Mock 浏览器端到端实测**，以及 **2026 年主流开源框架与云端语音 Agent 平台的公开评测数据**，客观定位 `open-voice-agent` 当前的工程体验、短板与演进路径。

## 1. 本机真实 4 模型端到端实测（Zero-Mock Real Browser Benchmark）

### 测试环境与模型栈
- **硬件**：Apple Silicon Mac (local Apple Silicon Mac)，纯本地 CPU/Metal 推理，**音频不离端，零云端 API 调用**
- **模型栈**：
  - **VAD**：Silero VAD v6.2.1 (`silero_vad.onnx`, 16 kHz / 32 ms 帧)
  - **ASR**：X-ASR 160 ms 流式 int8 (`sherpa-onnx`)
  - **LLM**：Ollama `qwen3:4b-instruct`（本地常驻，流式输出）
  - **TTS**：Kokoro int8 multi-lang v1.1（24 kHz，中英双语多说话人，默认 speaker 30）
- **验证方式**：真实 Chromium 浏览器连接 `ova browser`（`demoMode: false`），注入 `sample-question.wav`（`3.74 s` 真实中文人声），记录 WebSocket 全链路时间戳与浏览器 `AudioBufferSourceNode` 实际开播回执（`playback_started` / `playback_ack`）。

### 端到端阶段延迟拆解（从 VAD `speech_end` 起算）

<p align="center">
  <img src="assets/latency-waterfall.svg" alt="本机真实 4 模型端到端首音延迟瀑布图与双流式 TTS 提速对比" width="100%" />
</p>

| 阶段 | 实测耗时 | 占比 | 说明 |
| --- | ---: | ---: | --- |
| **ASR 收尾** (`asr_finalize_ms`) | `2.1 ms` | `0.1%` | 流式解码已随说话同步推进，停顿后仅尾部 flush |
| **LLM 首字** (`llm_ttft_ms`) | `385.9 ms` | `24.5%` | Ollama `qwen3:4b-instruct` 首 token 到达 |
| **LLM 首句成句** (`llm_first_sentence - ttft`) | `368.6 ms` | `23.4%` | 攒够第一个可播短句（`SentenceBuffer`）送入 TTS |
| **TTS 首帧合成** (`tts_first_audio_ms`) | `789.8 ms` | `50.2%` | Kokoro CPU 合成首句首个 PCM16 帧（24 kHz） |
| **传输与浏览器开播** (`playback_start - server_first_audio`) | `26.0 ms` | `1.7%` | WebSocket 下行 + Web Audio 调度起播 |
| **端到端首音总耗时** (`playback_start_ms`) | **`1,574.2 ms`** | **100%** | 用户说完到耳朵听到第一帧回答声音 |

### 单模型本机实时率（RTF，越小越快，`< 1.0` 即实时）

| 模块 | 模型 | 实测 RTF | 关键观察 |
| --- | --- | ---: | --- |
| VAD | Silero VAD v6.2.1 | `0.0044` | 几乎零开销 |
| ASR | X-ASR 160 ms int8 | `0.9904` | 刚好贴近实时线，CPU 负载敏感 |
| TTS | Kokoro int8 v1.1 | `0.5885 – 0.6061` | 合成速度约 1.65x 实时，首句冷启动 ~529–790 ms |

### 播放事实（Playout Truth）与稳定性

<p align="center">
  <img src="assets/developer-lab.png" alt="Developer Lab 实时观测面板：5 段延迟瀑布、播放事实与 Smart Turn 事件时间线" width="100%" />
</p>

- **输出音频**：4 帧共 `7.15 s`，浏览器确认播放 `7.15 / 7.15 s`（100% 闭环对齐，无丢帧）
- **前端运行稳定性**：0 console errors、0 page errors、0 HTTP/WS errors
- **已修复的首轮实测体验缺陷与第二轮多套人设回归（2026-12-21，`127.0.0.1:8767`）**：
  1. 正常轮次 `speech_end` 同步触发 `TurnDecisionEngine`，实时上报 `turn_decision` 决策事件；
  2. TTS 帧间空隙增加 `turnLlmFinal` + 宽限防抖，消除句间状态误闪“播放完成”；
  3. 延迟拆解补齐第 5 段 `LLM 成句`，分段之和与总首音耗时精确吻合；
  4. X-ASR `finish()` 增加 `320 ms` 尾静音 padding + 中文标点后多余空格清理，第二轮 3/3 连续稳定输出完整 `"你好，请用一句话介绍你自己"`；
  5. 5 套真实人设热切换（Nova、林工、Alex、苏总监、小安）实测验证：`Nova` 中文问答、`林工` 技术面试追问（`llm_ttft: 329.0 ms`）、`Alex` 全英文陪练（**端到端首音 `1,046 ms`**：`asr_finalize 25.7 ms` + `llm_ttft 373.0 ms` + `llm_first_sentence 36.5 ms` + `tts_first_audio 610.0 ms`），Playout Truth 全部 100% 闭环对齐。

## 2. 业界延迟体感标准与 2026 主流平台实测对照

### 人类对话体感阈值（2026 行业共识）
- **`< 500 ms`**：近乎真人抢答/自然接话（当前主要见于原生端到端语音模型或极致云端流水线）
- **`500 – 800 ms`**：自然流畅的对话体验（商业级云端级联标杆区间）
- **`800 – 1,500 ms`**：可接受的助手响应，略有“思考停顿感”
- **`> 1,500 ms`**：能明显感觉到机器处理延迟

### 2026 公开评测对照（云端平台 / 自托管框架 vs 本机零云端）

| 平台 / 框架 | 部署模式 | 典型 E2E 延迟 | 评测口径与来源 |
| --- | --- | ---: | --- |
| **OpenAI Realtime / Gemini Live** | 云端原生语音模型 | `400 – 600 ms`（理论）<br>`1.58 s / 3.05 s`（Cekura v1 实测均值） | AutoInterviewAI (2026) / Cekura v1 (Telnyx 汇总, Oct 2026) |
| **极致云端级联** (Deepgram Nova-3 + Haiku + Cartesia) | 云端 API 级联 | `550 – 700 ms` | Fora Soft LiveKit 生产指南 (Nov 2026) |
| **ElevenLabs Conversational AI** | 全托管云端 | `1.27 s`（Cekura v1）<br>`1,424 ms`（PSTN 中位数） | Cekura v1 / Openbenchmarks (Oct 2026) |
| **Telnyx Voice AI** | 全托管云端 + 自有电信网 | `1,296 ms`（PSTN 中位数）<br>`1.82 s`（Cekura v1） | Openbenchmarks / Cekura v1 (Oct 2026) |
| **Pipecat**（自托管 + 云端模型） | 自托管编排 + 云端 API | `750 – 950 ms`（优化级联）<br>`1.97 s`（Cekura v1 均值） | Evalgent (Dec 2026) / Cekura v1 (Oct 2026) |
| **LiveKit Agents**（自托管 + 云端模型） | 自托管房间/Worker + 云端 API | `750 – 950 ms`（优化级联）<br>`2.59 s`（Cekura v1 均值） | Evalgent (Dec 2026) / Cekura v1 (Oct 2026) |
| **Retell / Vapi** | 全托管云端 | `2.21 s` / `3.08 s`（Cekura v1 均值） | Cekura v1 (Oct 2026) |
| **`open-voice-agent`（本机全离线）** | **100% 本机 CPU/Metal，\$0/min** | **`1,574 ms`**（实测 `playback_start_ms`） | **local Apple Silicon Mac 真实 Chromium 实测 (2026-12)** |
| **`open-voice-agent` + `cosyvoice-turbo` (L20)** | **本机 Ollama + 自建 L20 `faster-cosyvoice` WS** | **`692.0 ms` P50**（`875.0 ms` P95，12 轮实测） | **local Apple Silicon Mac + L20 隧道零 Mock `ova bench` 实测 (2026-12-22)** |

> **关键结论**：在 **\$0/min、100% 本地离线** 约束下，Kokoro CPU 基线为 `1,574 ms`（已优于 Cekura v1 实测的默认 Pipecat `1.97 s`、LiveKit `2.59 s`、Retell `2.21 s`、Vapi `3.08 s`），而把 TTS 替换为自建 **L20 `cosyvoice-turbo` (`faster-cosyvoice`) + `WebSocketStreamingTTSProvider`** 后，真实零 Mock 端到端首音 **P50 直接打穿至 `692.0 ms`（`-56.0%` / `-882.2 ms`）**，跨入 `500–800 ms` 真人感对话区间，且运行时调度自身开销仍保持 `< 30 ms`。

## 3. 核心架构维度横向对比

| 维度 | `open-voice-agent` | Pipecat | LiveKit Agents | TEN Framework |
| --- | --- | --- | --- | --- |
| **定位** | 零核心依赖、可验证的语音运行时内核 + 本地/混合工作台 | 通用多模态流式 Frame Pipeline（150+ 服务集成） | WebRTC/SIP 房间驱动的生产级 Agent 分发框架 | 多语言（C++/Go/Python）实时音视频扩展图 |
| **核心包依赖** | **0 核心依赖**（`dependencies = []`，纯 Python 标准库） | 重依赖生态（按插件安装） | 依赖 LiveKit SDK / RTC 基础设施 | 需构建原生扩展与运行时容器 |
| **话权与打断 (Turn & Barge-in)** | 因果状态机 `TurnDecisionEngine`（附和过滤 + Turn 级零脏帧取消） | Smart Turn v3（8M Whisper Tiny，~12 ms CPU，BSD-2） | TurnDetector v1 / v1-mini（14 语种语义 EOT） | 可插拔 VAD/Turn 扩展节点 |
| **播放事实 (Playout Truth)** | **一等公民**：`PlaybackLedger` 逐帧回执（sent vs played + `played_text` 截断回写上下文） | 需自行通过 transport 事件拼接 | 内置部分打断截断，细粒度需业务层补齐 | 依赖 RTC 节点自定义实现 |
| **离线本机开箱体验** | **极强**：一条命令拉起 Silero + X-ASR + Ollama + Kokoro，含 **8 套场景人设、3 套 UI 与 L1 屏幕悬浮指路** | 偏云端 API 组合，本地需自行拼装 | 偏 LiveKit Cloud / 自建 SFU + 云端模型 | 偏容器化部署 |
| **生产通信协议** | 本地 WebSocket v1（后续可扩展 WebRTC / SIP） | WebRTC / Daily / WebSocket / Twilio | 原生 WebRTC + SIP 电话网最强 | Agora RTC / WebRTC |
| **单分钟成本** | **\$0/min（本地）** / 按自选 OpenAI-compatible 计费 | 云端级联约 \$0.04–\$0.13/min | 云端级联 \$0.04–\$0.13/min + LiveKit Cloud 额度 | 取决于 RTC 与模型供应商 |

## 4. 我们当前的优势、真实差距与下一阶段优化抓手

### 已经做扎实的核心优势
1. **运行时确定性与可验证性**：零核心依赖内核、`RoundController` 严格代际隔离（杜绝旧轮次脏帧）、`PlaybackLedger` 播放事实闭环（被打断后仅把用户**真正听到**的文本回写对话历史）、90%+ 覆盖率单测与 Golden Replay 回归体系。
2. **极低框架调度开销**：本机实测从 `speech_end` 到 ASR 收尾仅 `2.1 ms`，服务端出帧到浏览器开播仅 `26 ms`。
3. **开箱即用的真实多场景 Studio**：内置 **8 套场景人设**（Nova、林工、Alex、苏总监、小安、译者、小途、纪要官）与 **3 套可切换 UI**（`studio / minimal / broadcast`），支持热切换真实 LLM System Prompt 与音色/语速、同声传译预翻译、实时屏幕共享、L1 悬浮指路以及 5 段延迟拆解。

### 已验证突破：真实零 Mock `< 800 ms` 端到端实测（2026-12-22）
1. **本机 Ollama `qwen3:4b-instruct` + 自建 L20 `cosyvoice-turbo` (`faster-cosyvoice`) 零 Mock 实测**：
   - **链路**：`ova bench --suite default --runs 3 --provider ollama --llm-model qwen3:4b-instruct --tts-mode streaming --tts-protocol cosyvoice --turn-engine smart-turn` → 本地 `cosyvoice_turbo.ws_gateway`（`WS /v1/audio/stream`）→ SSH 隧道 → L20 `Fun-CosyVoice3-0.5B-2512-LLM-HF`（预缓存音色 `zh_ref_aishell`）。
   - **独立流式 TTS 实测（`ova tts validate --provider streaming`）**：首音 **`421.8 ms`**（含跨区 SSH 隧道 RTT），`8,478 ms` 24 kHz 音频总合成 `1,410.7 ms`，**RTF `0.1664`**（6.0x 实时）。
   - **3 轮 × 4 回合（12 回合）真实多轮对话 + 动态打断实测结果**：
     - **端到端首音延迟**：**P50 `692.0 ms`** / P95 `875.0 ms`（较 Kokoro CPU `1,574.2 ms` 下降 **`-56.0%`** / **`-882.2 ms`**，正式打穿 `< 800 ms` 线）。
     - **打断取消延迟**：**P50 `0.82 ms`** / P95 `1.27 ms`。
     - **附和/回声误打断率**：**`0.0%`**（`0/3` 附和误打断、`0/3` 回声误打断）。
     - **Playout Truth 历史回填与脏帧门禁**：**`100.0%`**（`3/3` 精确截断回写），**`0` 残留脏帧**。
   - *受控对照基线*（5 chunk、`90 ms/chunk` LLM + `50 ms` 模拟 TTS 首帧）：`SentenceBuffer` `506.4 ms` → `WebSocketStreamingTTSProvider` `147.2 ms`（`-70.9%` / `-359.2 ms`）。
2. **原生 S2S 适配器与四路中立横评（`ova bench --four-way --suite barge-in-800ms`）**：
   - 新增零核心依赖 `WebSocketRealtimeSpeechProvider`（`src/open_voice_agent/realtime/websocket.py`，覆盖 OpenAI Realtime 与 Gemini Live 双向协议）以及按真实已播时长触发的 `+800 ms` 动态打断套件（`barge-in-800ms`）。
   - 通过 `uv run ova bench --four-way --runs 2 --turn-engine smart-turn` 可一键在统一口径下对比 `local-zero-cost`、`overseas-cascaded`、`cn-cloud` 与 `native-s2s` 四路架构（4/4 架构均达到 `100%` 历史回填与 `0` 残留事件）。
2. **语义端点检测（Endpointing）升级**：
   - 已在 `a9547bc` 新增可选 `SmartTurnEngine`（`LinguisticEotPredictor` + 延迟导入 `OnnxEotPredictor`），保持默认 `LocalRuleTurnEngine` 零依赖；后续可接入端侧声学权重模型进一步降低思考停顿误判。
3. **传输层扩展**：
   - 当前浏览器工作台采用本地 WebSocket PCM16；面向公网弱网与移动端的生产部署，后续可在 `transport/` 下并行增加 WebRTC DataChannel / AudioTrack 适配器，复用同一套 `AgentSession` 内核。

## 5. 实时屏幕理解、4K GUI Grounding 与多模态端到端实测（2026-12-23）

在远端单卡 L40 的剩余显存（`~9.4 GiB` 空闲，不打扰既有文本 LLM / ASR / 其他常驻服务）上部署 `axteam/Qwen3.5-4B-FP8-dynamic`（Apache-2.0，vLLM 0.28.0，`--kv-cache-dtype fp8 --enforce-eager --default-chat-template-kwargs '{"enable_thinking": false}' --tool-call-parser qwen3_coder`，实载 **`5.35 GiB`**，常驻剩余 `2.5 GiB`），通过 `open-voice-agent` 的 `OpenAICompatibleLlm` + `LatestFrameBuffer` 实测：

| 场景 | 输入规格 | `TTFT` / 首音 | 总耗时 | 实测结果 |
| --- | --- | ---: | ---: | --- |
| UI 截图问答（`studio`） | `1024px JPEG q=68`（54 KB） | `133.9 ms` | `1,497 ms` | 产品名与 8 通道精确；11px 极小数字出现轻度误读 |
| **UI 截图小字 OCR（高清）** | **`1280px JPEG q=82`（92 KB）** | **`175.5 ms`** | **`824 ms`** | **4/4 极小数字精确命中**（浏览器端采样默认值已同步升级至 `1280px / q=0.82`） |
| 暗色主题识别（`broadcast`） | `1024px JPEG q=68`（54 KB） | `126.5 ms` | `670 ms` | 背景风格与选中人设精确 |
| Python 终端报错 OCR | `1024×576 JPEG`（60 KB） | **`107.1 ms`** | `2,226 ms` | 6/6 精确（报错类、文件行号、502、4820 ms、端口、修复命令） |
| 双帧时序对比（`latest(2)`） | Studio → Broadcast | `199.5 ms` | **`471 ms`** | 准确识别浅色 → 深色切换 |
| 多模态结构化工具调用 | 终端报错图 + `qwen3_coder` | — | `2,266 ms` | 4/4 JSON 字段精确命中 |
| **4K UI `point_2d` 按钮定位** | 4 个按钮（`3840×2160` 原图缩放） | `1,096 – 1,481 ms` | — | **4/4 目标全部命中按钮中心**（可配合 `parse_point_2d()` 输出屏幕坐标） |
| **端到端看屏 → 双流式语音** | VLM + CosyVoice3 WS TTS | **`184.1 ms`** TTFT / **`457.3 ms`** 首音 | `2,173 ms` | 产出 `10.7 s` 24 kHz 音频，半秒内开口播报报错与修复方案 |

<p align="center">
  <img src="assets/vision-grounding-demo.png" alt="4K UI Screenshot GUI Grounding — 4/4 point_2d targets hitting exact button centers" width="100%" />
  <br />
  <em>实测 `Qwen3.5-4B-FP8` 在 `3840×2160` 界面截图上的 `point_2d` 按钮定位：#1 开始对话 (1237 ms)、#2 停止共享 (1096 ms)、#3 导播台 (1342 ms)、#4 同声传译 (1481 ms)，4/4 全部命中目标中心。</em>
</p>

> **关键工程发现**：关闭 `Qwen3.5` 默认思考输出（`enable_thinking: false`）将视觉 TTFT 从 `1,126.1 ms` 压缩至 `107–184 ms`；将浏览器帧采样升至 `1280px / q=0.82`（仍远低于 `384 KB` 单帧上限）即可稳定读取 UI 11px 极小数字；对于单帧复杂中文菜单指路，4B 模型偶发幻觉，生产级点击执行前仍应叠加 macOS `AXUIElement` 元素校验或更高参数量模型（如 `Qwen3.5-9B-FP8` / 专用 `mantis-v3-qwen3.5-0.8b` 指针）。

### 开源 Desktop/GUI 方案对照（2026-12）

| 方案 | 定位 | 关键特性 | 许可证 |
| --- | --- | --- | --- |
| **OpenAI Skydive** | 闭源桌面标杆（2026-12-14 发布） | 实时音视频流 + 边说边操作 + 屏幕高亮标注 + 接管/双 Esc 停止 | 闭源（Pro / Business） |
| **Agent S (Simular)** | 开源全桌面框架 | OSWorld 72.6%（S3），规划模型 + Grounding 模型分离 | Apache-2.0 |
| **Cua (`trycua/cua`)** | 桌面自动化基础设施 | macOS VM 沙盒（Lume）+ 跨平台 `Cua Driver` | MIT 核心 |
| **UI-TARS Desktop** | 桌面 GUI 客户端 | 原生 macOS/Windows，repo 已于 2026 归档冻结在 v0.2.4 | Apache-2.0 |
| **Skyvern** | 浏览器工作流 | Playwright + 视觉定位，仅限浏览器非系统桌面 | AGPL-3.0 |
| **`open-voice-agent`** | **开源语音+视觉实时运行时** | **0 核心依赖、SmartTurn 打断、`457 ms` 看屏首音、`parse_point_2d()`；可对接轻量 macOS 伴生悬浮标注/AX 桥接** | **MIT** |
