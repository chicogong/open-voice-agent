# 本机浏览器语音链路实测

2026 年 12 月的一次历史样本，仅反映当时的配置和输入。各阶段可能重叠，百分比由阶段耗时除以总耗时得到。

### 测试环境与模型栈
- **硬件**：Apple Silicon Mac，纯本地 CPU/Metal 推理，**音频不离端，零云端 API 调用**
- **模型栈**：
  - **VAD**：Silero VAD v6.2.1 (`silero_vad.onnx`, 16 kHz / 32 ms 帧)
  - **ASR**：X-ASR 160 ms 流式 int8 (`sherpa-onnx`)
  - **LLM**：Ollama `qwen3:4b-instruct`（本地常驻，流式输出）
  - **TTS**：Kokoro int8 multi-lang v1.1（24 kHz，中英双语多说话人，默认 speaker 30）
- **验证方式**：真实 Chromium 浏览器连接 `ova browser`（`demoMode: false`），注入 `sample-question.wav`（`3.74 s` 真实中文人声），记录 WebSocket 全链路时间戳与浏览器 `AudioBufferSourceNode` 实际开播回执（`playback_started` / `playback_ack`）。

### 端到端阶段延迟拆解（从 VAD `speech_end` 起算）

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
- **输出音频**：4 帧共 `7.15 s`，浏览器确认播放 `7.15 / 7.15 s`（100% 闭环对齐，无丢帧）
- **前端运行稳定性**：0 console errors、0 page errors、0 HTTP/WS errors
- **已修复的首轮实测体验缺陷与第二轮多套人设回归（2026-12-21）**：
  1. 正常轮次 `speech_end` 同步触发 `TurnDecisionEngine`，实时上报 `turn_decision` 决策事件；
  2. TTS 帧间空隙增加 `turnLlmFinal` + 宽限防抖，消除句间状态误闪“播放完成”；
  3. 延迟拆解补齐第 5 段 `LLM 成句`，分段之和与总首音耗时精确吻合；
  4. X-ASR `finish()` 增加 `320 ms` 尾静音 padding + 中文标点后多余空格清理，第二轮 3/3 连续稳定输出完整 `"你好，请用一句话介绍你自己"`；
  5. 5 套真实人设热切换（Nova、林工、Alex、苏总监、小安）实测验证：`Nova` 中文问答、`林工` 技术面试追问（`llm_ttft: 329.0 ms`）、`Alex` 全英文陪练（**端到端首音 `1,046 ms`**：`asr_finalize 25.7 ms` + `llm_ttft 373.0 ms` + `llm_first_sentence 36.5 ms` + `tts_first_audio 610.0 ms`），Playout Truth 全部 100% 闭环对齐。
