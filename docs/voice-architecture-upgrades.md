# Open Voice Agent v2 · 实时语音多模态架构升级与实测收益

本文汇总 Open Voice Agent v2 与 TurnPilot 在 ASR 前端抗干扰、流式分句与 Markdown 净化、全链路 `TextIdx` 四段时延遥测以及单句容错上的核心机制、协议契约与可复现 A/B 实测收益。

![Open Voice Agent v2 架构升级总览](assets/voice_architecture_v2.png)

## 1. 四大核心工程机制与策略

### 1.1 ASR 前端：并行热词/上下文注入、200ms 异步 SVAD 否决与空终稿清屏

- **建连与起说并行注入**（`src/open_voice_agent/asr.py`、`src/open_voice_agent/session.py`）：
  - 在 `VoiceSession.start()` 与 `speech_start` 阶段通过后台任务异步调用 `resolve_asr_context_hints`，使用 `asyncio.gather(..., return_exceptions=True)` 并行拉取领域热词（`VoiceConfig.asr_hotwords` + 已启用工具名）与近期对话有效首句（`extract_recent_context_sentences`，自动过滤报错、重说提示并去重控长）。
  - **独立超时隔离**：默认 `asr_context_timeout_ms=150`，每一路独立 `asyncio.wait_for`；任一路超时或异常均无感降级，绝不阻塞实时音频推流。
  - 建连成功或更新时向远端 ASR 下发 `{"type": "context", "utterance_id": ..., "hotwords": [...], "context": [...]}`。
- **200ms 有界异步 SVAD 噪声否决**：
  - `VoiceSession` 支持注入可选异步 `svad_checker`，在 ASR 终稿到达后最多等待 `svad_veto_wait_ms=200`（硬上限）。
  - 若在窗口内判定为电视/旁人背景声，立即拦截 LLM 调用；若超限未返回则自动放行正常语音并记录 `svad_veto_timeout`。
- **空终稿清屏协议**：
  - 当此前已向前端推送过 `asr_partial`，而最终命中 `speech_abort`、空文本、语气词噪声（`is_noise_utterance`）或 SVAD 否决时，主动发送显式清屏事件：
    ```json
    {"type": "transcript", "role": "user", "text": "", "final": true, "clear": true, "reason": "svad_noise_veto"}
    ```
  - 同时记录 `asr_noise_cleared` 遥测，彻底消除误识别半句文本残留在屏幕上的问题。

### 1.2 LLM → TTS：双轨分句、边界瞻前保护、Markdown 状态机与有界背压

- **双轨窗口分句**（`src/open_voice_agent/llm.py`）：
  - 首句开启 `first_short_cut=True`（`first_min_chars=2`, `first_max_chars=14`），在首个标点或词边界快速切出短句送入 TTS，显著压低首包语音延迟（TTFA）；
  - 后续句子切换至 `next_soft_chars=24` 的自然长句窗口，兼顾韵律连贯性。
- **小数 / 版本号 / 域名 / 英文缩写瞻前保护**：
  - 识别 `3.1415926`、`v2.0.1`、`api.example.test` 及 `Dr.` / `Mr.` / `vs.` / `e.g.` 等缩写（兼容中英混排紧邻汉字场景），避免小数点或缩写点被误切为句末。
  - 首句强切优先寻找空格边界，且不在数字/小数点中间硬切。
- **Markdown 流式状态机**：
  - 遇到围栏代码块（```` ``` ```` / `~~~`）或 Markdown 表格行（`| ... |` / `|---|---|`）时进入静默吞并态，每块仅播报一次简洁语音占位提示（如“可以在对话中查看代码内容。”），正文恢复后立刻无缝续切；
  - 暂存未闭合的 Markdown 链接（如 `[label]` 后紧跟半截 URL），闭合后再提取纯文本标签；`clean_for_speech` 同步剥离静态代码块与表格分隔线。
- **有界队列背压**（`src/open_voice_agent/session.py`）：
  - `clause_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=8)`，在快 LLM + 慢 TTS 场景下自动对上游产生背压，防止内存无限堆积与陈旧文本积压。

### 1.3 全链路 `TextIdx` 四段时延遥测与单句容错兜底

- **单句 `TextIdx` 四段时间戳**（`src/open_voice_agent/telemetry.py`、`tts.py`、`session.py`）：
  - 为每轮送入 TTS 的句子分配递增 `text_idx`，完整串联四段指标：`t_llm_first` → `t_tts_send` → `t_tts_first_audio` → `t_playback_start`（由客户端异步回传 `playback_start` WS 事件补齐）。
- **单句故障隔离与零音频兜底**：
  - 单句 TTS 失败不再中断整轮对话，而是记录 `sentence_failed` 遥测并继续合成后续句子；
  - 若整轮无有效音频产出，触发 `zero_audio_round` 显式告警事件，杜绝静默吞错。
- **无状态中继边界**：详见 [streaming-telemetry-and-relay-boundary.md](streaming-telemetry-and-relay-boundary.md)。

## 2. 实测 A/B 收益对比

通过可复现脚本 `scripts/benchmark_architecture_upgrades.py`（`open-voice-agent`）与 `scripts/benchmark_svad_and_onset.py`（`turnpilot`）在同口径样本上对比 `origin/main` 基线与升级版本，实测结果如下：

![Open Voice Agent v2 × TurnPilot 实测 A/B 收益对比](assets/benchmark_gains_v2.png)

| 维度 | 指标 | 基线 (`origin/main`) | 升级后 (`v2`) | 收益变化 |
| --- | --- | --- | --- | --- |
| 首包延迟 | 首句平均触发字数 / 模拟 TTFA (25ms/字) | 24.2 字 / 605.0 ms | 3.8 字 / 95.0 ms | **-510.0 ms (-84.3%)** |
| 文本边界 | 小数 / 版本 / 域名 / 缩写误切率 (4-char SSE 流) | 10.0% | 0.0% | **清零 (-10.0 pp)** |
| 语音净化 | Markdown 代码块 / 表格 / 链接泄漏率 | 100.0% | 0.0% | **清零 (-100.0 pp)** |
| 抗背景声 | 背景人声误识别清屏率 / 误触发 LLM 拦截率 | 0.0% / 0.0% | 100.0% / 100.0% | **+100.0 pp** |
| 延迟红线 | 慢 SVAD 超时自动放行实测耗时 (上限 80ms 压测) | 无保护 | 81.3 ms | **严守有界上限** |
| 容错与可观测 | 单句 TTS 故障恢复率 / `TextIdx` 阶段覆盖 | 0.0% / 1 段 | 100.0% / 4 段 | **全链路可归因** |
| 上下文注入 | 并行热词/上下文单路失败降级存活率 | 无注入 | 100.0% | **零阻塞降级** |
| 轮次防抖 | TurnPilot 滞回门控边界误触发次数 (10 步抖动流) | 5 次 (单阈值) | 2 次 (0.40/0.30) | **-60.0% (5.12 µs/步)** |

## 3. 复现命令

```bash
# 运行 open-voice-agent 全量单测、静态检查与隐私审计
PYTHONPATH=src pytest -q
ruff check src tests
python3 scripts/audit_privacy.py
python3 scripts/check_docs.py

# 复现 A/B 收益基准
PYTHONPATH=src python3 scripts/benchmark_architecture_upgrades.py
```
