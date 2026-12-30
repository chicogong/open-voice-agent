# Open Voice Agent v2 · 实时语音架构升级与实测收益

本文汇总 Open Voice Agent v2 与 `chicogong/turnpilot` 在 ASR 前端抗干扰、轮次仲裁契约、流式分句与 Markdown 净化、全链路 `TextIdx` 四段时延遥测以及单句容错上的核心机制、协议契约与可复现 A/B 实测收益。

![Open Voice Agent v2 架构升级总览](assets/voice_architecture_v2.png)

## 1. 四大核心工程机制与策略

### 1.1 ASR 前端：并行热词/上下文注入、默认关闭的 200ms 异步 SVAD 否决与空终稿清屏

- **建连与起说并行注入**（`src/open_voice_agent/asr.py`、`src/open_voice_agent/session.py`）：
  - 在 `VoiceSession.start()` 与 `speech_start` 阶段通过后台任务异步调用 `resolve_asr_context_hints`，使用 `asyncio.gather(..., return_exceptions=True)` 并行拉取领域热词（`VoiceConfig.asr_hotwords` + 已启用工具名）与近期对话有效首句（`extract_recent_context_sentences`，自动过滤报错、重说提示并去重控长）。
  - **独立超时隔离**：默认 `asr_context_timeout_ms=150`，每一路独立 `asyncio.wait_for`；任一路超时或异常均无感降级，绝不阻塞实时音频推流。
  - 建连成功或更新时向远端 ASR 下发 `{"type": "context", "utterance_id": ..., "hotwords": [...], "context": [...]}`。
- **200ms 有界异步 SVAD 噪声否决（默认关闭）**：
  - `VoiceSession` 的 `svad_checker` 参数默认为 `None`（即默认不开启 SVAD 否决，需调用方显式注入异步检测器）。
  - 启用后，在 ASR 终稿到达时最多等待 `svad_veto_wait_ms=200`（可通过 `OVA_SVAD_VETO_WAIT_MS` 配置）：若在窗口内判定为电视/旁人背景声，立即拦截 LLM 调用；若超限未返回则自动放行正常语音并记录 `svad_veto_timeout`。
- **空终稿清屏协议**：
  - 当此前已向前端推送过 `asr_partial`，而最终命中 `speech_abort`、空文本、语气词噪声（`is_noise_utterance`）或 SVAD 否决时，主动发送显式清屏事件：
    ```json
    {"type": "transcript", "role": "user", "text": "", "final": true, "clear": true, "reason": "svad_noise_veto"}
    ```
  - 同时记录 `asr_noise_cleared` 遥测，消除误识别半句文本残留在屏幕上的问题。

### 1.2 TurnPilot 轮次仲裁与本地 Onset Gate 契约

- **仓库与边界**：`chicogong/turnpilot` 作为独立轮次仲裁与局部声学门控组件，与 `open-voice-agent` 通过显式协议契约松耦合集成，不侵入会话主循环。
- **异步噪声否决语义**：TurnPilot 侧通过 `NoiseVetoSignal` 独立通道输出否决信号，配合 `Decision.clear_transcript` 语义映射到 `open-voice-agent` 的空终稿清屏协议；ASR 终稿先到时遵循同样的有界等待上限（默认 `200 ms`），命中否决返回 `IGNORE_USER_TURN`，超时即放行。
- **本地滞回门控（`StreamingOnsetGate`）**：采用 1–4 帧时间戳滚动窗口与双阈值滞回（触发 `0.40` / 释放 `0.30`），在不引入额外模型依赖的前提下抑制边界抖动误触发（TurnPilot 基准实测单步开销约 `5.12 us`）。

### 1.3 LLM → TTS：双轨分句、边界瞻前保护、Markdown 状态机与有界背压

- **双轨窗口分句**（`src/open_voice_agent/llm.py`）：
  - 首句开启 `first_short_cut=True`（`first_min_chars=2`, `first_max_chars=14`），在首个标点或词边界快速切出短句送入 TTS，压低首包语音延迟（TTFA）；
  - 后续句子切换至 `next_soft_chars=24` 的自然长句窗口，兼顾韵律连贯性。
- **小数 / 版本号 / 域名 / 英文缩写瞻前保护**：
  - 识别 `3.1415926`、`v2.0.1`、`api.example.test` 及 `Dr.` / `Mr.` / `vs.` / `e.g.` 等缩写（兼容中英混排紧邻汉字场景），避免小数点或缩写点被误切为句末。
  - 首句强切优先寻找空格边界，且不在数字/小数点中间硬切。
- **Markdown 流式状态机**：
  - 遇到围栏代码块（```` ``` ```` / `~~~`）或 Markdown 表格行（`| ... |` / `|---|---|`）时进入静默吞并态，每块仅播报一次简洁语音占位提示（如“可以在对话中查看代码内容。”），正文恢复后立刻无缝续切；
  - 暂存未闭合的 Markdown 链接（如 `[label]` 后紧跟半截 URL），闭合后再提取纯文本标签；`clean_for_speech` 同步剥离静态代码块与表格分隔线。
- **有界队列背压**（`src/open_voice_agent/config.py`、`src/open_voice_agent/session.py`）：
  - `clause_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=config.tts_clause_queue_size)`，默认容量 **`maxsize=16`**（可通过 `OVA_TTS_CLAUSE_QUEUE_SIZE` 调整），在快 LLM + 慢 TTS 场景下对上游产生背压，防止内存无限堆积与陈旧文本积压。

### 1.4 全链路 `TextIdx` 四段时延遥测与单句容错兜底

- **单句 `TextIdx` 四段时延字段**（`src/open_voice_agent/telemetry.py`、`tts.py`、`session.py`）：
  - 为每轮送入 TTS 的句子分配 0 起始递增 `text_idx`，JSONL 遥测与 `round_summary` 串联的四段真实字段为：
    `first_sentence_ms`（首句切出） → `tn_first_ms`（首句文本规范化完成） → `first_audio_ms`（TTS 首块非空 PCM 输出） → `playback_start_ms`（客户端异步回传 `playback_start` WS 事件补齐）。
- **单句故障隔离与零音频兜底**：
  - 单句 TTS 失败不再中断整轮对话，而是记录 `sentence_failed` 遥测并继续合成后续句子；
  - 若整轮无有效音频产出，触发 `zero_audio_round` 显式告警事件，杜绝静默吞错。
- **无状态中继边界**：详见 [streaming-telemetry-and-relay-boundary.md](streaming-telemetry-and-relay-boundary.md)。

## 2. 实测 A/B 收益对比

通过可复现脚本 `scripts/benchmark_architecture_upgrades.py`（`open-voice-agent`）与 `scripts/benchmark_svad_and_onset.py`（`chicogong/turnpilot`）在同一组合成与流式样本上对比**人工简化基线（`BaselineSentenceChunker`）**与 v2 升级实现，实测结果如下：

![Open Voice Agent v2 × TurnPilot 实测 A/B 收益对比](assets/benchmark_gains_v2.png)

| 维度 | 指标 | 人工简化基线 (`BaselineSentenceChunker`) | 升级后 (`v2`) | 收益变化 |
| --- | --- | --- | --- | --- |
| 首包延迟 | 首句平均触发字数 / 模拟 TTFA（5 句样本，25ms/字） | 24.2 字 / 605.0 ms | 3.8 字 / 95.0 ms | **-510.0 ms (-84.3%)** |
| 文本边界 | 小数 / 版本 / 域名 / 缩写误切率（10 句 4-char SSE 流） | 10.0% | 0.0% | **清零 (-10.0 pp)** |
| 语音净化 | Markdown 代码块 / 表格 / 链接泄漏率（4 句样本） | 100.0% | 0.0% | **清零 (-100.0 pp)** |
| 抗背景声 | 背景人声误识别清屏率 / 误触发 LLM 拦截率 | 0.0% / 0.0%（无该能力） | 100.0% / 100.0% | **+100.0 pp** |
| 延迟红线 | 慢 SVAD 超时自动放行实测耗时（压测上限 80ms） | 无保护 | 81.3 ms | **严守有界上限** |
| 容错与可观测 | 单句 TTS 故障恢复率 / `TextIdx` 阶段覆盖 | 0.0% / 1 段（硬编码基线） | 100.0% / 4 段 | **全链路可归因** |
| 上下文注入 | 并行热词/上下文单路失败降级存活率 | 无注入 | 100.0% | **零阻塞降级** |
| 轮次防抖 | TurnPilot 滞回门控边界误触发次数（10 步抖动流） | 5 次（单阈值） | 2 次（0.40/0.30） | **-60.0% (5.12 us/步)** |

### 基准测试前提与口径说明

- **基线定义与 `8efaad0` 对照上下文**：`scripts/benchmark_architecture_upgrades.py` 使用脚本内置的人工简化正则基线 `BaselineSentenceChunker`（用于算法消融对照，而非读取任意 Git 历史版本）。作为历史参照，若将同一批样本直接运行在 PR #28 合并前的 `8efaad0` 提交上，当时 `SentenceChunker` 首句平均触发字数已为 `3.8` 字（已含早期首句短切）、小数/缩写边界误切率为 `30%`、Markdown 泄漏率为 `25%`——PR #28 针对 `8efaad0` 的净增量主要体现在将剩余边界误切（`30% → 0%`）与 Markdown 泄漏（`25% → 0%`）彻底清零。
- **样本量与模拟口径**：首句 TTFA 采用 5 句固定样本按 `25 ms/字` 线性模拟估算；抗背景声清屏/拦截、单句 TTS 故障恢复及并行热词注入属 v2 新增能力，基线列对应 `0.0%` / `无注入` 为无该特性时的对照基准。
- **SVAD 压测上限 vs 默认值**：基准脚本为缩短运行时间将 `svad_veto_wait_ms` 设为 `80 ms` 验证超时后放行（实测 `81.3 ms`）；生产默认值为 `200 ms`（且 `svad_checker` 默认关闭）。
- **TurnPilot 数据来源**：末行滞回门控数据（`5 → 2` 次误触发、`5.12 us/步`）来自独立仓库 `chicogong/turnpilot` 的 `scripts/benchmark_svad_and_onset.py`。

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
