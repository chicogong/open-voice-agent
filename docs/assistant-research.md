# 语音电脑助理 · Build 8 开源实现对照

2026-12-26。按公开仓库固定提交读取相关源码与仓库许可。仅对 Skyfall 的指定摘录进行直接代码复用。其余条目为架构参考，没有运行第三方项目，也没有把它们的产品宣传作为性能结果。许可列记录此次核对范围，模型、数据及依赖需要单独核对。

## 先解决真实任务

先走应用原生接口或可访问性控件，找不到确定目标再用视觉。简单指令走短路径。开放问题才需要对话模型。技能先说明能做什么和怎么验证，知识库只提供证据。接下来优先测试自动选定目标窗口、改口时保留已完成步骤，以及切换问答后回到原任务。

| 固定源码和提交 | 仓库许可 | 看到的实现 | 对小O的决定 |
|---|---|---|---|
| [owainlewis/skyfall · d934fa906](https://github.com/owainlewis/skyfall/blob/d934fa9062916eaa71dc67441366d507ab904592/Sources/Skyfall/Commands.swift) | MIT | Commands.safe 在解析前拒绝控制字符、换行和不可见格式字符。 | 直接引入第 49–55 行，复用在单行指令和输入校验。保留原有 500 字上限。实测拒绝方向覆盖符。 |
| [walidboulanouar/freefall · a85dec96a](https://github.com/walidboulanouar/freefall/blob/a85dec96ac00fbbd59b36a1f308a3b57c9a1c16a/app/Sources/FreefallCore/Commands.swift) | MIT | 区分 point 与 click，支持用可访问性元素编号代替坐标。 | 借鉴命令边界。继续用已有 AX 控件查找。后续先给控件生成短时 ID，再做多步规划。旧版面板代码仍固定在 Build 5 的提交。 |
| [openclaw/peekaboo · 3b43df70d](https://github.com/openclaw/peekaboo/blob/3b43df70d0994bc879c6cf02a5d825e8b76abbad/Apps/CLI/Sources/PeekabooCLI/Commands/Shared/SnapshotValidation.swift) | MIT | SnapshotValidation.requireDetectionResult 在没有匹配的界面快照时拒绝执行。 | 继续用小O的二次截图、PID 和窗口检查。下一步引入快照与控件关联，不直接导入整套 CLI。 |
| [Jeomon/MacOS-Use · c88574c0a](https://github.com/Jeomon/MacOS-Use/blob/c88574c0a70534a21e9490e2118f1fce04e16904/macos_use/agent/tree/service.py) | 根目录未见独立许可证 | 按活动窗口和应用组织辅助功能树，监听焦点变化。 | 只研究思路。限定在用户选择的应用，不复制实现，不开放任意脚本执行。 |
| [OpenWhispr/openwhispr · 41454d842](https://github.com/OpenWhispr/openwhispr/blob/41454d842e965528fff5c641f42da1cee6d0406e/src/components/agent/useAgentVoice.ts) | MIT | useAgentVoice 单独管理一次口述尝试，区分启动、拒绝、放弃。 | 借鉴语音输入与对话分离。小O文字和语音共用意图分流，失效轮次取消，不迁移 Electron 界面。 |
| [openai/openai-agents-python · fa042d96f](https://github.com/openai/openai-agents-python/blob/fa042d96fbb2aac9211b34fe4e1d1c3f4d92ad2f/src/agents/tool.py) | MIT | 在函数工具上区分 is_enabled 与 needs_approval。 | 设计参照。应用启动限固定名单，写入与多步操作继续独立审核。问答通道没有操作工具。未安装 SDK。 |
| [agentskills/agentskills · 83021e2be](https://github.com/agentskills/agentskills/blob/83021e2be457a9b6679148719c1f6074f0ad975e/docs/client-implementation/adding-skills-support.mdx) | Apache-2.0 | 先发现技能元数据，选定后才读指令和所需资源。 | 内置两份 SKILL.md 按需读取，当前只用本地规则匹配。未实现通用目录发现、脚本运行或完整规范兼容。 |
| [livekit/agents · a1e3c415f](https://github.com/livekit/agents/blob/a1e3c415fa81fb5f2dee61e68ea5eca2fa58fe61/livekit-agents/livekit/agents/voice/agent_session.py) | Apache-2.0 | AgentSession 集中管理输入、输出、连接与会话行为。 | 保留现有 Open Voice Agent 服务适配器。先测真实链路，再决定是否需要 WebRTC 房间；本次未加 LiveKit 依赖。 |
| [pipecat-ai/pipecat · 7d96b5112](https://github.com/pipecat-ai/pipecat/blob/7d96b511273d93a84ba1a1c762a89ea3a70477e1/examples/rag/rag-mem0.py) | BSD-2-Clause | RAG 示例分开处理对话上下文与外部记忆服务。 | 本版只保留三轮内存对话和一份用户选中的资料，明确清空边界。暂不引入云记忆。 |

## 直接复用与验收

Skyfall 摘录与旧有的四项复用一起登记在 [upstreams.json](../companions/macos-overlay/upstreams.json)，包含版本、原始路径、摘录范围和 SHA-256。用 Scripts/check-upstreams.py 对照固定检出目录并使用 --app 校验包内 THIRD_PARTY_NOTICES.txt。九个调研仓库使用浅克隆与按需读取。直接复用部分另有独立检出，未把整仓或第三方历史提交到项目。

桌面语音复用仓内 WebSocketStreamingAsrProvider，并给执行场景增加必须收到明确终稿的选项。Swift 端按已有 CosyVoice 网关协议接音频，将二进制消息重新切成 40 ms PCM 缓冲。文件问答复用 SqliteKnowledgeBase。任务仍沿用 ActionPlan 与 BoundWindow。详见[产品定位与验收](assistant-build8.md)。
