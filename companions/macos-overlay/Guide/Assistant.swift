import AppKit
import UniformTypeIdentifiers

enum AssistantIntent: Equatable {
  case launch(String, String)
  case capabilities, clock, screen, guide, plan, chat, clarify, unclearClick, rejected
  static let apps = [
    ("浏览器", "com.apple.Safari"), ("谷歌浏览器", "com.google.Chrome"), ("Chrome", "com.google.Chrome"),
    ("谷歌", "com.google.Chrome"), ("设置", "com.apple.systempreferences"),
    ("备忘录", "com.apple.Notes"), ("提醒事项", "com.apple.reminders"), ("地图", "com.apple.Maps"),
    ("照片", "com.apple.Photos"), ("音乐", "com.apple.Music"), ("邮件", "com.apple.mail"),
    ("文件管理器", "com.apple.finder"), ("时钟", "com.apple.clock"), ("词典", "com.apple.Dictionary"),
    ("活动监视器", "com.apple.ActivityMonitor"), ("计算器", "com.apple.calculator"),
    ("文本编辑", "com.apple.TextEdit"),
    ("预览", "com.apple.Preview"), ("日历", "com.apple.iCal"), ("Safari", "com.apple.Safari"),
    ("访达", "com.apple.finder"), ("系统设置", "com.apple.systempreferences"),
  ]
  static func overview(_ text: String) -> Bool {
    let key = normalized(text)
    return ["屏幕", "界面", "页面", "窗口"].contains(where: key.contains)
      && ["有什么", "是什么", "看见", "看到", "看看", "看一下", "看得到", "干嘛", "做什么", "有哪些"].contains(
        where: key.contains)
      && !["不要", "别看", "不用", "禁止"].contains(where: key.contains)
  }
  static func route(_ text: String, selected: Bool, automation: Bool) -> Self {
    let key = normalized(text)
    if [
      "你能做什么", "你可以做什么", "你会什么", "你能干嘛", "你能干什么", "你有什么功能", "你会做什么", "你可以帮我做什么", "你能帮我做什么", "你有什么用",
    ].contains(key) {
      return .capabilities
    }
    if ["几点了", "现在几点", "现在几点了", "现在是什么时间", "今天几号", "今天星期几"].contains(key) { return .clock }
    if ["别点", "不要点", "别打开", "不要打开", "取消操作", "别输入", "不要输入", "不要操作"].contains(where: key.hasPrefix) {
      return .rejected
    }
    if ["别看", "不要看", "不用看", "禁止看", "不要读取", "不要分析", "别打开", "不要打开"].contains(where: key.contains) {
      return .rejected
    }
    if SpokenIntent.requestsPlan(text) { return .plan }
    if !["输入", "写入", "帮我输入", "请帮我输入", "帮我写入"].contains(where: key.hasPrefix)
      && WindowQuestion.matches(text) && (try? ActionPlan.parse(text, count: 3)) == nil
    {
      return .screen
    }
    if CommandSafety.safe(text) {
      for (app, id) in apps {
        if [
          "打开", "请打开", "帮我打开", "给我打开", "帮我开一下", "请帮我打开", "打开一下", "启动", "切到", "切换到", "帮我切换到", "帮我切到",
          "帮我启动",
        ].contains(where: {
          [$0 + normalized(app), $0 + normalized(app) + "吧"].contains(key)
        }) {
          return .launch(app, id)
        }
      }
    }
    if ["打开", "帮我打开", "请打开", "启动"].contains(where: key.hasPrefix) { return .clarify }
    if [
      "聊聊", "陪我", "帮我规划", "帮我梳理", "有点累", "解释", "请解释", "讲讲", "什么是", "为什么", "你好", "我今天", "我感觉",
      "根据资料", "查资料", "我刚才",
    ]
    .contains(where: key.hasPrefix) {
      return .chat
    }
    let isTask = (try? ActionPlan.parse(text, count: 3)) != nil
    if isTask { return .plan }
    if ["帮我点", "请帮我点", "点一下", "请点击", "点击"].contains(where: key.hasPrefix)
      && !automation
    {
      return .unclearClick
    }
    if ["帮我点击", "点击", "帮我输入", "输入", "滚动", "帮我滚动"].contains(where: key.hasPrefix) {
      return .plan
    }
    if overview(text) || SpokenIntent.labelGroup(text) != nil
      || [
        "这个窗口", "这个按钮", "当前页面", "这个界面", "这个页面", "屏幕上", "那个按钮", "这个图标", "控件在哪里", "导出按钮", "左边的",
        "右边的",
      ].contains(where: key.contains)
    {
      return .guide
    }
    if automation
      && ["帮我按", "接着点", "帮我写", "去A", "去B", "去C", "往下", "往上", "再点"].contains(where: {
        key.hasPrefix(normalized($0))
      })
    {
      return .plan
    }
    if selected && !automation && key.count <= 5 && !key.contains("吗") && !key.contains("谁")
      && !["你好", "谢谢", "再讲讲", "有点累", "讲个笑话"].contains(key)
    {
      return .guide
    }
    return .chat
  }
}

@MainActor final class Companion {
  let high = NSButton(checkboxWithTitle: "增强语音", target: nil, action: nil)
  let source = NSButton(title: "添加资料", target: nil, action: nil)
  let status = NSTextField(labelWithString: "本机语音 · 未添加资料")
  var statusChanged: (() -> Void)?
  var localRecognition: Bool {
    UserDefaults.standard.object(forKey: "localRecognition") as? Bool ?? true
  }
  var history = [[String]]()
  var document: URL?
  let links = VoiceLinks()
  var conversation: Process?
  var linkTask: Task<Void, Never>?
  var prewarm: Task<Void, Never>?
  private var warmedAt: TimeInterval?
  func warmChat() {
    guard prewarm == nil, conversation == nil,
      let python = ProcessInfo.processInfo.environment["OVA_GUIDE_PYTHON"]
    else { return }
    if let warmedAt, ProcessInfo.processInfo.systemUptime - warmedAt < 300 { return }
    prewarm = Task {
      defer { prewarm = nil }
      // Prime the same chat template and system prefix, never user history or documents.
      let ok = await Task.detached(priority: .utility) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: python)
        p.arguments = ["-I", "-m", "open_voice_agent.desktop_assistant", "--warm"]
        p.standardInput = FileHandle.nullDevice
        p.standardOutput = FileHandle.nullDevice
        do { try p.run() } catch { return false }
        p.waitUntilExit()
        return p.terminationStatus == 0
      }.value
      if ok { warmedAt = ProcessInfo.processInfo.systemUptime }
    }
  }
  func cancel() {
    if let conversation, conversation.isRunning { conversation.terminate() }
    conversation = nil
  }
  func answer(_ question: String, onDelta: @escaping @MainActor (String) -> Void = { _ in })
    async throws -> String
  {
    guard let python = ProcessInfo.processInfo.environment["OVA_GUIDE_PYTHON"] else {
      throw DuplexError.runtime
    }
    let process = Process()
    conversation = process
    let input = Pipe()
    let output = Pipe()
    process.executableURL = URL(fileURLWithPath: python)
    process.arguments = ["-I", "-m", "open_voice_agent.desktop_assistant"]
    process.standardInput = input
    process.standardOutput = output
    let bytes = try JSONSerialization.data(withJSONObject: [
      "question": String(question.prefix(1500)), "history": history,
      "document": document?.path ?? "",
    ])
    try process.run()
    defer { if conversation === process { conversation = nil } }
    let text = try await Task.detached {
      try input.fileHandleForWriting.write(contentsOf: bytes)
      try input.fileHandleForWriting.close()
      var pending = Data()
      var answer = ""
      while true {
        let data = output.fileHandleForReading.availableData
        guard !data.isEmpty else { throw DuplexError.runtime }
        pending.append(data)
        while let end = pending.firstIndex(of: 10) {
          let row = pending[..<end]
          pending.removeSubrange(...end)
          if row.elementsEqual("null".utf8) {
            return answer.trimmingCharacters(in: .whitespacesAndNewlines)
          }
          let delta = try JSONDecoder().decode(String.self, from: row)
          answer += delta
          await onDelta(delta)
        }
      }
    }.value
    try Task.checkCancellation()
    guard !text.isEmpty else { throw DuplexError.runtime }
    history = Array((history + [[String(question.prefix(400)), text]]).suffix(5))
    return text
  }
}

extension Guide {
  func refreshSource() {
    defer { companion.statusChanged?() }
    let c = companion
    c.status.stringValue =
      (c.links.connected ? (c.localRecognition ? "本机识别 · L20 朗读" : "L40 识别 · L20 朗读") : "本机语音")
      + " · "
      + (c.document?.lastPathComponent ?? "未添加资料")
    c.source.title = c.document == nil ? "添加资料" : "移除资料"
  }
  @objc func selectSource() {
    stop()
    let c = companion
    if c.document != nil {
      c.document = nil
      refreshSource()
      return
    }
    let picker = NSOpenPanel()
    picker.allowedContentTypes = [.plainText, UTType(filenameExtension: "md") ?? .plainText]
    picker.message = "选择 UTF-8 文本或 Markdown（最多 500 KB）。本机检索，不朗读回答。增强语音仍会远程识别你的提问。"
    if picker.runModal() == .OK, let url = picker.url {
      guard ["txt", "md"].contains(url.pathExtension.lowercased()),
        let size = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize, size <= 512000
      else {
        message.stringValue = "请选择 500 KB 内的 .txt 或 .md 文件。"
        return
      }
      c.document = url
      refreshSource()
      message.stringValue = "资料已选中。直接提问，点「移除资料」恢复普通聊天。"
    }
  }
  func applicationWillTerminate(_ notification: Notification) {
    companion.linkTask?.cancel()
    companion.links.close()
    stop()
  }
  @objc func switchVoice() {
    stop()
    let c = companion
    c.linkTask?.cancel()
    c.links.close()
    duplex.remote = false
    refreshSource()
    UserDefaults.standard.set(c.high.state != .on, forKey: "useLocalVoiceOnly")
    guard c.high.state == .on else { return }
    connectVoice()
  }

  func connectVoice() {
    let c = companion
    c.high.state = .on
    c.warmChat()
    duplex.remote = !c.localRecognition
    c.high.isEnabled = false
    mic.isEnabled = false
    c.status.stringValue = "正在连接语音服务…"
    scheduleUpdate()
    c.linkTask = Task {
      defer {
        c.high.isEnabled = true
        mic.isEnabled = true
        refreshSource()
      }
      do {
        try await c.links.connect(localRecognition: c.localRecognition)
        duplex.remote = !c.localRecognition
        trace.log(.online)
        if message.stringValue.hasPrefix("语音连接失败") { message.stringValue = "" }
      } catch {
        trace.log(.offline)
        message.stringValue = "语音连接失败。可在更多菜单重新开启后台语音。"
      }
    }
  }
  func sayCue(_ text: String) {
    guard sound.state == .on, companion.high.state == .on,
      companion.document == nil, !smoke, CosyAudio.cues[text] != nil,
      companion.links.connected || CosyAudio.prepared(text) != nil
    else { return }
    lastSpoken = text
    duplex.sayCloud(text) { [weak self] in self?.trace.log(.voiceFailed) }
  }
  func respond(_ answer: String, read: Bool = true) {
    trace.log(.answer)
    message.stringValue = answer
    message.toolTip = answer
    guard read && sound.state == .on else { return }
    lastSpoken = answer
    if companion.high.state == .on {
      guard companion.links.connected || CosyAudio.prepared(answer) != nil else {
        live.stringValue = "增强语音未连接，仅显示文字"
        return
      }
      duplex.sayCloud(answer) { [weak self] in
        self?.trace.log(.voiceFailed)
        self?.live.stringValue = "合成失败 · 已保留文字回答"
      }
    } else if duplex.ready {
      duplex.say(answer)
    } else {
      voice.say(answer)
    }
  }
  func assist(_ question: String, bound: Bool = false) -> Bool {
    let c = companion
    let epoch = generation
    var intent: AssistantIntent =
      c.document != nil
      ? .chat
      : AssistantIntent.route(
        question, selected: target != nil, automation: automation.enabled)
    let recent = lastScreen.flatMap { last -> String? in
      guard let target, Target(target) == last.target,
        ProcessInfo.processInfo.systemUptime - last.at < 60
      else { return nil }
      return last.text
    }
    if c.document == nil, recent != nil, WindowQuestion.followUp(question),
      intent == .chat || intent == .guide
    {
      intent = .screen
    }
    if intent != .screen { lastScreen = nil }
    if !bound && !practiceActive
      && (target == nil || (followsFront && automation.windows.count <= 1))
      && (intent == .screen
        || (intent == .guide && model.state == .off && SpokenIntent.labelGroup(question) != nil)
        || (intent == .plan
          && ((try? ActionPlan.parse(question, count: 1)) != nil
            || SpokenIntent.requestsPlan(question))))
    {
      bindFront(extra: false, request: question, follow: true)
      return true
    }
    switch intent {
    case .screen:
      guard let window = target else {
        message.stringValue = "请先选中要查看的窗口。"
        return true
      }
      trace.log(.locate)
      message.stringValue = "正在本机查看窗口…"
      job = Task {
        do {
          let reply = try await readWindow(question, window: window, context: recent ?? "")
          guard generation == epoch, !Task.isCancelled else { return }
          lastScreen = (
            Target(window), question + " → " + reply.answer, ProcessInfo.processInfo.systemUptime
          )
          respond(reply.answer, read: readWindowAloud && companion.high.state == .on)
        } catch {
          guard generation == epoch else { return }
          trace.log(.failed)
          message.stringValue = error.localizedDescription
        }
      }
    case .capabilities:
      respond("我能帮你查看当前窗口，也能点击按钮和输入文字。")
    case .clock:
      trace.log(.clock)
      let date = DateFormatter()
      date.locale = Locale(identifier: "zh_CN")
      date.dateFormat = "今天是M月d日 EEEE，HH点mm分。"
      respond(date.string(from: Date()))
    case .launch(let app, let id):
      trace.log(.launchRequest)
      guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id) else {
        respond("没找到" + app + "。")
        return true
      }
      message.stringValue = "正在打开" + app + "…"
      job = Task {
        do {
          try Task.checkCancellation()
          let active = try await NSWorkspace.shared.openApplication(at: url, configuration: .init())
          guard epoch == generation else { return }
          let ok = active.bundleIdentifier == id && !active.isTerminated
          trace.log(ok ? .launchVerified : .failed)
          respond(ok ? "已打开" + app + "。" : "没有确认应用启动。")
        } catch { if epoch == generation { respond("没有成功打开" + app + "。") } }
      }
    case .chat:
      trace.log(c.document == nil ? .chat : .knowledge)
      message.stringValue = c.document == nil ? "正在想…" : "正在查阅选中的资料…"
      job = Task { [self] in
        do {
          let useRemote =
            c.document == nil && sound.state == .on && c.high.state == .on && c.links.connected
          let connection = useRemote ? CosyConnection() : nil
          let (deltas, pipe) = AsyncStream<String>.makeStream()
          defer { pipe.finish() }
          var answer = ""
          let result = try await c.answer(question) { [weak self] part in
            guard let self, self.generation == epoch else { return }
            if answer.isEmpty {
              self.trace.log(.firstToken)
              if useRemote && self.sound.state == .on {
                self.duplex.sayCloud(deltas, connection: connection) { [weak self] in
                  self?.trace.log(.voiceFailed)
                  self?.live.stringValue = "合成失败 · 已保留文字回答"
                }
              }
            }
            answer += part
            self.message.stringValue = answer
            if useRemote {
              self.lastSpoken = answer
              if self.sound.state == .on { pipe.yield(part) }
            }
          }
          guard epoch == generation else { return }
          pipe.finish()
          respond(result, read: c.document == nil && !useRemote)
        } catch {
          if epoch == generation {
            duplex.silence()
            trace.log(.failed)
            message.stringValue = "暂时无法回答，请检查本机 Ollama 和资料格式。"
          }
        }
      }
    case .unclearClick: respond("没听清可操作的按钮名，没有点击。请说完整名称，或先问按钮在哪里。")
    case .clarify: respond("要打开哪个应用？可以说「打开计算器」或「打开文本编辑」。")
    case .rejected: respond("我没有操作。")
    case .guide:
      trace.log(.locate)
      return false
    case .plan:
      trace.log(.operate)
      if practiceActive { return false }
      guard let target else {
        respond("请先选择窗口，再说要点的按钮名称。")
        return true
      }
      if !automation.enabled {
        automation.toggle.state = .on
        automation.windows = [target]
        automation.update()
        model.state = .off
        model.isEnabled = false
      }
      preparePlan(question)
    }
    return true
  }
}

// Bounded diagnostics. Only synthetic PCM, a disposable knowledge document and a fixed TTS line.
// No device capture, audio output, application launch or desktop mutation.
extension Guide {
  func assistantCheck() async {
    var passed = false
    do {
      sound.state = .off
      for (text, expected) in [
        ("打开计算器", AssistantIntent.launch("计算器", "com.apple.calculator")),
        ("帮我打开文本编辑", .launch("文本编辑", "com.apple.TextEdit")),
        ("请打开计算器再发送", .clarify), ("不要打开计算器", .rejected),
        ("怎么打开计算器", .chat), ("陪我聊聊", .chat), ("我今天有点累", .chat),
        ("现在几点了", .clock), ("导出在哪里", .guide), ("点击下一步", .plan),
        ("A 点击预览，B 输入「你好」", .plan),
      ] {
        guard AssistantIntent.route(text, selected: false, automation: false) == expected else {
          throw GuideError.changed
        }
      }
      guard (try? ActionPlan.parse("输入「ab\u{202e}cd」", count: 1)) == nil else {
        throw GuideError.changed
      }
      ask("现在几点了")
      guard message.stringValue.contains("今天是") && target == nil else { throw GuideError.changed }
      print("PASS 11 intents, unsafe format rejected, no-window time skill")
      let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(
        UUID().uuidString + ".md")
      try "海鸥计划的验收口令是蓝莓七号。".write(to: tmp, atomically: true, encoding: .utf8)
      defer { try? FileManager.default.removeItem(at: tmp) }
      companion.document = tmp
      ask("根据资料，海鸥计划的验收口令是什么？")
      await job?.value
      guard message.stringValue.contains("蓝莓七号") else { throw GuideError.model }
      print("PASS local Ollama grounded answer from selected document")
      companion.document = nil
      stop()
      ask("我今天想给小狗起名叫豆包。")
      await job?.value
      ask("我刚才说给小狗起了什么名字？")
      await job?.value
      guard message.stringValue.contains("豆包"), companion.history.count == 2 else {
        throw GuideError.model
      }
      stop()
      guard companion.history.isEmpty else { throw GuideError.changed }
      print("PASS conversational follow-up and clear")
      try await companion.links.connect()
      guard let path = env["OVA_DUPLEX_FIXTURE"] else { throw DuplexError.runtime }
      var ready = false
      var heard = false
      var partial = false
      duplex.remote = true
      duplex.receive = { event in
        if event.type == "ready" { ready = true }
        if event.type == "partial" { partial = true }
        if event.type == "final", event.text?.contains("设置") == true { heard = true }
      }
      try await duplex.start(replayRate: 48000)
      for _ in 0..<100 {
        if ready { break }
        try await Task.sleep(for: .milliseconds(100))
      }
      guard ready else { throw DuplexError.runtime }
      let data = try Data(contentsOf: URL(fileURLWithPath: path))
      let start = Date()
      for i in stride(from: 0, to: data.count, by: 3072) {
        duplex.inject(data.subdata(in: i..<min(data.count, i + 3072)))
        try await Task.sleep(for: .milliseconds(32))
        if heard { break }
      }
      for _ in 0..<30 {
        if heard { break }
        try await Task.sleep(for: .milliseconds(100))
      }
      guard heard else { throw GuideError.speech }
      duplex.stop()
      print(
        "PASS remote ASR target partial=\(partial) finalMs=\(Int(-start.timeIntervalSinceNow*1000))"
      )
      let t = Date()
      var total = 0
      var testSpeech = Data()
      try await CosyAudio.stream("找到了，设置在左上角。") { chunk in
        if total == 0 { print("TTS firstPCMms=\(Int(-t.timeIntervalSinceNow*1000))") }
        testSpeech.append(chunk)
        total += chunk.count
      }
      if let dir = env["XIAOO_SYNTHETIC_PREVIEW"] {
        try testSpeech.write(
          to: URL(fileURLWithPath: dir, isDirectory: true).appendingPathComponent("demo-raw.pcm"),
          options: .withoutOverwriting)
      }
      guard total > 4800 else { throw DuplexError.runtime }
      passed = true
      print("PASS CosyVoice3 bytes=\(total)")
    } catch { print("FAIL assistant check", error.localizedDescription) }
    companion.links.close()
    stop()
    exit(passed ? 0 : 1)
  }
}
