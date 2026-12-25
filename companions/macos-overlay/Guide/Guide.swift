import AVFoundation
import AppKit
import Carbon
import ScreenCaptureKit

@main
struct XiaoO {
  @MainActor static func main() {
    signal(SIGPIPE, SIG_IGN)
    // A Finder launch has no shell environment. The installer supplies a versioned local runtime.
    if let root = Bundle.main.object(forInfoDictionaryKey: "XiaoORuntime") as? String {
      let support = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
        "Library/Application Support/XiaoO")
      let python = support.appendingPathComponent(root + "/bin/python").path
      if FileManager.default.isExecutableFile(atPath: python) {
        if let name = Bundle.main.object(forInfoDictionaryKey: "XiaoOAssistantModel") as? String {
          setenv("OVA_DESKTOP_MODEL", name, 0)
        }
        setenv("OVA_GUIDE_PYTHON", python, 0)
        setenv("OVA_GUIDE_AUDIO", support.appendingPathComponent("models").path, 0)
        if !CommandLine.arguments.contains("--smoke"),
          let endpoint = Bundle.main.object(forInfoDictionaryKey: "XiaoOEndpoint") as? String,
          let model = Bundle.main.object(forInfoDictionaryKey: "XiaoOModel") as? String
        {
          setenv("OVA_GUIDE_URL", endpoint, 0)
          setenv("OVA_GUIDE_MODEL", model, 0)
        }
      }
    }
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let delegate = Guide()
    app.delegate = delegate
    withExtendedLifetime(delegate) { app.run() }
  }
}

final class GuidePanel: NSPanel {
  override var canBecomeKey: Bool { true }
  override func cancelOperation(_ sender: Any?) { (NSApp.delegate as? Guide)?.stop() }
}

@MainActor
final class Guide: NSObject, NSApplicationDelegate {
  let panel = GuidePanel(
    contentRect: NSRect(x: 0, y: 0, width: 408, height: 64),
    styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
  let input = NSTextField()
  let message = StatusText(labelWithString: "")
  let select = NSButton(title: "选择窗口", target: nil, action: nil)
  let mic = NSButton(title: "说话", target: nil, action: nil)
  let sound = NSButton(checkboxWithTitle: "朗读", target: nil, action: nil)
  let model = NSButton(checkboxWithTitle: "视觉模型", target: nil, action: nil)
  let tray = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
  let confirm = NSButton(title: "确认点击", target: nil, action: nil)
  var offer: ClickOffer?
  let companion = Companion()
  let automation = Automation()
  let mini = MiniBar()
  let trace = TurnTrace()
  let voice = Voice()
  let duplex = Duplex()
  let live = StatusText(labelWithString: "本机识字   ·   麦克风已关闭   ·   ⌃⌥空格")
  var lastSpoken = ""
  var waitingForWake = false

  private var heardDuringSpeech = false
  private var awaitingIntent = false
  private var echoCandidate = false
  private var inputTask: Task<Void, Never>?
  private var micTimer: Task<Void, Never>?
  private var inputEpoch = 0
  var practiceWindow: NSWindow?
  var practiceActive = false
  var practiceClose: NSObjectProtocol?
  var target: SCWindow?
  var marker: NSWindow?
  var job: Task<Void, Never>?
  var worker: ModelTurn?
  var previous = ""
  var lastScreen: (target: Target, text: String, at: TimeInterval)?
  var followsFront = false
  var readWindowAloud = false
  var generation = 0
  var shortcut: EventHotKeyRef?
  let smoke = CommandLine.arguments.contains("--smoke")
  let env = ProcessInfo.processInfo.environment

  func applicationDidFinishLaunching(_ notification: Notification) {
    buildPanel()
    tray.button?.title = "小O"
    tray.button?.target = self
    tray.button?.action = #selector(toggle)
    duplex.receive = { [weak self] event in self?.audioEvent(event) }
    if CommandLine.arguments.contains("--assistant-check") {
      Task { await assistantCheck() }
    } else if CommandLine.arguments.contains("--stream-check") {
      Task { await streamCheck() }
    } else if CommandLine.arguments.contains("--audio-check") {
      Task { await audioCheck() }
    } else if smoke {
      sound.state = .off
      Task { await runSmoke() }
    } else {
      installShortcut()
      trace.log(AXIsProcessTrusted() ? .axAllowed : .axUnavailable)
      trace.log(CGPreflightScreenCaptureAccess() ? .screenAllowed : .screenUnavailable)
      trace.log(
        AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
          ? .micAllowed : .micUnavailable)
      if companion.high.isEnabled && !UserDefaults.standard.bool(forKey: "useLocalVoiceOnly") {
        connectVoice()
      }
      show()
      let missing = permissionStatus.filter { !$0.2 }.map { $0.0 }
      if !missing.isEmpty {
        message.stringValue = "在「… → 系统权限」开启" + missing.joined(separator: "、") + "。"
      }
    }
  }

  func installShortcut() {
    var kind = EventTypeSpec(
      eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
    InstallEventHandler(
      GetApplicationEventTarget(),
      { _, _, _ in
        DispatchQueue.main.async { (NSApp.delegate as? Guide)?.toggle() }
        return noErr
      }, 1, &kind, nil, nil)
    let id = EventHotKeyID(signature: 0x584f_5641, id: 1)
    if RegisterEventHotKey(
      UInt32(kVK_Space), UInt32(controlKey | optionKey), id,
      GetApplicationEventTarget(), 0, &shortcut) != noErr
    {
      message.stringValue = "快捷键被占用，请用菜单栏「小O」唤醒。"
    }
  }

  func buildPanel() {
    panel.isFloatingPanel = true
    panel.hidesOnDeactivate = false
    panel.isMovableByWindowBackground = true
    panel.level = .floating
    panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
    panel.backgroundColor = .clear
    panel.isOpaque = false
    panel.hasShadow = true
    panel.contentView = mini.view
    model.isEnabled =
      env["OVA_GUIDE_URL"] != nil && env["OVA_GUIDE_MODEL"] != nil && env["OVA_GUIDE_PYTHON"] != nil
    sound.state = .on
    if !smoke && env["OVA_DESKTOP_MODEL"] != nil { automation.local.state = .on }
    automation.update()
    companion.high.isEnabled = Bundle.main.object(forInfoDictionaryKey: "XiaoOAsrHost") != nil
    confirm.target = self
    confirm.action = #selector(confirmClick)
    clearClick()
    mini.build(self)
    message.changed = { [weak self] in self?.scheduleUpdate() }
    live.changed = message.changed
    companion.statusChanged = message.changed
    automation.onDismiss = { [weak self] in self?.refreshCompact() }
    duplex.playbackChanged = { [weak self] in self?.scheduleUpdate() }
    duplex.firstPCM = { [weak self] in self?.trace.log(.firstPCM) }
    trace.log(.launch)
    placePanel(summon: true)
    refreshCompact()
  }

  func show() {
    placePanel(summon: true)
    refreshCompact()
    panel.orderFrontRegardless()
  }
  @objc func toggle() {
    if panel.isVisible {
      stop()
      panel.orderOut(nil)
      trace.log(.dismissed)
    } else {
      show()
    }
  }
  @objc func quit() {
    stop()
    NSApp.terminate(nil)
  }
  @objc func mute() {
    if sound.state == .off {
      voice.silence()
      duplex.silence()
    }
  }
  @objc func changeMode() {
    stop()
    if model.state == .on {
      let alert = NSAlert()
      alert.messageText = "启用视觉模型？"
      alert.informativeText =
        "每次提问会发送所选窗口截图、问题和上一轮问答到 " + (URL(string: env["OVA_GUIDE_URL"] ?? "")?.host ?? "配置的服务")
        + "。请避开敏感内容。"
      alert.addButton(withTitle: "取消")
      alert.addButton(withTitle: "允许")
      if alert.runModal() != .alertSecondButtonReturn { model.state = .off }
    }
    live.stringValue = (model.state == .on ? "视觉模型" : "本机识字") + "   ·   麦克风已关闭   ·   ⌃⌥空格"
    message.stringValue = model.state == .on ? "视觉模式 · 提问时发送所选窗口画面" : "本机识字 · 输入按钮原文"
  }
  @objc func choose() {
    stop()
    practiceActive = false
    practiceWindow?.orderOut(nil)
    target = nil
    automation.windows = []
    automation.update()
    select.title = "选择窗口"
    let epoch = generation
    job = Task {
      do {
        let content = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: !automation.enabled)
        guard epoch == generation else { return }
        let menu = NSMenu()
        for w in content.windows
        where eligible(w) {
          guard let app = w.owningApplication,
            app.processID != ProcessInfo.processInfo.processIdentifier
          else { continue }
          let title = app.applicationName + " · " + String((w.title ?? "").prefix(36))
          let item = menu.addItem(withTitle: title, action: #selector(pick(_:)), keyEquivalent: "")
          item.representedObject = w
          item.target = self
        }
        message.stringValue = "只在提问时查看选定窗口。取消选择可解除绑定。"
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: 0), in: mini.more)
      } catch { if epoch == generation { message.stringValue = "请在隐私与安全性中允许屏幕录制，重新打开小O。" } }
    }
  }
  @objc func pick(_ item: NSMenuItem) {
    lastScreen = nil
    followsFront = false
    target = item.representedObject as? SCWindow
    select.title = item.title
    if automation.enabled, let target {
      automation.windows = [target]
      automation.update()
      message.stringValue = "已选 A。用「＋ 窗口 B」添加其他应用，或直接输入任务。"
      return
    }
    message.stringValue = "请让目标窗口保持在前面。⌃⌥空格 唤醒或收起。"
  }
  func cancelTurn() {
    companion.cancel()
    automation.reset()
    clearClick()
    generation += 1
    worker?.cancel()
    worker = nil
    job?.cancel()
    voice.stop()
    duplex.silence()
    if !duplex.active { mic.title = Duplex.configured ? "开麦" : "说话" }
    marker?.orderOut(nil)
    marker = nil
  }
  func audioEvent(_ event: AudioEvent) {
    guard duplex.active else { return }
    if waitingForWake && ["onset", "partial", "final"].contains(event.type) {
      if event.type == "final", WakePhrase.matches(event.text ?? "") {
        trace.log(.wake)
        stop()
        dictate()
      }
      return
    }
    switch event.type {
    case "ready":
      trace.log(.micReady)
      trace.log(duplex.remote ? .remoteASR : .localASR)
      mic.title = "关麦"
      live.stringValue = "● 连续聆听 · \(duplex.echoStatus) · 说话即可打断"
      if waitingForWake {
        micTimer?.cancel()
        micTimer = Task { [weak self] in
          do { try await Task.sleep(for: .seconds(900)) } catch { return }
          if self?.waitingForWake == true { self?.stop() }
        }
      } else {
        resetIdleTimer()
      }
    case "closed", "route":
      trace.log(.audioError)
      stop()
      message.stringValue =
        (event.type == "route" ? DuplexError.route : DuplexError.runtime).localizedDescription
    case "onset":
      trace.log(.speechStart)
      if automation.approval != nil || (offer != nil && !duplex.speaking && !duplex.inPlaybackTail)
      {
        heardDuringSpeech = false
        awaitingIntent = false
        echoCandidate = false
        live.stringValue = "● 正在听…"
        resetIdleTimer()
        return
      }
      if automation.running || !automation.steps.isEmpty {
        let completed = automation.completed.count
        cancelTurn()
        message.stringValue = "语音打断 · 已核对 \(completed) 步，后续步骤已取消。"
      }
      clearClick()
      heardDuringSpeech = duplex.speaking || duplex.inPlaybackTail
      awaitingIntent = duplex.speaking
      echoCandidate = false
      if awaitingIntent {
        // Pause on acoustic onset. Commit the interruption only on new words.
        duplex.hold(true)
      } else {
        cancelTurn()
      }
      live.stringValue = "● 正在听…"
      resetIdleTimer()
    case "endpoint": trace.log(.endpoint)
    case "partial":
      trace.log(.firstPartial)
      let key = normalized(event.text ?? "")
      if awaitingIntent && SpokenIntent.interruption(key) {
        cancelTurn()
        awaitingIntent = false
        live.stringValue = "● 已打断 · 正在听新要求"
        return
      }
      if awaitingIntent && !key.isEmpty {
        echoCandidate = normalized(lastSpoken).contains(key)
        if !echoCandidate && !SpokenIntent.acknowledgement(key) {
          cancelTurn()
          awaitingIntent = false
        }
      }
      if !echoCandidate { live.stringValue = "● " + (event.text ?? "") }
    case "final":
      if !duplex.remote { trace.log(.endpoint) }
      trace.log(.final)
      let text = event.text ?? ""
      let key = normalized(text)
      live.stringValue = "● 连续聆听 · \(duplex.echoStatus) · 说话即可打断"
      defer {
        duplex.hold(false)
        awaitingIntent = false
        echoCandidate = false
      }
      guard !key.isEmpty else { return }
      if StopIntent.matches(text) {
        stop()
        return
      }
      if SpokenIntent.pauses.contains(key) {
        cancelTurn()
        message.stringValue = "已打断，继续听你说。"
        return
      }
      guard !SpokenIntent.acknowledgement(key) else { return }
      if heardDuringSpeech && normalized(lastSpoken).contains(key) && key.count >= 2 { return }
      ask(automation.enabled ? text : SpokenIntent.correction(text))
    default: break
    }
  }

  func resetIdleTimer() {
    micTimer?.cancel()
    micTimer = Task { [weak self] in
      do { try await Task.sleep(for: .seconds(180)) } catch { return }
      self?.stop()
      self?.message.stringValue = "三分钟没有听到说话，已自动关麦。"
    }
  }

  @objc func stop() {
    trace.log(.stopped)
    if waitingForWake {
      waitingForWake = false
      duplex.remote = companion.high.state == .on && !companion.localRecognition
    }
    inputEpoch += 1
    inputTask?.cancel()
    micTimer?.cancel()
    duplex.stop()
    lastSpoken = ""
    awaitingIntent = false
    echoCandidate = false
    live.stringValue = (model.state == .on ? "视觉模型" : "本机识字") + "   ·   麦克风已关闭   ·   ⌃⌥空格"
    cancelTurn()
    companion.history = []
    message.toolTip = nil
    previous = ""
    lastScreen = nil
    input.stringValue = ""
    message.stringValue = ""
  }
  @objc func dictate() { beginListening(wake: false) }
  @objc func wakeStandby() {
    if waitingForWake {
      stop()
      return
    }
    beginListening(wake: true)
  }
  func beginListening(wake: Bool) {
    if Duplex.configured {
      guard mic.isEnabled else { return }
      if wake { stop() }
      if duplex.active {
        stop()
        return
      }
      guard
        wake || companion.localRecognition || companion.high.state != .on
          || companion.links.connected
      else {
        connectVoice()
        message.stringValue = "正在重连，连接后请再次开麦。"
        return
      }
      stop()
      waitingForWake = wake
      if wake { duplex.remote = false } else { companion.warmChat() }
      message.stringValue = ""
      live.stringValue = duplex.remote ? "连接 L40 识别…" : "正在准备本地语音…"
      mic.title = "取消"
      trace.log(.micRequest)
      scheduleUpdate()
      let epoch = inputEpoch
      inputTask = Task { [weak self] in
        guard let self, self.inputEpoch == epoch else { return }
        do { try await self.duplex.start() } catch {
          if self.inputEpoch == epoch {
            self.stop()
            self.message.stringValue = error.localizedDescription
          }
        }
      }
      return
    }
    if voice.listening {
      submit()
      return
    }
    guard target != nil else {
      message.stringValue = "请先选择窗口。"
      return
    }
    cancelTurn()
    input.stringValue = ""
    message.stringValue = "正在准备设备端语音识别…"
    let epoch = generation
    job = Task { [self] in
      do {
        try await voice.listen(
          update: { [weak self] text in self?.input.stringValue = text },
          finish: { [weak self] text in
            guard let self, self.generation == epoch else { return }
            if text.isEmpty {
              self.stop()
              self.message.stringValue = "未识别到问题，请重试或打字。"
            } else {
              self.input.stringValue = text
              self.submit()
            }
          })
        if epoch == generation {
          mic.title = "发送"
          message.stringValue = "正在听 · 停顿后自动发送，也可以点发送"
        }
      } catch {
        if epoch == generation {
          stop()
          message.stringValue = error.localizedDescription
        }
      }
    }
  }

  @objc func submit() {
    let text = input.stringValue
    input.stringValue = ""
    ask(text)
  }
  func ask(_ raw: String, bound: Bool = false) {
    if waitingForWake { stop() }
    var question = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    for prefix in ["小欧", "小哦", "小O", "小o"]
    where question.hasPrefix(prefix) && question.count > prefix.count {
      question = String(question.dropFirst(prefix.count)).trimmingCharacters(
        in: CharacterSet(charactersIn: "，, "))
      break
    }
    trace.begin()
    if handleBarCommand(question) { return }
    cancelTurn()
    if StopIntent.matches(question) || question == "清除" {
      stop()
      return
    }
    if !question.isEmpty && assist(question, bound: bound) { return }
    guard let window = target else {
      message.stringValue = "请先选择窗口。"
      return
    }
    guard !question.isEmpty else {
      message.stringValue = "请输入问题。"
      return
    }

    let epoch = generation
    message.stringValue = "正在查看 · " + question
    job = Task {
      do {
        let current: SCWindow
        if practiceActive, #available(macOS 14.4, *) {
          let windows = try await SCShareableContent.currentProcess
          try Task.checkCancellation()
          guard let item = windows.windows.first(where: { $0.windowID == window.windowID }) else {
            throw GuideError.changed
          }
          current = item
        } else if smoke {
          current = window
        } else {
          let windows = try await SCShareableContent.excludingDesktopWindows(
            true, onScreenWindowsOnly: true)
          try Task.checkCancellation()
          guard
            let refreshed = windows.windows.first(where: {
              $0.windowID == window.windowID
                && $0.owningApplication?.processID == window.owningApplication?.processID
            })
          else { throw GuideError.changed }
          current = refreshed
        }
        let reply: Reply
        do {
          if practiceClick(question, scope: Target(current)) { return }
          reply = try await locate(current, question: question)
        } catch GuideError.changed
          where practiceActive && model.state == .off && SpokenIntent.labelGroup(question) != nil
        {
          // Retry only a read on the app's own practice window, never a dispatched effect.
          trace.log(.practiceRefresh)
          try await Task.sleep(for: .milliseconds(160))
          guard generation == epoch, practiceActive, target?.windowID == current.windowID else {
            throw GuideError.changed
          }
          reply = try await locate(current, question: question)
        }
        try Task.checkCancellation()
        guard generation == epoch else { return }
        previous = question + " → " + reply.answer
        if practiceActive, let ticket = offer,
          ["帮我点", "请点击", "点击", "帮我点击"].contains(where: { normalized(question).hasPrefix($0) }),
          matchLabel([VisibleLabel(text: ticket.title, box: .zero)], question: question).label
            == ticket.title
        {
          confirmClick()
          return
        }
        respond(reply.answer, read: !AssistantIntent.overview(question) || model.state == .on)
      } catch {
        if generation == epoch {
          if case GuideError.changed = error {
            trace.log(.targetChanged)
          } else {
            trace.log(.failed)
          }
          message.stringValue = error.localizedDescription
        }
      }
    }
  }

  func locate(_ window: SCWindow, question: String) async throws -> Reply {
    let scope = Target(window)
    guard scope.isVisible() else { throw GuideError.changed }
    try Task.checkCancellation()
    let image = try await snapshot(window)
    try Task.checkCancellation()
    trace.log(.captured)
    try Task.checkCancellation()
    guard scope.isVisible() else { throw GuideError.changed }
    let reply: Reply
    let hintsOnly = model.state == .on && SpokenIntent.labelGroup(question) == nil
    let labels = Task { try await windowLabels(image, question: question, hintsOnly: hintsOnly) }
    defer { labels.cancel() }
    if model.state == .on {
      let group = SpokenIntent.labelGroup(question)
      let local =
        group == nil
        ? [] : ((try? await labels.value) ?? []).filter { group!.contains(normalized($0.text)) }
      try Task.checkCancellation()
      // Vision fast returns 0.5 for Latin UI labels. Only a whole, literal
      // request can use one as a read-only marker. Clicks still require AX.
      if local.count == 1,
        local[0].confidence >= 0.8
          || (local[0].confidence >= 0.5 && local[0].text.allSatisfy({ $0.isASCII }))
      {
        reply = matchLabel(local, question: question)
      } else if local.count > 1 {
        reply = Reply(answer: "有多个同名按钮，请指定左边、右边、上方或下方。")
      } else {
        let client = ModelTurn()
        worker = client
        let result = try await client.ask(image, question: question, previous: previous)
        try Task.checkCancellation()
        reply = refine(result, labels: (try? await labels.value) ?? [])
      }
    } else {
      let visible = try await labels.value
      reply =
        AssistantIntent.overview(question)
        ? overviewReply(visible) : matchLabel(visible, question: question)
    }
    try Task.checkCancellation()
    guard scope.isVisible() else { throw GuideError.changed }
    let latest = try await snapshot(window)
    try Task.checkCancellation()
    guard stable(sample(image), sample(latest), reply), scope.isVisible() else {
      throw GuideError.changed
    }
    if let x = reply.x, let y = reply.y {
      let point = CGPoint(
        x: scope.rect.minX + CGFloat(x) * scope.rect.width / 1000,
        y: scope.rect.minY + CGFloat(y) * scope.rect.height / 1000)
      guard scope.isVisible(at: point) else { throw GuideError.changed }
      draw(point, label: reply.label ?? "", scope: scope)
      prepareClick(scope, point: point, label: reply.label ?? "", pixels: sample(latest))
    }
    trace.log(worker == nil ? .localTarget : .modelTarget)
    return reply
  }

  func draw(_ point: CGPoint, label: String, scope: Target) {
    let anchor = CGPoint(x: point.x, y: NSScreen.screens[0].frame.maxY - point.y)
    if panel.frame.contains(anchor),
      let screen = NSScreen.screens.first(where: { $0.frame.contains(anchor) })
    {
      panel.setFrameOrigin(
        NSPoint(
          x: screen.visibleFrame.midX - panel.frame.width / 2, y: screen.visibleFrame.minY + 12))
    }
    guard let screen = NSScreen.screens.first(where: { $0.frame.contains(anchor) }) else { return }
    let frame = screen.frame
    let win = NSWindow(contentRect: frame, styleMask: .borderless, backing: .buffered, defer: false)
    win.level = .statusBar
    win.backgroundColor = .clear
    win.isOpaque = false
    win.hasShadow = false
    win.ignoresMouseEvents = true
    win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
    let canvas = GuideCanvas(frame: NSRect(origin: .zero, size: frame.size))
    let now = Date()
    canvas.items = [
      HighlightItem(
        xNorm: (anchor.x - frame.minX) * 1000 / frame.width,
        yNorm: (frame.maxY - anchor.y) * 1000 / frame.height, label: String(label.prefix(32)),
        color: .systemOrange,
        expiresAt: now.addingTimeInterval(6), createdAt: now)
    ]
    win.contentView = canvas
    win.orderFrontRegardless()
    marker = win
    var tick = 0
    Timer.scheduledTimer(withTimeInterval: 1 / 30, repeats: true) { [weak self, weak win] timer in
      MainActor.assumeIsolated {
        tick += 1
        guard let self, let win, self.marker === win else {
          timer.invalidate()
          return
        }
        if tick >= 180 || (tick % 6 == 0 && !scope.isVisible(at: point)) {
          win.orderOut(nil)
          self.marker = nil
          self.clearClick()
          timer.invalidate()
        } else {
          win.contentView?.needsDisplay = true
        }
      }
    }
  }
}
