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
    contentRect: NSRect(x: 0, y: 0, width: 520, height: 208),
    styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
  let input = NSTextField()
  let message = NSTextField(labelWithString: "先点「练习」试一试，或选择要指引的窗口。")
  let select = NSButton(title: "选择窗口", target: nil, action: nil)
  let mic = NSButton(title: "说话", target: nil, action: nil)
  let sound = NSButton(checkboxWithTitle: "朗读", target: nil, action: nil)
  let model = NSButton(checkboxWithTitle: "视觉模型", target: nil, action: nil)
  let tray = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
  let confirm = NSButton(title: "确认点击", target: nil, action: nil)
  var offer: ClickOffer?
  let automation = Automation()
  let mini = MiniBar()
  let voice = Voice()
  let duplex = Duplex()
  let live = NSTextField(labelWithString: "本机识字   ·   麦克风已关闭   ·   ⌃⌥空格")
  var lastSpoken = ""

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
    if CommandLine.arguments.contains("--audio-check") {
      Task { await audioCheck() }
    } else if smoke {
      sound.state = .off
      Task { await runSmoke() }
    } else {
      installShortcut()
      show()
    }
  }

  func applicationWillTerminate(_ notification: Notification) { stop() }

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
    let surface = NSVisualEffectView(frame: NSRect(origin: .zero, size: panel.frame.size))
    surface.material = .popover
    surface.blendingMode = .behindWindow
    surface.state = .active
    surface.wantsLayer = true
    surface.layer?.cornerRadius = 20
    surface.layer?.backgroundColor = NSColor.windowBackgroundColor.withAlphaComponent(0.86).cgColor
    surface.layer?.masksToBounds = true
    panel.contentView = surface
    installAutomation(surface)
    mini.build(self)
    func add(_ view: NSView, _ x: Int, _ y: Int, _ w: Int, _ h: Int) {
      view.frame = NSRect(x: x, y: y + (y > 45 ? 26 : 0), width: w, height: h)
      surface.addSubview(view)
    }
    func button(_ title: String, _ action: Selector, _ x: Int, _ y: Int, _ width: Int) {
      let b = NSButton(title: title, target: self, action: action)
      b.bezelStyle = .rounded
      if title == "停止" { b.contentTintColor = .systemRed }
      add(b, x, y, width, 32)
    }
    if let url = Bundle.main.url(forResource: "xiao-o-mascot", withExtension: "svg"),
      let logo = NSImage(contentsOf: url)
    {
      add(NSImageView(image: logo), 12, 96, 40, 40)
    }
    let name = NSTextField(labelWithString: "小O")
    name.font = .systemFont(ofSize: 15, weight: .bold)
    add(name, 54, 105, 42, 21)
    select.target = self
    select.action = #selector(choose)
    select.cell?.lineBreakMode = .byTruncatingTail
    add(select, 94, 98, 112, 32)
    button("练习", #selector(practice), 207, 98, 60)
    sound.state = .on
    sound.target = self
    sound.action = #selector(mute)
    add(sound, 275, 103, 64, 23)
    model.isEnabled =
      env["OVA_GUIDE_URL"] != nil && env["OVA_GUIDE_MODEL"] != nil && env["OVA_GUIDE_PYTHON"] != nil
    model.toolTip = model.isEnabled ? "按次把所选窗口画面发送给配置的模型" : "默认本机识字。配置模型地址后可开启。"
    model.target = self
    model.action = #selector(changeMode)
    add(model, 340, 103, 94, 23)
    button("隐藏", #selector(toggle), 438, 98, 70)

    message.font = .systemFont(ofSize: 14, weight: .medium)
    message.maximumNumberOfLines = 2
    message.lineBreakMode = .byTruncatingTail
    add(message, 20, 53, 480, 40)
    live.font = .systemFont(ofSize: 12, weight: .medium)
    live.textColor = .secondaryLabelColor
    live.lineBreakMode = .byTruncatingTail
    live.frame = NSRect(x: 20, y: 54, width: 342, height: 20)
    surface.addSubview(live)
    confirm.frame = NSRect(x: 365, y: 48, width: 138, height: 31)
    confirm.target = self
    confirm.action = #selector(confirmClick)
    confirm.bezelColor = .systemOrange
    surface.addSubview(confirm)
    clearClick()
    if Duplex.configured {
      mic.title = "开麦"
      mic.toolTip = "连续对话，朗读时可以直接打断。再次点击关闭麦克风。"
    }
    input.placeholderString = "输入按钮名称或问题，回车发送"
    input.bezelStyle = .roundedBezel
    input.target = self
    input.action = #selector(submit)
    input.controlSize = .large
    add(input, 15, 14, 230, 32)
    mic.bezelColor = .systemOrange
    mic.target = self
    mic.action = #selector(dictate)
    add(mic, 247, 13, 66, 32)
    button("迷你", #selector(toggleCompact), 314, 13, 56)
    button("停止", #selector(stop), 370, 13, 64)
    button("退出", #selector(quit), 439, 13, 65)
    placePanel(summon: true)
  }

  func show() {
    placePanel(summon: true)
    panel.orderFrontRegardless()
  }
  @objc func toggle() {
    if panel.isVisible {
      stop()
      panel.orderOut(nil)
      if mini.expanded != nil { toggleCompact() }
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
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: 0), in: select)
      } catch { if epoch == generation { message.stringValue = "请在隐私与安全性中允许屏幕录制，重新打开小O。" } }
    }
  }
  @objc func pick(_ item: NSMenuItem) {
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
    switch event.type {
    case "ready":
      mic.title = "关麦"
      live.stringValue = "● 连续聆听 · \(duplex.echoStatus) · 说话即可打断"
      resetIdleTimer()
    case "closed", "route":
      stop()
      message.stringValue =
        (event.type == "route" ? DuplexError.route : DuplexError.runtime).localizedDescription
    case "onset":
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
    case "partial":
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
    inputEpoch += 1
    inputTask?.cancel()
    micTimer?.cancel()
    duplex.stop()
    lastSpoken = ""
    awaitingIntent = false
    echoCandidate = false
    live.stringValue = (model.state == .on ? "视觉模型" : "本机识字") + "   ·   麦克风已关闭   ·   ⌃⌥空格"
    cancelTurn()
    previous = ""
    input.stringValue = ""
    message.stringValue = "已停止 · 没有录音或采集画面"
  }
  @objc func dictate() {
    if Duplex.configured {
      if duplex.active {
        stop()
        return
      }
      guard target != nil else {
        message.stringValue = "请先选择要指引的窗口。"
        return
      }
      stop()
      message.stringValue = "直接提问，或者说「停止」关闭麦克风。"
      live.stringValue = "正在准备本地语音…"
      mic.title = "取消"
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
    if target != nil { input.stringValue = "" }
    ask(text)
  }
  func ask(_ raw: String) {
    let question = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    cancelTurn()
    if StopIntent.matches(question) || question == "清除" {
      stop()
      return
    }
    guard let window = target else {
      message.stringValue = "请先选择窗口。"
      return
    }
    guard !question.isEmpty else {
      message.stringValue = "请输入问题。"
      return
    }

    if automation.enabled {
      preparePlan(question)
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
        let reply = try await locate(current, question: question)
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
        message.stringValue = reply.answer
        if sound.state == .on {
          if duplex.ready {
            lastSpoken = reply.answer
            duplex.say(reply.answer)
          } else {
            voice.say(reply.answer)
          }
        }
      } catch { if generation == epoch { message.stringValue = error.localizedDescription } }
    }
  }

  func locate(_ window: SCWindow, question: String) async throws -> Reply {
    let scope = Target(window)
    guard scope.isVisible() else { throw GuideError.changed }
    try Task.checkCancellation()
    let image = try await snapshot(window)
    try Task.checkCancellation()
    guard scope.isVisible() else { throw GuideError.changed }
    let reply: Reply
    let labels = Task.detached { try recognize(image) }
    defer { labels.cancel() }
    if model.state == .on {
      let group = SpokenIntent.labelGroup(question)
      let local =
        group == nil
        ? [] : ((try? await labels.value) ?? []).filter { group!.contains(normalized($0.text)) }
      try Task.checkCancellation()
      if local.count == 1, local[0].confidence >= 0.8 {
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
      reply = matchLabel(try await labels.value, question: question)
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
