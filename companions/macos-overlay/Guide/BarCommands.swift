import AppKit
import ScreenCaptureKit

extension Guide {
  @objc func toggleWindowSpeech() {
    if readWindowAloud {
      readWindowAloud = false
      duplex.silence()
      return
    }
    let alert = NSAlert()
    alert.messageText = "朗读窗口解读？"
    alert.informativeText = "本次运行期间，将把看屏回答文字发送到 L20 合成语音。回答可能包含屏幕上的私人信息。截图仍在本机处理。"
    alert.addButton(withTitle: "取消")
    alert.addButton(withTitle: "允许朗读")
    readWindowAloud = alert.runModal() == .alertSecondButtonReturn
  }
  @objc func toggleRecognition() {
    stop()
    UserDefaults.standard.set(!companion.localRecognition, forKey: "localRecognition")
    duplex.remote = companion.high.state == .on && !companion.localRecognition
    if companion.high.state == .on { connectVoice() }
    refreshSource()
    message.stringValue = duplex.remote ? "已切到 L40 识别" : "已切到本机识别"
  }
  @objc func selectVoice(_ sender: NSMenuItem) {
    guard let id = sender.representedObject as? String, CosyAudio.voices.contains(id) else {
      return
    }
    UserDefaults.standard.set(id, forKey: "cosyVoice")
    message.stringValue = "下次朗读使用 " + sender.title
  }
  @objc func moreActions() {
    let menu = NSMenu()
    menu.autoenablesItems = false
    func add(_ title: String, _ action: Selector, _ check: NSButton? = nil, _ enabled: Bool = true)
    {
      let item = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
      item.target = self
      item.state = check?.state ?? .off
      item.isEnabled = enabled && (check?.isEnabled ?? true)
    }
    add("使用当前窗口", #selector(currentWindow))
    add("选择窗口…", #selector(choose))
    if target != nil {
      add("添加另一个窗口…", #selector(addAnother), nil, automation.windows.count < 3 && !practiceActive)
      add("解除窗口绑定", #selector(releaseTarget))
    }
    add("打开练习", #selector(practice))
    menu.addItem(permissionsItem())
    menu.addItem(.separator())
    add("朗读回答", #selector(toggleSound), sound)
    add("后台语音 · L20 朗读", #selector(toggleEnhanced), companion.high)
    let recognition = menu.addItem(
      withTitle: "使用本机识别 · X-ASR", action: #selector(toggleRecognition), keyEquivalent: "")
    recognition.target = self
    recognition.isEnabled = companion.high.state == .on && companion.high.isEnabled
    recognition.state = companion.localRecognition || companion.high.state == .off ? .on : .off
    let wake = NSMenuItem(
      title: "本机待唤醒 · 你好小欧（15 分钟）", action: #selector(wakeStandby), keyEquivalent: "")
    wake.target = self
    wake.state = waitingForWake ? .on : .off
    wake.isEnabled = Duplex.configured && mic.isEnabled
    menu.addItem(wake)
    let voices = NSMenu()
    for (id, name) in zip(CosyAudio.voices, ["Vivian", "AISHELL"]) {
      let item = voices.addItem(
        withTitle: name, action: #selector(selectVoice(_:)), keyEquivalent: "")
      item.target = self
      item.representedObject = id
      item.state = CosyAudio.voice == id ? .on : .off
    }
    let voice = NSMenuItem(title: "CosyVoice 音色", action: nil, keyEquivalent: "")
    voice.submenu = voices
    menu.addItem(voice)
    let rates = NSMenu()
    for value in [Float(1), 1.15, 1.25, 1.4] {
      let item = rates.addItem(
        withTitle: "\(value)×", action: #selector(selectRate(_:)), keyEquivalent: "")
      item.representedObject = value
      item.target = self
      item.state = SpeechTempo.speed == value ? .on : .off
    }
    let speed = NSMenuItem(title: "CosyVoice 语速", action: nil, keyEquivalent: "")
    speed.submenu = rates
    menu.addItem(speed)
    add("远程视觉定位…", #selector(toggleVisual), model)
    let readScreen = menu.addItem(
      withTitle: "朗读看屏回答…", action: #selector(toggleWindowSpeech), keyEquivalent: "")
    readScreen.state = readWindowAloud ? .on : .off
    readScreen.isEnabled = companion.high.state == .on
    readScreen.target = self
    add(companion.source.title, #selector(selectSource))
    add("多窗口操作", #selector(toggleAutomation), automation.toggle)
    if automation.enabled { add("本机 AI 规划", #selector(togglePlanner), automation.local) }
    menu.addItem(.separator())
    let diag = NSMenuItem(title: "诊断", action: nil, keyEquivalent: "")
    let submenu = NSMenu()
    let logging = submenu.addItem(
      withTitle: "记录本机性能日志", action: #selector(toggleLogging), keyEquivalent: "")
    logging.target = self
    logging.state = UserDefaults.standard.bool(forKey: "diagnosticsOff") ? .off : .on
    submenu.addItem(withTitle: "查看日志文件夹", action: #selector(showLogs), keyEquivalent: "").target =
      self
    diag.submenu = submenu
    menu.addItem(diag)
    add("隐藏并关麦   ⌃⌥空格", #selector(toggle))
    add("退出小O", #selector(quit))
    menu.popUp(positioning: nil, at: NSPoint(x: 0, y: -4), in: mini.more)
  }
  @objc func selectRate(_ item: NSMenuItem) {
    if let value = item.representedObject as? Float {
      SpeechTempo.speed = value
      scheduleUpdate()
    }
  }
  @objc func toggleLogging() {
    let defaults = UserDefaults.standard
    defaults.set(!defaults.bool(forKey: "diagnosticsOff"), forKey: "diagnosticsOff")
  }
  @objc func showLogs() { NSWorkspace.shared.open(Diagnostics.directory) }
  func flip(_ b: NSButton) { b.state = b.state == .on ? .off : .on }
  @objc func toggleEnhanced() {
    flip(companion.high)
    switchVoice()
  }
  @objc func toggleVisual() {
    flip(model)
    changeMode()
  }
  @objc func togglePlanner() { flip(automation.local) }
  @objc func toggleAutomation() {
    flip(automation.toggle)
    modeChanged()
  }
  @objc func toggleSound() {
    flip(sound)
    mute()
    message.stringValue = sound.state == .on ? "已开启朗读" : "已静音"
  }
  @objc func addAnother() {
    if !automation.enabled { toggleAutomation() }
    addWindow()
  }
  @objc func releaseTarget() {
    cancelTurn()
    practiceWindow?.orderOut(nil)
    practiceActive = false
    target = nil
    followsFront = false
    lastScreen = nil
    previous = ""
    automation.windows = []
    automation.update()
    select.title = "选择窗口"
    message.stringValue = "已解除窗口绑定。"
  }
  @objc func currentWindow() { bindFront(extra: false) }
  func bindFront(extra: Bool, request: String? = nil, follow: Bool = false) {
    cancelTurn()
    guard let app = NSWorkspace.shared.frontmostApplication, app.processIdentifier != getpid()
    else {
      message.stringValue = "请先切到目标应用，再说「使用当前窗口」。"
      return
    }
    let epoch = generation
    job = Task {
      do {
        let windows = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: true)
        try Task.checkCancellation()
        guard epoch == generation,
          NSWorkspace.shared.frontmostApplication?.processIdentifier == app.processIdentifier,
          let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], 0)
            as? [[String: Any]],
          let first = list.first(where: {
            $0[kCGWindowOwnerPID as String] as? pid_t == app.processIdentifier
              && $0[kCGWindowLayer as String] as? Int == 0
          }),
          let id = first[kCGWindowNumber as String] as? CGWindowID,
          let window = windows.windows.first(where: {
            $0.windowID == id && $0.owningApplication?.processID == app.processIdentifier
          }),
          eligible(window), Target(window).isVisible()
        else { throw GuideError.changed }
        if extra, let target {
          var selected = automation.enabled ? automation.windows : [target]
          guard selected.count < 3, !selected.contains(where: { $0.windowID == id }) else {
            message.stringValue = "该窗口已绑定或已达到 3 个窗口上限。"
            return
          }
          selected.append(window)
          automation.windows = selected
          automation.toggle.state = .on
          model.state = .off
          model.isEnabled = false
        } else {
          practiceWindow?.orderOut(nil)
          practiceActive = false
          if target?.windowID != window.windowID { lastScreen = nil }
          followsFront = follow
          target = window
          select.title = windowName(window)
          automation.windows = automation.enabled ? [window] : []
        }
        previous = ""
        automation.update()
        trace.log(.bound)
        if let request {
          ask(request, bound: true)
          return
        }
        message.stringValue =
          "已绑定 " + (automation.enabled ? automation.route.stringValue : app.localizedName ?? "当前窗口")
      } catch {
        if epoch == generation {
          trace.log(.failed)
          sayCue("请把窗口移到前面。")
          message.stringValue = "未绑定。请确认屏幕录制权限，并把目标窗口移到前面。"
        }
      }
    }
  }

  func handleBarCommand(_ text: String) -> Bool {
    let key = normalized(text)
    guard CommandSafety.safe(text, limit: 2000) else { return false }
    if companion.document == nil, text.hasPrefix("在当前窗口") {
      let task = String(text.dropFirst(5)).trimmingCharacters(
        in: .whitespacesAndNewlines.union(.punctuationCharacters))
      let intent = AssistantIntent.route(task, selected: true, automation: false)
      if !task.isEmpty && (intent == .plan || intent == .guide) {
        bindFront(extra: false, request: task)
        return true
      }
    }
    if ["确认点击", "点刚才那个", "点它", "帮我点它", "就点这个", "帮我点这个"].contains(key) {
      guard offer != nil, !duplex.speaking, !duplex.inPlaybackTail, panel.isVisible else {
        message.stringValue = "请先定位一个可点击的按钮。"
        return true
      }
      confirmClick()
      return true
    }
    if ["确认执行", "执行计划"].contains(key) {
      guard automation.approval != nil else {
        message.stringValue = "没有等待确认的计划。"
        return true
      }
      guard ProcessInfo.processInfo.systemUptime - automation.reviewTime < 20, panel.isVisible,
        !duplex.speaking, !duplex.inPlaybackTail,
        !automation.steps.contains(where: {
          if case .insert = $0.action { return true }
          return false
        })
      else {
        live.stringValue = "请核对并手动确认输入"
        return true
      }
      runPlan()
      return true
    }
    switch key {
    case "使用当前窗口", "选择当前窗口", "绑定当前窗口": currentWindow()
    case "添加当前窗口": bindFront(extra: true)
    case "解除窗口绑定", "取消绑定": releaseTarget()
    case "开始练习", "打开练习":
      if companion.document == nil {
        practice()
      } else {
        message.stringValue = "请先在更多菜单移除资料，再开始练习。"
      }
    case "开启增强语音", "打开增强语音":
      if companion.high.isEnabled && companion.high.state == .off { toggleEnhanced() }
    case "说快点", "语速快一点", "说快一点":
      SpeechTempo.speed = 1.4
      scheduleUpdate()
    case "说慢点", "语速慢一点", "说慢一点":
      SpeechTempo.speed = 1.15
      scheduleUpdate()
    case "正常语速", "恢复原速":
      SpeechTempo.speed = 1
      scheduleUpdate()
    case "进入待唤醒", "等待唤醒": wakeStandby()
    case "关闭增强语音":
      if companion.high.state == .on { toggleEnhanced() }
    case "移除资料":
      if companion.document != nil { selectSource() }
    case "打开朗读", "开启朗读":
      sound.state = .on
      message.stringValue = "已开启朗读"
    case "关闭朗读", "静音":
      sound.state = .off
      mute()
      message.stringValue = "已静音"
    case "隐藏小欧", "隐藏小o", "隐藏助手":
      if panel.isVisible { toggle() }
    case "取消计划", "取消执行":
      cancelTurn()
      message.stringValue = "已取消计划。"
    case "你能做什么", "怎么用":
      cancelTurn()
      respond("我能帮你查看当前窗口，也能点击按钮和输入文字。")
    default: return false
    }
    return true
  }
}
