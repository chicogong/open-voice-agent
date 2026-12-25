import AppKit
import ScreenCaptureKit

extension Guide {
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
    menu.addItem(.separator())
    add("朗读回答", #selector(toggleSound), sound)
    add("增强语音…", #selector(toggleEnhanced), companion.high)
    add("视觉模型…", #selector(toggleVisual), model)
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
    previous = ""
    automation.windows = []
    automation.update()
    select.title = "选择窗口"
    message.stringValue = "已解除窗口绑定。"
  }
  @objc func currentWindow() { bindFront(extra: false) }
  func bindFront(extra: Bool, request: String? = nil) {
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
          target = window
          select.title = windowName(window)
          automation.windows = automation.enabled ? [window] : []
        }
        previous = ""
        automation.update()
        trace.log(.bound)
        if let request {
          ask(request)
          return
        }
        message.stringValue =
          "已绑定 " + (automation.enabled ? automation.route.stringValue : app.localizedName ?? "当前窗口")
      } catch {
        if epoch == generation {
          trace.log(.failed)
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
    if ["确认点击", "点刚才那个"].contains(key) {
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
      respond("可以说「打开计算器」「在当前窗口点击下一步」「开始练习」，也可以直接问我问题。")
    default: return false
    }
    return true
  }
}
