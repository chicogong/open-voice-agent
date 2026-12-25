import AppKit
import ScreenCaptureKit

@MainActor
final class Automation {
  let toggle = NSButton(checkboxWithTitle: "自主操作", target: nil, action: nil)
  let add = NSButton(title: "＋ 窗口", target: nil, action: nil)
  let review = NSButton(title: "查看计划", target: nil, action: nil)
  let route = NSTextField(labelWithString: "仅按你的计划操作")
  let local = NSButton(checkboxWithTitle: "本机 AI", target: nil, action: nil)
  var windows = [SCWindow]()
  var steps = [PlannedStep]()
  var bound = [BoundWindow]()
  var completed = [String]()
  var running = false
  var monitor: Any?
  var approval: NSPanel?
  var enabled: Bool { toggle.state == .on }
  func reset() {
    if let monitor { NSEvent.removeMonitor(monitor) }
    monitor = nil
    approval?.orderOut(nil)
    approval = nil
    running = false
    steps = []
    bound = []
    review.toolTip = nil
    review.isEnabled = false
    review.title = "查看计划"
  }
  func update() {
    let names = windows.enumerated().map {
      ActionPlan.names[$0.offset] + " " + ($0.element.owningApplication?.applicationName ?? "")
    }
    route.stringValue = names.isEmpty ? "先选窗口 A" : names.joined(separator: " · ")
    route.toolTip = windows.enumerated().map {
      ActionPlan.names[$0.offset] + " " + ($0.element.title ?? "")
    }.joined(separator: "\n")
    add.isEnabled = windows.count < 3
    add.title = windows.count < 3 ? "＋ 窗口 " + ActionPlan.names[windows.count] : "已选 3 个"
    for v in [add, local, route, review] as [NSView] { v.isHidden = !enabled }
  }
}

extension Guide {
  func installAutomation(_ surface: NSView) {
    let a = automation
    func put(_ v: NSView, _ x: Int, _ width: Int) {
      v.frame = NSRect(x: x, y: 170, width: width, height: 30)
      surface.addSubview(v)
    }
    a.toggle.toolTip = "只在选定窗口内执行审核后的计划，按停止或直接插话即可中断"
    a.toggle.target = self
    a.toggle.action = #selector(modeChanged)
    put(a.toggle, 17, 97)
    a.add.target = self
    a.add.action = #selector(addWindow)
    put(a.add, 110, 94)
    a.route.lineBreakMode = .byTruncatingTail
    a.route.font = .systemFont(ofSize: 11)
    a.route.textColor = .secondaryLabelColor
    put(a.route, 208, 114)
    a.route.frame.size.height = 22
    a.local.toolTip = "无法解析时，只把本次指令交给本机 Ollama。不会提供窗口内容。"
    put(a.local, 325, 80)
    a.review.target = self
    a.review.action = #selector(reviewPlan)
    a.review.isEnabled = false
    put(a.review, 406, 101)
    a.update()
  }

  @objc func modeChanged() {
    stop()
    let a = automation
    if practiceActive {
      practiceWindow?.orderOut(nil)
      practiceActive = false
      target = nil
      select.title = "选择窗口"
    }
    a.windows = target.map { [$0] } ?? []
    model.isEnabled =
      !a.enabled && env["OVA_GUIDE_URL"] != nil && env["OVA_GUIDE_MODEL"] != nil
      && env["OVA_GUIDE_PYTHON"] != nil
    if a.enabled { model.state = .off }
    a.update()
    input.placeholderString = a.enabled ? "A 点击预览，再点下一步，B 输入「你好」" : "输入按钮名称或问题，回车发送"
    message.stringValue = a.enabled ? "选窗口后输入任务。审核一次，逐步执行；插话或停止可中断。" : "已切回指引模式。"
    live.stringValue = "麦克风已关闭 · ⌃⌥空格"
    if a.enabled && !AXIsProcessTrusted() {
      let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
      _ = AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
      message.stringValue = "需要辅助功能权限。允许小O后再选择窗口。"
    }
  }

  @objc func addWindow() {
    if target == nil {
      choose()
      return
    }
    stop()
    let epoch = generation
    job = Task {
      do {
        let list = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: false)
        guard epoch == generation else { return }
        let menu = NSMenu()
        for window in list.windows
        where eligible(window)
          && !automation.windows.contains(where: { $0.windowID == window.windowID })
        {
          let item = menu.addItem(
            withTitle: windowName(window), action: #selector(bindExtra(_:)), keyEquivalent: "")
          item.target = self
          item.representedObject = window
        }
        menu.popUp(positioning: nil, at: .zero, in: automation.add)
      } catch { if epoch == generation { message.stringValue = "请允许屏幕录制后重试。" } }
    }
  }

  func windowName(_ w: SCWindow) -> String {
    (w.owningApplication?.applicationName ?? "") + " · " + String((w.title ?? "").prefix(50))
  }
  func eligible(_ w: SCWindow) -> Bool {
    guard let app = w.owningApplication, app.processID != getpid(), w.windowLayer == 0 else {
      return false
    }
    if automation.enabled {
      return !(w.title ?? "").isEmpty && w.frame.width >= 40 && w.frame.height >= 40
    }
    return w.frame.width >= 100 && w.frame.height >= 80
  }
  @objc func bindExtra(_ item: NSMenuItem) {
    guard let w = item.representedObject as? SCWindow, automation.enabled,
      automation.windows.count < 3
    else { return }
    automation.windows.append(w)
    automation.update()
    message.stringValue = "已绑定 " + automation.route.stringValue + "。重新选择 A 可清空其他窗口。"
  }

  func preparePlan(_ text: String) {
    let a = automation
    guard AXIsProcessTrusted(), !a.windows.isEmpty else {
      message.stringValue = "请授权辅助功能并选择窗口。"
      return
    }
    let epoch = generation
    message.stringValue = "规划中 · 尚未操作窗口"
    job = Task {
      do {
        try SpokenIntent.checkPlan(text)
        let steps: [PlannedStep]
        do { steps = try ActionPlan.parse(text, count: a.windows.count) } catch {
          guard a.local.state == .on else { throw error }
          steps = try await LocalPlanner.plan(text, count: a.windows.count)
        }
        try Task.checkCancellation()
        guard epoch == generation else { return }
        let fresh = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: false)
        try Task.checkCancellation()
        let windows = try a.windows.map { selected -> BoundWindow in
          guard
            let current = fresh.windows.first(where: {
              $0.windowID == selected.windowID
                && $0.owningApplication?.processID == selected.owningApplication?.processID
            })
          else { throw GuideError.changed }
          return try BoundWindow(current)
        }
        a.bound = windows
        a.steps = steps
        a.completed = []
        a.review.isEnabled = true
        let summary = steps.map { ActionPlan.names[$0.slot] + " " + $0.action.description }.joined(
          separator: " → ")
        message.stringValue = "共 \(steps.count) 步 · " + summary
        a.review.toolTip = summary
        if !smoke { reviewPlan() }
      } catch {
        if epoch == generation {
          message.stringValue = error.localizedDescription
          input.stringValue = text
        }
      }
    }
  }

  @objc func reviewPlan() {
    let a = automation
    guard a.enabled, !a.steps.isEmpty, !a.running else { return }
    a.approval?.orderOut(nil)
    let sheet = GuidePanel(
      contentRect: NSRect(x: 0, y: 0, width: 510, height: 315),
      styleMask: [.titled, .nonactivatingPanel], backing: .buffered, defer: false)
    sheet.title = "小O · 审核任务"
    sheet.level = .floating
    sheet.hidesOnDeactivate = false
    sheet.isReleasedWhenClosed = false
    let scroll = NSScrollView(frame: NSRect(x: 16, y: 58, width: 478, height: 244))
    let text = NSTextView(frame: NSRect(x: 0, y: 0, width: 458, height: 240))
    text.isEditable = false
    text.font = .systemFont(ofSize: 14)
    text.textContainerInset = NSSize(width: 10, height: 9)
    text.string =
      (a.bound.enumerated().map {
        ActionPlan.names[$0.offset] + "  " + ($0.element.app.localizedName ?? "") + " · "
          + $0.element.title
      } + [""]
      + a.steps.enumerated().map {
        "\($0.offset+1).  " + ActionPlan.names[$0.element.slot] + "   "
          + $0.element.action.description
      }).joined(separator: "\n")
    scroll.documentView = text
    scroll.hasVerticalScroller = true
    sheet.contentView?.addSubview(scroll)
    for (i, label) in ["取消", "执行 \(a.steps.count) 步"].enumerated() {
      let b = NSButton(
        title: label, target: self, action: i == 0 ? #selector(stop) : #selector(runPlan))
      b.frame = NSRect(x: 260 + i * 118, y: 12, width: 112, height: 34)
      sheet.contentView?.addSubview(b)
    }
    sheet.center()
    sheet.orderFrontRegardless()
    a.approval = sheet
  }

  @objc func runPlan() {
    let a = automation
    guard a.enabled, !a.steps.isEmpty, !a.running, AXIsProcessTrusted() else { return }
    let plan = a.steps
    let bindings = a.bound
    a.reset()
    a.running = true
    let epoch = generation
    let initial = NSEvent.mouseLocation
    a.monitor = NSEvent.addGlobalMonitorForEvents(matching: [
      .leftMouseDown, .rightMouseDown, .keyDown, .scrollWheel, .mouseMoved,
    ]) { [weak self] event in
      if event.type == .mouseMoved
        && hypot(NSEvent.mouseLocation.x - initial.x, NSEvent.mouseLocation.y - initial.y) < 28
      {
        return
      }
      Task { @MainActor in
        guard let self, self.generation == epoch, self.automation.running else { return }
        self.cancelTurn()
        self.message.stringValue = "已交还控制权 · 完成 \(self.automation.completed.count) 步"
      }
    }
    job = Task {
      defer { if epoch == generation { a.reset() } }
      do {
        var active: Int?
        for (i, step) in plan.enumerated() {
          try Task.checkCancellation()
          guard epoch == generation else { return }
          let binding = bindings[step.slot]
          message.stringValue =
            "\(i+1)/\(plan.count) · " + ActionPlan.names[step.slot] + " " + step.action.description
          if let active { try bindings[active].check() }
          if active != step.slot {
            guard
              AXRead.string(binding.window, kAXTitleAttribute) == binding.title
                || plan[..<i].contains(where: { $0.slot == step.slot })
            else { throw GuideError.changed }
            try await binding.activate()
            active = step.slot
          }
          // Verified steps can advance early. Keep a takeover window for text writes.
          if case .insert = step.action {
            try await Task.sleep(for: .milliseconds(250))
          } else {
            try await Task.sleep(for: .milliseconds(80))
          }
          let result = try await binding.execute(step.action)
          try Task.checkCancellation()
          a.completed.append(result)
          if smoke { print("verified", i + 1, result) }
        }
        message.stringValue = "完成 \(a.completed.count) 步 · " + (a.completed.last ?? "")
      } catch {
        if epoch == generation {
          message.stringValue = "第 \(a.completed.count+1) 步停止 · " + error.localizedDescription
        }
      }
    }
  }
}
