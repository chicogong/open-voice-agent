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
  var approval: NSView?
  var reviewTime: TimeInterval = 0
  var onDismiss: (() -> Void)?
  var enabled: Bool { toggle.state == .on }
  func reset() {
    if let monitor { NSEvent.removeMonitor(monitor) }
    monitor = nil
    let showing = approval != nil
    approval?.removeFromSuperview()
    approval = nil
    if showing { onDismiss?() }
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
        menu.popUp(positioning: nil, at: .zero, in: mini.more)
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
      trace.log(.planFailed)
      if !AXIsProcessTrusted() {
        confirm.title = "授权点击"
        confirm.isEnabled = true
        message.stringValue = "小O 缺少辅助功能权限。点击授权后，重新说出要执行的步骤。"
      } else {
        message.stringValue = "请先选择要操作的窗口。"
      }
      return
    }
    let epoch = generation
    message.stringValue = "规划中 · 尚未操作窗口"
    job = Task {
      do {
        try SpokenIntent.checkPlan(text)
        let steps: [PlannedStep]
        do { steps = try ActionPlan.parse(text, count: a.windows.count) } catch {
          guard a.local.state == .on, SpokenIntent.requestsPlan(text) else { throw error }
          trace.log(.modelPlan)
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
        trace.log(.planReady, step: steps.count)
        if !smoke { reviewPlan() }
      } catch {
        if epoch == generation {
          trace.log(.planFailed)
          message.stringValue = error.localizedDescription
          input.stringValue = text
        }
      }
    }
  }

  @objc func reviewPlan() {
    let a = automation
    guard a.enabled, !a.steps.isEmpty, !a.running else { return }
    a.approval?.removeFromSuperview()
    let sheet = NSView(frame: NSRect(x: 0, y: 0, width: 408, height: 234))
    let scroll = NSScrollView(frame: NSRect(x: 16, y: 57, width: 376, height: 139))
    let text = NSTextView(frame: NSRect(x: 0, y: 0, width: 356, height: 139))
    text.isEditable = false
    text.isVerticallyResizable = true
    text.textContainer?.widthTracksTextView = true
    text.font = .systemFont(ofSize: 14)
    text.textContainerInset = NSSize(width: 8, height: 7)
    text.drawsBackground = false
    scroll.drawsBackground = false
    let manual = a.steps.contains {
      if case .insert = $0.action { return true }
      return false
    }
    let hint = NSTextField(labelWithString: manual ? "含文字输入，请核对后点击执行" : "核对后说「确认执行」或「取消计划」")
    hint.frame = NSRect(x: 20, y: 201, width: 370, height: 22)
    hint.font = .systemFont(ofSize: 13, weight: .semibold)
    sheet.addSubview(hint)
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
    sheet.addSubview(scroll)
    for (i, label) in ["取消", "执行 \(a.steps.count) 步"].enumerated() {
      let b = NSButton(
        title: label, target: self, action: i == 0 ? #selector(stop) : #selector(runPlan))
      b.frame = NSRect(x: 156 + i * 118, y: 12, width: 112, height: 34)
      sheet.addSubview(b)
    }
    a.approval = sheet
    a.reviewTime = ProcessInfo.processInfo.systemUptime
    sayCue("需要你确认一下。")
    refreshCompact()
    mini.view.addSubview(sheet)
    panel.orderFrontRegardless()
  }

  @objc func runPlan() {
    let a = automation
    guard a.enabled, !a.steps.isEmpty, !a.running, AXIsProcessTrusted(),
      a.steps.allSatisfy({ a.bound.indices.contains($0.slot) })
    else { return }
    duplex.silence()
    let plan = a.steps
    let bindings = a.bound
    a.reset()
    a.running = true
    trace.log(.planStart)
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
          trace.log(.stepVerified, step: i + 1)
          if smoke { print("verified", i + 1, result) }
        }
        sayCue("已经完成了。")
        message.stringValue = "完成 \(a.completed.count) 步 · " + (a.completed.last ?? "")
      } catch {
        if epoch == generation {
          trace.log(.planFailed, step: a.completed.count + 1)
          message.stringValue = "第 \(a.completed.count+1) 步停止 · " + error.localizedDescription
        }
      }
    }
  }
}
