import AppKit
import ScreenCaptureKit

extension Guide {
  // Owned by Xiao O. This avoids showing real user content during a first conversation.
  @objc func practice() {
    if automation.enabled {
      automation.toggle.state = .off
      automation.windows = []
      automation.update()
      model.isEnabled = env["OVA_GUIDE_URL"] != nil && env["OVA_GUIDE_MODEL"] != nil
    }
    cancelTurn()
    previous = ""
    target = nil
    select.title = "选择窗口"
    guard #available(macOS 14.4, *) else {
      message.stringValue = "练习窗口需要 macOS 14.4 或以上版本。"
      return
    }
    if practiceWindow == nil {
      let w = NSWindow(
        contentRect: NSRect(x: 0, y: 0, width: 660, height: 360),
        styleMask: [.titled, .closable], backing: .buffered, defer: false)
      w.title = "小O · 语音指引练习"
      w.level = .floating
      w.isReleasedWhenClosed = false
      w.animationBehavior = .none
      w.center()
      let title = NSTextField(labelWithString: "试试用声音找按钮")
      title.font = .systemFont(ofSize: 25, weight: .semibold)
      title.frame = NSRect(x: 40, y: 270, width: 560, height: 42)
      w.contentView?.addSubview(title)
      let hint = NSTextField(labelWithString: "点麦克风，说「导出在哪里」，再说「那设置呢？」")
      hint.frame = NSRect(x: 40, y: 226, width: 585, height: 30)
      hint.font = .systemFont(ofSize: 15)
      hint.textColor = .secondaryLabelColor
      w.contentView?.addSubview(hint)
      for (index, name) in ["Settings", "Preview", "Export"].enumerated() {
        let button = NSButton(title: name, target: self, action: #selector(practiceChoice(_:)))
        button.frame = NSRect(x: 40 + index * 200, y: 105, width: 178, height: 52)
        button.controlSize = .large
        button.bezelStyle = .rounded
        w.contentView?.addSubview(button)
      }
      practiceWindow = w
      practiceClose = NotificationCenter.default.addObserver(
        forName: NSWindow.willCloseNotification, object: w, queue: .main
      ) { [weak self] _ in
        MainActor.assumeIsolated {
          guard let self, self.practiceActive else { return }
          self.stop()
          self.target = nil
          self.practiceActive = false
          self.select.title = "选择窗口"
        }
      }
    }
    guard let w = practiceWindow else { return }
    w.orderFrontRegardless()
    followsFront = false
    lastScreen = nil
    practiceActive = true
    let epoch = generation
    job = Task {
      do {
        try await Task.sleep(for: .milliseconds(250))
        let windows = try await SCShareableContent.currentProcess
        guard epoch == generation, practiceActive else { return }
        guard let item = windows.windows.first(where: { Int($0.windowID) == w.windowNumber }) else {
          throw GuideError.changed
        }
        target = item
        select.title = "小O · 练习窗口"
        message.stringValue = "试试「帮我点预览」，或定位后确认点击。"
      } catch {
        if epoch == generation { message.stringValue = error.localizedDescription }
      }
    }
  }

  @objc func practiceChoice(_ button: NSButton) {
    trace.log(.stepVerified, step: 1)
    message.stringValue = "已点击 " + button.title + "。继续试试另一个按钮。"
  }
}

extension Guide {
  // Only for the three buttons owned by this app. An external target is never
  // dispatched through AppKit and still requires a reviewed plan.
  func practiceClick(_ text: String, scope: Target) -> Bool {
    guard practiceActive, let w = practiceWindow, w.isVisible,
      w.windowNumber == Int(scope.id), scope.pid == getpid(),
      let steps = try? ActionPlan.parse(text, count: 1), steps.count == 1,
      case .click(let name) = steps[0].action,
      let group = labelPairs.first(where: { $0.contains(normalized(name)) }),
      let buttons = w.contentView?.subviews.compactMap({ $0 as? NSButton })
        .filter({ group.contains(normalized($0.title)) }),
      buttons.count == 1, let button = buttons.first
    else { return false }
    let anchor = w.convertPoint(toScreen: CGPoint(x: button.frame.midX, y: button.frame.midY))
    let point = CGPoint(x: anchor.x, y: NSScreen.screens[0].frame.maxY - anchor.y)
    guard scope.isVisible(at: point), practiceButton(point, label: button.title) === button else {
      trace.log(.targetChanged)
      message.stringValue = GuideError.changed.localizedDescription
      return true
    }
    button.performClick(nil)
    return true
  }
}
