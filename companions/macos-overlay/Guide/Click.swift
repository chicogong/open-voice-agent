import AppKit
import ApplicationServices

// Never synthesize a mouse event from a model coordinate. A point is just a hit-test hint.
struct ButtonIdentity {
  let element: AXUIElement
  let window: AXUIElement
  let title: String
  let frame: CGRect

  func same(as other: ButtonIdentity) -> Bool {
    CFEqual(element, other.element) && CFEqual(window, other.window) && title == other.title
      && frame == other.frame
  }

  static func nameOf(_ element: AXUIElement) -> String {
    let title = AXRead.string(element, kAXTitleAttribute)
    return title.isEmpty ? AXRead.string(element, kAXDescriptionAttribute) : title
  }

  static func lookup(scope: Target, at point: CGPoint, label: String) -> ButtonIdentity? {
    guard AXIsProcessTrusted(), scope.isVisible(at: point) else { return nil }
    let app = AXUIElementCreateApplication(scope.pid)
    AXUIElementSetMessagingTimeout(app, 0.35)
    var value: AXUIElement?
    guard AXUIElementCopyElementAtPosition(app, Float(point.x), Float(point.y), &value) == .success,
      var hit = value
    else { return nil }
    func attr(_ el: AXUIElement, _ key: String) -> CFTypeRef? {
      var result: CFTypeRef?
      guard AXUIElementCopyAttributeValue(el, key as CFString, &result) == .success else {
        return nil
      }
      return result
    }
    func related(_ el: AXUIElement, _ key: String) -> AXUIElement? {
      guard let ref = attr(el, key), CFGetTypeID(ref) == AXUIElementGetTypeID() else { return nil }
      return (ref as! AXUIElement)
    }
    func rect(_ el: AXUIElement) -> CGRect? {
      guard let pos = attr(el, kAXPositionAttribute), let size = attr(el, kAXSizeAttribute),
        CFGetTypeID(pos) == AXValueGetTypeID(), CFGetTypeID(size) == AXValueGetTypeID()
      else { return nil }
      var origin = CGPoint.zero
      var extent = CGSize.zero
      guard AXValueGetValue(pos as! AXValue, .cgPoint, &origin),
        AXValueGetValue(size as! AXValue, .cgSize, &extent)
      else { return nil }
      return CGRect(origin: origin, size: extent)
    }
    for _ in 0..<3 {
      if (attr(hit, kAXRoleAttribute) as? String) == kAXButtonRole { break }
      guard let parent = related(hit, kAXParentAttribute) else { return nil }
      hit = parent
    }
    let name = nameOf(hit)
    var pid: pid_t = 0
    var actions: CFArray?
    guard AXUIElementGetPid(hit, &pid) == .success, pid == scope.pid,
      (attr(hit, kAXRoleAttribute) as? String) == kAXButtonRole,
      (attr(hit, kAXEnabledAttribute) as? Bool) == true,
      !name.isEmpty, normalized(name) == normalized(label),
      let frame = rect(hit), frame.contains(point),
      let window = related(hit, kAXWindowAttribute), let bounds = rect(window),
      bounds.insetBy(dx: -2, dy: -2).contains(scope.rect),
      scope.rect.insetBy(dx: -2, dy: -2).contains(bounds),
      AXUIElementCopyActionNames(hit, &actions) == .success,
      (actions as? [String])?.contains(kAXPressAction) == true
    else { return nil }
    return ButtonIdentity(element: hit, window: window, title: name, frame: frame)
  }
}

struct ClickOffer {
  let scope: Target
  let point: CGPoint
  let title: String
  let turn: Int
  let expires: TimeInterval
  let button: NSButton?
  let ax: ButtonIdentity?
  let pixels: [UInt8]
}

extension Guide {
  func clearClick() {
    offer = nil
    confirm.title = "确认点击"
    confirm.toolTip = "先提问定位按钮，再确认点击一次"
    confirm.isEnabled = false
    scheduleUpdate()
  }

  func practiceButton(_ point: CGPoint, label: String) -> NSButton? {
    guard practiceActive, let w = practiceWindow, w.isVisible else { return nil }
    let local = w.convertPoint(
      fromScreen: CGPoint(x: point.x, y: NSScreen.screens[0].frame.maxY - point.y))
    return w.contentView?.subviews.compactMap { $0 as? NSButton }.first {
      $0.isEnabled && !$0.isHidden && $0.frame.contains(local)
        && normalized($0.title) == normalized(label)
    }
  }

  func prepareClick(_ scope: Target, point: CGPoint, label: String, pixels: [UInt8]) {
    clearClick()
    guard !label.isEmpty, marker != nil else { return }
    let local = practiceButton(point, label: label)
    let identity =
      practiceActive ? nil : ButtonIdentity.lookup(scope: scope, at: point, label: label)
    guard let title = local?.title ?? identity?.title else {
      if !practiceActive && !AXIsProcessTrusted() {
        confirm.title = "授权点击"
        confirm.isEnabled = true
        confirm.toolTip = "在系统设置中允许小O使用辅助功能，然后重新定位"
      } else {
        confirm.title = "仅指引"
      }
      return
    }
    // External actions are limited to navigation in this preview.
    guard
      local != nil
        || ["预览", "preview", "设置", "settings", "preferences", "偏好设置", "帮助", "help", "搜索", "search"]
          .contains(normalized(title))
    else {
      confirm.title = "仅指引"
      return
    }
    offer = ClickOffer(
      scope: scope, point: point, title: title, turn: generation,
      expires: ProcessInfo.processInfo.systemUptime + 6, button: local, ax: identity, pixels: pixels
    )
    confirm.title = "点击 " + title
    confirm.toolTip = "确认点击一次「" + title + "」"
    confirm.isEnabled = true
  }

  @objc func confirmClick() {
    if offer == nil && confirm.title == "授权点击" {
      stop()
      let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
      _ = AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
      message.stringValue = "允许辅助功能后，请重新提问并确认目标。"
      return
    }
    guard let ticket = offer, let window = target, Target(window) == ticket.scope,
      marker?.isVisible == true,
      ticket.turn == generation, ProcessInfo.processInfo.systemUptime < ticket.expires,
      ticket.scope.isVisible(at: ticket.point)
    else {
      clearClick()
      message.stringValue = "目标已失效，请重新定位。"
      return
    }
    clearClick()
    if let button = ticket.button {
      guard practiceButton(ticket.point, label: ticket.title) === button else { return }
      cancelTurn()
      button.performClick(nil)
      return
    }
    guard let original = ticket.ax else { return }
    cancelTurn()
    let epoch = generation
    message.stringValue = "正在复核「" + ticket.title + "」…"
    job = Task {
      do {
        let image = try await snapshot(window)
        try Task.checkCancellation()
        let point = CGPoint(
          x: (ticket.point.x - ticket.scope.rect.minX) / ticket.scope.rect.width,
          y: (ticket.point.y - ticket.scope.rect.minY) / ticket.scope.rect.height)
        let check = Reply(answer: "", x: Int(point.x * 1000), y: Int(point.y * 1000))
        guard epoch == generation, stable(ticket.pixels, sample(image), check),
          let current = ButtonIdentity.lookup(
            scope: ticket.scope, at: ticket.point, label: ticket.title),
          original.same(as: current), ProcessInfo.processInfo.systemUptime < ticket.expires,
          ticket.scope.isVisible(at: ticket.point)
        else { throw GuideError.changed }
        let result = AXUIElementPerformAction(current.element, kAXPressAction as CFString)
        message.stringValue =
          result == .success ? "已请求点击「" + ticket.title + "」，请查看窗口变化。" : "未确认操作结果，请查看窗口。不会自动重试。"
      } catch { if generation == epoch { message.stringValue = "目标已变化，请重新定位。" } }
    }
  }
}
