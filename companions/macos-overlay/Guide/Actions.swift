import AppKit
import ApplicationServices
import ScreenCaptureKit

struct ActionFailure: LocalizedError {
  let reason: String
  init(_ why: String) { reason = why }
  var errorDescription: String? { reason }
}

enum Operation: Equatable {
  case click(String)
  case insert(String)
  case scroll(Int)
  var description: String {
    switch self {
    case .click(let s): return "点击「\(s)」"
    case .insert(let s): return "输入「\(s)」"
    case .scroll(let n): return n > 0 ? "向下滚动" : "向上滚动"
    }
  }
}

struct PlannedStep: Equatable {
  let slot: Int
  let action: Operation
}

struct ActionPlan {
  static let names = ["A", "B", "C"]
  static let allowed = [
    "preview", "预览", "next", "下一步", "下一页", "previous", "上一步", "上一页", "back", "返回", "settings", "设置",
    "preferences", "偏好设置", "help", "帮助", "search", "搜索", "展开", "折叠", "expand", "collapse", "放大",
    "缩小", "zoomin", "zoomout", "前进", "后退", "刷新", "refresh", "reload", "nextpage", "previouspage",
  ]
  static func validate(_ steps: [PlannedStep], count: Int) throws -> [PlannedStep] {
    guard (1...12).contains(steps.count) else { throw ActionFailure("请安排 1 至 12 步。") }
    for step in steps {
      guard (0..<count).contains(step.slot) else { throw ActionFailure("请先添加目标窗口。") }
      switch step.action {
      case .click(let label):
        guard allowed.contains(normalized(label)) else {
          throw ActionFailure("暂不支持自动点击「\(label)」。请手动操作。")
        }
      case .insert(let text):
        guard CommandSafety.safe(text, limit: 2000), text.count <= 500,
          !text.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains)
        else { throw ActionFailure("请输入不超过 500 字的单行文字。") }
      case .scroll(let n): guard n == 1 || n == -1 else { throw ActionFailure("请指定上下方向。") }
      }
    }
    return steps
  }

  static func parse(_ text: String, count: Int) throws -> [PlannedStep] {
    try SpokenIntent.checkPlan(text)
    var steps: [PlannedStep] = []
    var slot = 0
    var parts = [String]()
    var part = ""
    var quoted = false
    for c in text {
      if c == "「" || c == "“" { quoted = true }
      if c == "」" || c == "”" { quoted = false }
      if !quoted && "，,；;。\n".contains(c) {
        parts.append(part)
        part = ""
      } else {
        part.append(c)
      }
    }
    guard !quoted else { throw ActionFailure("请补全引号。") }
    parts.append(part)
    // ASR often omits punctuation. Separate only explicit consecutive navigation verbs,
    // never dictate separators into or out of a quoted text insertion.
    if !["输入", "写", "填", "「", "“"].contains(where: text.contains) {
      parts = parts.flatMap { part in
        part.replacingOccurrences(of: "然后再", with: "然后").components(separatedBy: "然后")
      }
    }
    for segment in parts {
      var s = segment.trimmingCharacters(in: .whitespacesAndNewlines)
      if s.isEmpty { continue }
      for prefix in [
        "麻烦", "请", "你", "帮我", "给我", "先", "然后", "接着", "再", "最后", "切换到", "切到", "在", "去", "窗口",
      ]
      where s.hasPrefix(prefix) { s.removeFirst(prefix.count) }
      for (i, name) in names.enumerated() {
        if let first = s.first,
          [name, ["一", "二", "三"][i], String(i + 1)].contains(String(first).uppercased())
        {
          slot = i
          s.removeFirst()
          break
        }
      }
      s = s.trimmingCharacters(in: CharacterSet(charactersIn: " ：:"))
      for prefix in ["窗口", "里", "中", "先"] where s.hasPrefix(prefix) { s.removeFirst(prefix.count) }
      s = s.trimmingCharacters(in: .whitespaces)
      if s.isEmpty { throw ActionFailure("请在窗口名称后指定操作。") }
      guard slot < count else { throw ActionFailure("请先选择窗口 " + names[slot]) }
      if ["点", "点击", "按"].contains(where: s.hasPrefix), s.contains("和") {
        let names = s.dropFirst(s.hasPrefix("点击") ? 2 : 1).components(separatedBy: "和")
        guard names.allSatisfy({ allowed.contains(normalized($0)) }) else {
          throw ActionFailure("请分别指定两个按钮。")
        }
        steps += names.map { PlannedStep(slot: slot, action: .click($0)) }
      } else if let prefix = ["点击一下", "点击", "点一下", "点", "按一下", "按下", "按", "输入", "写入", "写上", "填写"]
        .first(where: {
          s.hasPrefix($0)
        })
      {
        let value = String(s.dropFirst(prefix.count)).trimmingCharacters(
          in: CharacterSet(charactersIn: " ：:「」“”"))
        var label = normalized(value)
        for suffix in ["吧", "按钮", "这个", "的"] where label.hasSuffix(suffix) {
          label.removeLast(suffix.count)
        }
        steps.append(
          PlannedStep(
            slot: slot,
            action: ["输入", "写入", "写上", "填写"].contains(prefix) ? .insert(value) : .click(label)))
      } else if [
        "向下滑", "往下滑", "往下滑一点", "往下滚一点", "向下滚动一点", "下滑", "往下翻", "往下翻一页", "往下看", "向下滚动", "下滚", "向下滚",
        "下翻", "往下滚动", "往下滚", "向下翻页", "翻下页",
      ].contains(s) {
        steps.append(PlannedStep(slot: slot, action: .scroll(1)))
      } else if [
        "向上滑", "往上滑", "往上滑一点", "往上滚一点", "向上滚动一点", "上滑", "往上翻", "往上翻一页", "往上看", "向上滚动", "上滚", "向上滚",
        "上翻", "往上滚动", "往上滚", "向上翻页", "翻上页",
      ].contains(s) {
        steps.append(PlannedStep(slot: slot, action: .scroll(-1)))
      } else {
        throw ActionFailure("未理解「\(s.prefix(22))」，请分步说明。")
      }
    }
    return try validate(steps, count: count)
  }
}

// Resolve controls only under a window the user selected. Never use system-wide keystrokes.
enum AXRead {
  static func get(_ e: AXUIElement, _ key: String) -> AnyObject? {
    var v: CFTypeRef?
    guard AXUIElementCopyAttributeValue(e, key as CFString, &v) == .success else { return nil }
    return v
  }
  static func rect(_ e: AXUIElement) -> CGRect? {
    guard let pos = get(e, kAXPositionAttribute), let size = get(e, kAXSizeAttribute),
      CFGetTypeID(pos) == AXValueGetTypeID(), CFGetTypeID(size) == AXValueGetTypeID()
    else { return nil }
    var p = CGPoint.zero
    var s = CGSize.zero
    guard AXValueGetValue(pos as! AXValue, .cgPoint, &p),
      AXValueGetValue(size as! AXValue, .cgSize, &s)
    else { return nil }
    return CGRect(origin: p, size: s)
  }
  static func string(_ e: AXUIElement, _ key: String) -> String { get(e, key) as? String ?? "" }
  static func canSet(_ e: AXUIElement, _ key: String) -> Bool {
    var yes: DarwinBoolean = false
    return AXUIElementIsAttributeSettable(e, key as CFString, &yes) == .success && yes.boolValue
  }
  static func send(_ e: AXUIElement, _ key: String, _ value: CFTypeRef) throws {
    guard AXUIElementSetAttributeValue(e, key as CFString, value) == .success else {
      throw ActionFailure("控件未接受更改，已停止。")
    }
  }
  static func press(_ e: AXUIElement, _ action: String) throws {
    guard AXUIElementPerformAction(e, action as CFString) == .success else {
      throw ActionFailure("操作未获确认，已停止。")
    }
  }
}

@MainActor
final class BoundWindow {
  var scope: Target
  let app: NSRunningApplication
  let root: AXUIElement
  let window: AXUIElement
  let document: String
  let title: String
  init(_ source: SCWindow) throws {
    let selected = Target(source)
    guard let running = NSRunningApplication(processIdentifier: selected.pid),
      selected.pid != getpid()
    else { throw GuideError.changed }
    let process = AXUIElementCreateApplication(selected.pid)
    AXUIElementSetMessagingTimeout(process, 0.25)
    let matches = (AXRead.get(process, kAXWindowsAttribute) as? [AXUIElement] ?? []).filter { w in
      if let name = source.title, !name.isEmpty {
        let t = AXRead.string(w, kAXTitleAttribute)
        return t == name || t.hasPrefix(name + " – ")
      }
      return AXRead.rect(w) == selected.rect
    }
    guard matches.count == 1, let w = matches.first else { throw ActionFailure("窗口重叠或已移动，请重新绑定。") }
    scope = selected
    app = running
    root = process
    window = w
    title = AXRead.string(w, kAXTitleAttribute)
    document = AXRead.string(w, kAXDocumentAttribute)
  }
  func check() throws {
    try Task.checkCancellation()
    guard !app.isTerminated, app.isActive, scope.isVisible(),
      let focus = AXRead.get(root, kAXFocusedWindowAttribute), CFEqual(focus, window),
      let frame = AXRead.rect(window), frame.insetBy(dx: -2, dy: -2).contains(scope.rect),
      scope.rect.insetBy(dx: -2, dy: -2).contains(frame),
      AXRead.string(window, kAXDocumentAttribute) == document
    else {
      throw GuideError.changed
    }
  }
  func activate() async throws {
    try Task.checkCancellation()
    guard !app.isTerminated, AXRead.string(window, kAXDocumentAttribute) == document else {
      throw GuideError.changed
    }
    // Avoid raising an already focused, unobscured window; identity is checked
    // again immediately before every operation.
    if (try? check()) != nil { return }
    app.activate(options: [])
    try AXRead.press(window, kAXRaiseAction)
    for _ in 0..<14 {
      try await Task.sleep(for: .milliseconds(60))
      let windows = try await SCShareableContent.excludingDesktopWindows(
        true, onScreenWindowsOnly: true)
      if let fresh = windows.windows.first(where: {
        $0.windowID == scope.id && $0.owningApplication?.processID == scope.pid
      }) {
        scope = Target(fresh)
        if (try? check()) != nil {
          try await Task.sleep(for: .milliseconds(220))
          if (try? check()) != nil { return }
        }
      }
    }
    throw ActionFailure("无法确认前台窗口，已停止。")
  }

  func find(_ action: Operation) async throws -> AXUIElement {
    var queue = [window]
    var cursor = 0
    var found = [AXUIElement]()
    while cursor < queue.count {
      guard cursor < 650 else { throw ActionFailure("控件太多，请缩小操作范围。") }
      if cursor % 6 == 0 {
        try await Task.sleep(for: .milliseconds(1))
        try check()
      }
      let e = queue[cursor]
      cursor += 1
      let role = AXRead.string(e, kAXRoleAttribute)
      if ["AXMenu", "AXOutline", "AXTable"].contains(role) { continue }
      if ["AXToolbar", "AXTabGroup"].contains(role) {
        guard case .click = action else { continue }
      }
      if case .scroll = action, role == "AXScrollArea",
        let bar = AXRead.get(e, kAXVerticalScrollBarAttribute),
        CFGetTypeID(bar) == AXUIElementGetTypeID(),
        AXRead.canSet(bar as! AXUIElement, kAXValueAttribute)
      {
        found.append(e)
      }
      if case .click(let label) = action, role == "AXButton" {
        let name = normalized(ButtonIdentity.nameOf(e))
        if name == normalized(label)
          || labelPairs.contains(where: { $0.contains(name) && $0.contains(normalized(label)) })
        {
          found.append(e)
        }
      }
      if case .insert = action, ["AXTextArea", "AXTextField"].contains(role),
        AXRead.string(e, kAXSubroleAttribute) != "AXSecureTextField",
        AXRead.canSet(e, kAXValueAttribute)
      {
        found.append(e)
      }
      if ["AXButton", "AXTextField", "AXTextArea", "AXStaticText", "AXScrollBar"].contains(role) {
        continue
      }
      if let children = AXRead.get(e, kAXChildrenAttribute) as? [AXUIElement] {
        queue.append(contentsOf: children)
      }
    }
    if case .scroll = action {
      found.sort { (AXRead.rect($0)?.width ?? 0) > (AXRead.rect($1)?.width ?? 0) }
      if let first = found.first, let bar = AXRead.get(first, kAXVerticalScrollBarAttribute),
        CFGetTypeID(bar) == AXUIElementGetTypeID()
      {
        return bar as! AXUIElement
      }
    }
    if found.count > 1, case .insert = action {
      found = found.filter { AXRead.get($0, kAXFocusedAttribute) as? Bool == true }
    }
    guard found.count == 1, let control = found.first,
      AXRead.get(control, kAXEnabledAttribute) as? Bool != false,
      let rect = AXRead.rect(control), rect.intersects(scope.rect)
    else { throw ActionFailure("找不到唯一可用的控件，已停止。") }
    return control
  }

  func execute(_ action: Operation) async throws -> String {
    let e = try await find(action)
    try check()
    let value = kAXValueAttribute
    switch action {
    case .click:
      let title = ButtonIdentity.nameOf(e)
      guard ActionPlan.allowed.contains(normalized(title)), let box = AXRead.rect(e),
        let hit = ButtonIdentity.lookup(
          scope: scope, at: CGPoint(x: box.midX, y: box.midY), label: title),
        CFEqual(hit.element, e)
      else { throw GuideError.changed }
      let before = AXRead.string(window, kAXTitleAttribute)
      try check()
      try AXRead.press(e, kAXPressAction)
      for _ in 0..<10 {
        try await Task.sleep(for: .milliseconds(75))
        try check()
        if AXRead.string(window, kAXTitleAttribute) != before
          || (!ButtonIdentity.nameOf(e).isEmpty && ButtonIdentity.nameOf(e) != title)
          || AXRead.get(e, kAXEnabledAttribute) as? Bool == false
        {
          return "按钮状态已变化"
        }
      }
      throw ActionFailure("已请求点击，但未观察到状态变化，未重试。")
    case .insert(let text):
      guard let prior = AXRead.get(e, value) as? String, prior.isEmpty else {
        throw ActionFailure("输入框已有内容，已保留原文。")
      }
      try check()
      guard AXRead.get(e, value) as? String == "",
        AXRead.string(e, kAXSubroleAttribute) != "AXSecureTextField"
      else { throw GuideError.changed }
      try AXRead.send(e, value, text as CFString)
      try await Task.sleep(for: .milliseconds(130))
      try check()
      guard AXRead.string(e, value) == text else { throw ActionFailure("无法核对写入结果，未重试。") }
      return "已核对 \(text.count) 字"
    case .scroll(let sign):
      guard let before = (AXRead.get(e, value) as? NSNumber)?.doubleValue else {
        throw GuideError.changed
      }
      let after = max(0, min(1, before + Double(sign) * 0.15))
      guard abs(after - before) > 0.001 else { throw ActionFailure("已到达滚动边界。") }
      try check()
      try AXRead.send(e, value, NSNumber(value: after))
      try await Task.sleep(for: .milliseconds(280))
      try check()
      guard let actual = (AXRead.get(e, value) as? NSNumber)?.doubleValue,
        (actual - before) * Double(sign) > 0.001
      else { throw ActionFailure("滚动位置未改变，已停止。") }
      return "滚动 \(Int(before*100))% → \(Int(actual*100))%"
    }
  }
}
