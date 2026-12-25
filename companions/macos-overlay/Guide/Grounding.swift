import AppKit
import ScreenCaptureKit
import Vision

struct Reply: Codable {
  let answer: String
  var x: Int?
  var y: Int?
  var label: String?
}

enum GuideError: LocalizedError {
  case changed, model, tooLarge, speech
  var errorDescription: String? {
    switch self {
    case .changed: return "窗口已变化或被遮挡，请回到目标窗口再问。"
    case .model: return "视觉模型未响应，请检查服务或切回本机识字。"
    case .tooLarge: return "画面过大，请缩小窗口。"
    case .speech: return "需要麦克风权限和设备端中文听写，也可以直接打字。"
    }
  }
}

struct Target: Equatable {
  let id: CGWindowID
  let pid: pid_t
  let rect: CGRect
  init(_ window: SCWindow) {
    id = window.windowID
    pid = window.owningApplication?.processID ?? -1
    rect = window.frame
  }

  // WindowServer and ScreenCaptureKit use global top-left coordinates.
  func isVisible(at point: CGPoint? = nil) -> Bool {
    guard
      let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], 0)
        as? [[String: Any]]
    else { return false }
    for item in list {
      guard let bounds = item[kCGWindowBounds as String] as? NSDictionary,
        let frame = CGRect(dictionaryRepresentation: bounds)
      else { continue }
      if item[kCGWindowNumber as String] as? CGWindowID == id {
        return item[kCGWindowOwnerPID as String] as? pid_t == pid && frame == rect
      }
      if item[kCGWindowOwnerPID as String] as? pid_t == ProcessInfo.processInfo.processIdentifier {
        continue
      }
      // WindowServer also lists transparent, display-sized status overlays.
      // Check normal windows and popup/menu layers, not global HUD surfaces.
      let layer = item[kCGWindowLayer as String] as? Int ?? 0
      let globalHUD = layer == 20 && frame.contains(rect)
      if let point, frame.contains(point), layer >= 0, !globalHUD { return false }
      if item[kCGWindowLayer as String] as? Int == 0 && frame.intersects(rect) { return false }
    }
    return false
  }
}

func snapshot(_ window: SCWindow) async throws -> CGImage {
  let config = SCStreamConfiguration()
  let scale = min(2, 1280 / max(window.frame.width, window.frame.height))
  config.width = Int(window.frame.width * scale)
  config.height = Int(window.frame.height * scale)
  config.showsCursor = false
  config.ignoreShadowsSingleWindow = true
  return try await SCScreenshotManager.captureImage(
    contentFilter: SCContentFilter(desktopIndependentWindow: window), configuration: config)
}

func sample(_ image: CGImage) -> [UInt8] {
  var pixels = [UInt8](repeating: 0, count: 96 * 64)
  pixels.withUnsafeMutableBytes { data in
    let ctx = CGContext(
      data: data.baseAddress, width: 96, height: 64, bitsPerComponent: 8,
      bytesPerRow: 96, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
    ctx.interpolationQuality = .high
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: 96, height: 64))
  }
  return pixels
}

func stable(_ a: [UInt8], _ b: [UInt8], _ reply: Reply) -> Bool {
  guard a.count == 6144, b.count == a.count else { return false }
  var total = 0
  for i in a.indices {
    let diff = abs(Int(a[i]) - Int(b[i]))
    if let x = reply.x, let y = reply.y,
      abs(i % 96 - x * 96 / 1000) <= 3, abs(i / 96 - y * 64 / 1000) <= 3,
      diff > 32
    {
      return false
    }
    total += diff
  }
  return total < a.count * 3
}

struct VisibleLabel {
  let text: String
  let box: CGRect  // Vision lower-left
  var confidence: Float = 1
  var x: Int { Int((box.midX * 1000).rounded()) }
  var y: Int { Int(((1 - box.midY) * 1000).rounded()) }
}

let labelPairs = [
  ["导出", "export"], ["导入", "import"], ["设置", "settings", "偏好设置", "preferences"], ["分享", "share"],
  ["保存", "save"], ["另存为", "saveas"], ["取消", "cancel"], ["关闭", "close"], ["下载", "download"],
  ["搜索", "search"], ["复制", "copy"], ["粘贴", "paste"], ["编辑", "edit"], ["帮助", "help"], ["新建", "new"],
  ["打印", "print"], ["删除", "delete"], ["下一步", "next"], ["上一步", "back"], ["预览", "preview"],
  ["放大", "zoomin"], ["缩小", "zoomout"], ["刷新", "refresh", "reload"], ["下一页", "nextpage"],
  ["上一页", "previouspage"], ["展开", "expand"], ["折叠", "collapse"], ["开始", "start"], ["暂停", "pause"],
  ["继续", "resume"], ["完成", "done"],
  ["确认", "confirm", "确定", "ok"],
]

func recognize(_ image: CGImage, fast: Bool = false) throws -> [VisibleLabel] {
  let request = VNRecognizeTextRequest()
  request.recognitionLanguages = fast ? ["en-US"] : ["zh-Hans", "en-US"]
  request.recognitionLevel = fast ? .fast : .accurate
  if !fast { request.customWords = labelPairs.flatMap { $0 } }
  try VNImageRequestHandler(cgImage: image).perform([request])
  return (request.results ?? []).compactMap { item in
    guard let word = item.topCandidates(1).first, word.confidence >= 0.35 else { return nil }
    return VisibleLabel(text: word.string, box: item.boundingBox, confidence: word.confidence)
  }
}

func matchLabel(_ labels: [VisibleLabel], question: String) -> Reply {
  let q = normalized(question)
  let requested = labelPairs.filter { group in group.contains { q.contains($0) } }
  var best = 0
  var matches: [VisibleLabel] = []
  for label in labels {
    let name = normalized(label.text)
    guard name.count >= 2 && name.count <= 60 else { continue }
    let score: Int
    if q == name {
      score = 500
    } else if q.contains(name) {
      score = 300 + name.count
    } else if requested.contains(where: { $0.contains(name) }) {
      score = 250
    } else if q.count >= 2 && name.contains(q) {
      score = 100
    } else {
      continue
    }
    if score > best {
      best = score
      matches.removeAll()
    }
    if score == best { matches.append(label) }
  }
  guard !matches.isEmpty else { return Reply(answer: "没找到，请输入按钮原文或开启视觉模型。") }
  if matches.count > 1 {
    if q.contains("左") {
      matches = matches.filter { $0.x < 480 }
    } else if q.contains("右") {
      matches = matches.filter { $0.x > 520 }
    }
    if q.contains("上面") || q.contains("上方") {
      matches = matches.filter { $0.y < 480 }
    } else if q.contains("下面") || q.contains("下方") {
      matches = matches.filter { $0.y > 520 }
    }
  }
  guard matches.count == 1, let match = matches.first else {
    return Reply(answer: "有多个匹配项，请加上左边、右边、上方或下方。")
  }
  return Reply(answer: "请看标记处的「" + match.text + "」。", x: match.x, y: match.y, label: match.text)
}

func refine(_ model: Reply, labels: [VisibleLabel]) -> Reply {
  guard let x = model.x, let y = model.y, let label = model.label, !label.isEmpty else {
    return model
  }
  let match = matchLabel(labels, question: label)
  guard let mx = match.x, let my = match.y, abs(mx - x) <= 65, abs(my - y) <= 45 else {
    return model
  }
  return Reply(answer: model.answer, x: mx, y: my, label: match.label)
}

@MainActor
final class ModelTurn {
  private let process = Process()
  func cancel() {
    if process.isRunning { process.terminate() }
  }
  func ask(_ image: CGImage, question: String, previous: String) async throws -> Reply {
    let bitmap = NSBitmapImageRep(cgImage: image)
    guard let jpeg = bitmap.representation(using: .jpeg, properties: [.compressionFactor: 0.80]),
      jpeg.count <= 288 * 1024
    else { throw GuideError.tooLarge }
    guard let python = ProcessInfo.processInfo.environment["OVA_GUIDE_PYTHON"] else {
      throw GuideError.model
    }
    let input = Pipe()
    let output = Pipe()
    process.executableURL = URL(fileURLWithPath: python)
    process.arguments = ["-I", "-m", "open_voice_agent.desktop_guide"]
    process.standardInput = input
    process.standardOutput = output
    let bytes = try JSONEncoder().encode([
      "image": jpeg.base64EncodedString(), "question": question, "previous": previous,
    ])
    try process.run()
    defer { cancel() }
    return try await Task.detached {
      try input.fileHandleForWriting.write(contentsOf: bytes)
      try input.fileHandleForWriting.close()
      let data = try output.fileHandleForReading.readToEnd() ?? Data()
      guard let reply = try? JSONDecoder().decode(Reply.self, from: data) else {
        throw GuideError.model
      }
      return reply
    }.value
  }
}

func normalized(_ value: String) -> String {
  value.lowercased().filter { $0.isLetter || $0.isNumber }
}

// Vision can block inside perform even after cancellation. Bound both caller wait
// and the number of outstanding native requests, and never reuse a late result.
private let recognitionSlot = DispatchSemaphore(value: 1)
private let fastSlot = DispatchSemaphore(value: 1)
private func claimRecognitionSlot(_ slot: DispatchSemaphore) -> Bool {
  slot.wait(timeout: .now()) == .success
}
func windowLabels(
  _ image: CGImage, question: String = "", hintsOnly: Bool = false, timeout: Double = 2.5
) async throws
  -> [VisibleLabel]
{
  // Gather a lightweight Latin pass before Vision can stall on cold model
  // compilation. These boxes are hints only, never button identities.
  let started = ProcessInfo.processInfo.systemUptime
  let latin =
    (try? await boundedLabels(image, timeout: min(0.55, timeout * 0.4), slot: fastSlot) {
      try recognize($0, fast: true)
    }) ?? []
  try Task.checkCancellation()
  let key = normalized(question)
  if hintsOnly
    && latin.contains(where: { item in
      labelPairs.contains(where: { $0.contains(normalized(item.text)) })
    })
  {
    return latin
  }
  if !key.isEmpty, !latin.isEmpty {
    let group = SpokenIntent.labelGroup(question)
    if key.allSatisfy({ $0.isASCII })
      || latin.contains(where: { group?.contains(normalized($0.text)) == true })
    {
      return latin
    }
  }
  do {
    return try await boundedLabels(
      image, timeout: max(0.01, timeout - (ProcessInfo.processInfo.systemUptime - started)),
      slot: recognitionSlot)
  } catch {
    try Task.checkCancellation()
    guard !latin.isEmpty else { throw error }
    return latin
  }
}
func boundedLabels(
  _ image: CGImage, timeout: Double = 2.5, slot: DispatchSemaphore = DispatchSemaphore(value: 1),
  run: @escaping @Sendable (CGImage) throws -> [VisibleLabel] = { try recognize($0) }
)
  async throws -> [VisibleLabel]
{
  let (results, pipe) = AsyncThrowingStream<[VisibleLabel], Error>.makeStream()
  let process = ProcessInfo.processInfo
  let activity = process.beginActivity(
    options: [.userInitiatedAllowingIdleSystemSleep], reason: "Recognize the requested window")
  defer { process.endActivity(activity) }
  try Task.checkCancellation()
  let deadline = ProcessInfo.processInfo.systemUptime + timeout
  let waitUntil = min(deadline, ProcessInfo.processInfo.systemUptime + 0.6)
  while !claimRecognitionSlot(slot) {
    guard ProcessInfo.processInfo.systemUptime < waitUntil else {
      throw ActionFailure("识字仍在忙，请稍后再试，或直接说要点的按钮。")
    }
    try await Task.sleep(for: .milliseconds(20))
  }
  DispatchQueue.global(qos: .userInitiated).async {
    defer { slot.signal() }
    do {
      pipe.yield(try run(image))
      pipe.finish()
    } catch { pipe.finish(throwing: error) }
  }
  DispatchQueue.global().asyncAfter(
    deadline: .now() + max(0, deadline - ProcessInfo.processInfo.systemUptime)
  ) {
    pipe.finish(throwing: ActionFailure("窗口识字超时，没有点击。请直接说要点的按钮。"))
  }
  for try await labels in results {
    try Task.checkCancellation()
    return labels
  }
  throw CancellationError()
}

func overviewReply(_ labels: [VisibleLabel]) -> Reply {
  let names = Set(labels.filter { $0.confidence >= 0.8 }.map { normalized($0.text) })
  let found = labelPairs.filter { group in group.contains(where: names.contains) }.map { $0[0] }
  let detail =
    found.isEmpty
    ? "没认出常用按钮，可以开启视觉模型了解页面内容。" : "识别到" + found.prefix(6).joined(separator: "、") + "等文字。"
  return Reply(answer: "我只能看当前绑定的窗口。" + detail)
}
