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

func readLabel(_ image: CGImage, question: String) throws -> Reply {
  let request = VNRecognizeTextRequest()
  request.recognitionLanguages = ["zh-Hans", "en-US"]
  request.recognitionLevel = .accurate
  try VNImageRequestHandler(cgImage: image).perform([request])
  func clean(_ text: String) -> String {
    text.lowercased().filter { $0.isLetter || $0.isNumber }
  }
  let q = clean(question)
  let results = (request.results ?? []).compactMap { item -> (String, CGRect)? in
    guard let label = item.topCandidates(1).first?.string else { return nil }
    let name = clean(label)
    guard name.count >= 2 && (q.contains(name) || (q.count >= 2 && name.contains(q))) else {
      return nil
    }
    return (label, item.boundingBox)
  }.sorted { $0.0.count > $1.0.count }
  guard let (label, box) = results.first else {
    return Reply(answer: "没找到，请输入窗口中的按钮原文。")
  }
  if results.count > 1 && results[1].0.count == label.count {
    return Reply(answer: "有多个匹配项，请换一个更明确的名称。")
  }
  return Reply(
    answer: "请看标记处的「" + label + "」。", x: Int(box.midX * 1000),
    y: Int((1 - box.midY) * 1000), label: label)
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
    process.arguments = ["-m", "open_voice_agent.desktop_guide"]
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
