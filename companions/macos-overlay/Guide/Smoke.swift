import AVFoundation
import AppKit
import ScreenCaptureKit

// Real capture of a single self-owned window. No microphone or unrelated screen content.
extension Guide {
  func runSmoke() async {
    let fixture = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: 660, height: 360),
      styleMask: [.borderless], backing: .buffered, defer: false)
    fixture.backgroundColor = .white
    fixture.level = .floating
    fixture.center()
    let control = NSRect(x: 420, y: 96, width: 180, height: 62)
    for (label, rect) in [
      ("Export", control), ("Settings", NSRect(x: 60, y: 230, width: 180, height: 62)),
    ] {
      let field = NSTextField(labelWithString: label)
      field.font = .systemFont(ofSize: 30, weight: .semibold)
      field.alignment = .center
      field.backgroundColor = .systemBlue
      field.drawsBackground = true
      field.textColor = .white
      field.frame = rect
      fixture.contentView?.addSubview(field)
    }
    fixture.ignoresMouseEvents = true
    fixture.orderFrontRegardless()
    panel.ignoresMouseEvents = true
    input.isEditable = false
    do {
      try await Task.sleep(for: .milliseconds(350))
      guard #available(macOS 14.4, *) else { throw GuideError.changed }
      let list = try await SCShareableContent.currentProcess
      guard let window = list.windows.first(where: { Int($0.windowID) == fixture.windowNumber })
      else {
        throw GuideError.changed
      }
      target = window
      select.title = "Xiao O · Test"
      let scope = Target(window)
      let start = Date()
      let answer = try await locate(window, question: "Export")
      try check(answer, control)
      print(
        "PASS ScreenCaptureKit → Vision → click-through ring",
        Int(Date().timeIntervalSince(start) * 1000), "ms")
      message.stringValue = answer.answer
      if let path = env["OVA_GUIDE_SMOKE_PANEL"] {
        // Render only our panel for layout inspection.
        panel.orderFrontRegardless()
        defer { panel.orderOut(nil) }
        if let view = panel.contentView,
          let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds)
        {
          view.cacheDisplay(in: view.bounds, to: bitmap)
          try bitmap.representation(using: .png, properties: [:])?.write(
            to: URL(fileURLWithPath: path))
        }
      }
      stop()
      guard marker == nil, previous.isEmpty else { throw GuideError.changed }
      input.stringValue = "Export"
      submit()
      let pending = job
      stop()
      await pending?.value
      guard marker == nil, previous.isEmpty else { throw GuideError.changed }
      print("PASS stop clears ring and cancelled turn cannot repaint")
      var before = [UInt8](repeating: 100, count: 6144)
      let after = before
      before[32 * 96 + 48] = 0
      guard !stable(before, after, Reply(answer: "", x: 500, y: 500)) else {
        throw GuideError.changed
      }
      let absent = try await locate(window, question: "Missing")
      guard absent.x == nil, marker == nil else { throw GuideError.changed }
      print("PASS missing label and changed target pixels")
      if CommandLine.arguments.contains("--long") {
        try await Task.sleep(for: .seconds(31))
        input.stringValue = "Export"
        submit()
        await job?.value
        guard previous.contains("Export"), marker?.isVisible == true else {
          throw GuideError.changed
        }
        print("PASS 31-second idle refresh through submit")
        stop()
      }
      try await testSpeech()
      if model.isEnabled {
        model.state = .on
        let start = Date()
        input.stringValue = "请帮我找到导出按钮"
        submit()
        await job?.value
        try checkMarker(control, in: fixture)
        guard previous.hasPrefix("请帮我找到导出按钮") else { throw GuideError.changed }
        print(
          "PASS AgentSession → VLM → click-through ring",
          Int(Date().timeIntervalSince(start) * 1000), "ms")
        if CommandLine.arguments.contains("--long") {
          input.stringValue = "那设置呢？"
          submit()
          await job?.value
          try checkMarker(NSRect(x: 60, y: 230, width: 180, height: 62), in: fixture)
          print("PASS Chinese follow-up → Settings")
        }
        stop()
        input.stringValue = "Export"
        submit()
        let pending = job
        for _ in 0..<100 {
          if worker != nil { break }
          try await Task.sleep(for: .milliseconds(20))
        }
        guard worker != nil else { throw GuideError.model }
        try await Task.sleep(for: .milliseconds(100))
        stop()
        await pending?.value
        guard marker == nil, previous.isEmpty else { throw GuideError.changed }
        print("PASS active VLM cancellation")
      }
      model.state = .off
      _ = try await locate(window, question: "Export")
      fixture.setFrameOrigin(NSPoint(x: fixture.frame.minX + 24, y: fixture.frame.minY))
      try await Task.sleep(for: .milliseconds(450))
      guard !scope.isVisible(), marker == nil else { throw GuideError.changed }
      print("PASS window movement invalidates target")
      exit(0)
    } catch {
      print("FAIL desktop smoke:", error.localizedDescription)
      exit(1)
    }
  }

  func testSpeech() async throws {
    let synth = AVSpeechSynthesizer()
    let line = AVSpeechUtterance(string: "请看标记处的导出按钮。")
    line.voice = AVSpeechSynthesisVoice(language: "zh-CN")
    let frames = AsyncStream<Int> { continuation in
      synth.write(line) { buffer in
        if let pcm = buffer as? AVAudioPCMBuffer, pcm.frameLength > 0 {
          continuation.yield(Int(pcm.frameLength))
        } else {
          continuation.finish()
        }
      }
    }
    var count = 0
    for await n in frames { count += n }
    guard count > 0 else { throw GuideError.speech }
    print("PASS Chinese speech synthesis (PCM frames)", count)
  }

  func checkMarker(_ bounds: CGRect, in fixture: NSWindow) throws {
    guard let marker, marker.isVisible, marker.ignoresMouseEvents,
      let item = (marker.contentView as? OverlayCanvasView)?.items.first
    else { throw GuideError.changed }
    let screenPoint = CGPoint(
      x: marker.frame.minX + item.xNorm * marker.frame.width / 1000,
      y: marker.frame.maxY - item.yNorm * marker.frame.height / 1000)
    guard bounds.contains(fixture.convertPoint(fromScreen: screenPoint)) else {
      throw GuideError.changed
    }
  }

  func check(_ answer: Reply, _ bounds: CGRect) throws {
    guard let x = answer.x, let y = answer.y, let marker, marker.isVisible,
      marker.ignoresMouseEvents,
      bounds.contains(CGPoint(x: Double(x) * 0.66, y: 360 - Double(y) * 0.36))
    else {
      print("Expected center inside target, received", answer)
      throw GuideError.changed
    }
  }
}
