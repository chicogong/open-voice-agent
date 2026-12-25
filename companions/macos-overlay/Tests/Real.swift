import AppKit
import ScreenCaptureKit

extension Guide {
  func runSmoke() async {
    do {
      guard AXIsProcessTrusted(), let tag = env["XIAO_TEST_TAG"], tag.hasPrefix("XiaoO-"),
        tag.count == 12
      else { throw GuideError.changed }
      let all = try await SCShareableContent.excludingDesktopWindows(
        true, onScreenWindowsOnly: false)
      let windows = try [
        ("com.google.Chrome", tag + " Web"), ("com.apple.TextEdit", tag + ".txt"),
        ("com.apple.Preview", tag + ".pdf"),
      ].map { bundle, title -> SCWindow in
        let candidates = all.windows.filter {
          $0.owningApplication?.bundleIdentifier == bundle && $0.title == title
            && $0.windowLayer == 0
        }
        guard candidates.count == 1 else { throw ActionFailure("Missing " + bundle) }
        return candidates[0]
      }
      let a = automation
      a.toggle.state = .on
      modeChanged()
      target = windows[0]
      a.windows = windows
      a.update()
      let original = try windows.map { try BoundWindow($0) }
      if let pcm = env["XIAO_STOP_PCM"] {
        let data = try Data(contentsOf: URL(fileURLWithPath: pcm))
        try await duplex.start(replayRate: 48000)
        for _ in 0..<150 {
          if duplex.ready { break }
          try await Task.sleep(for: .milliseconds(100))
        }
        guard duplex.ready else { throw DuplexError.runtime }
        ask("C 向下滚动，B 输入「不应写入」")
        await job?.value
        guard a.steps.count == 2 else { throw ActionFailure(message.stringValue) }
        runPlan()
        let running = job
        for _ in 0..<300 {
          if !a.completed.isEmpty { break }
          try await Task.sleep(for: .milliseconds(20))
        }
        guard a.completed.count == 1 else { throw ActionFailure(message.stringValue) }
        let start = DispatchTime.now().uptimeNanoseconds
        var delay: UInt64?
        for i in stride(from: 0, to: data.count, by: 3072) {
          duplex.inject(data.subdata(in: i..<min(i + 3072, data.count)))
          try await Task.sleep(for: .milliseconds(32))
          if delay == nil && !a.running {
            delay = (DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
          }
        }
        await running?.value
        try await Task.sleep(for: .milliseconds(450))
        guard let delay, a.completed.count == 1, !duplex.active else {
          throw ActionFailure("Interrupt failed")
        }
        try await original[1].activate()
        let field = try await original[1].find(.insert(""))
        guard AXRead.get(field, kAXValueAttribute) as? String == "" else {
          throw ActionFailure("Late edit")
        }
        print("PASS speech stopped pending write at", delay, "ms. Empty field verified.")
      }
      a.local.state = env["XIAO_AI"] == "1" ? .on : .off
      ask(
        a.local.state == .on
          ? "请在A按预览和下一步，去B写上「小O Test 42」，去C往下看" : "A 点击预览，再点下一步，B 输入「小O Test 42」，C 向下滚动")
      await job?.value
      guard a.steps == (try ActionPlan.parse("A 点击预览，再点下一步，B 输入「小O Test 42」，C 向下滚动", count: 3))
      else { throw ActionFailure(message.stringValue) }
      reviewPlan()
      guard let sheet = a.approval,
        let approve = sheet.contentView?.subviews.compactMap({ $0 as? NSButton }).first(where: {
          $0.title.hasPrefix("执行")
        })
      else { throw GuideError.changed }
      if let path = env["XIAO_REVIEW_IMAGE"] {
        panel.orderFrontRegardless()
        defer { panel.orderOut(nil) }
        for (view, name) in [(panel.contentView, "panel"), (sheet.contentView, "review")] {
          if let view, let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
            view.cacheDisplay(in: view.bounds, to: bitmap)
            try bitmap.representation(using: .png, properties: [:])?.write(
              to: URL(fileURLWithPath: path + "-" + name + ".png"))
          }
        }
      }
      approve.performClick(nil)
      await job?.value
      print(message.stringValue)
      guard a.completed.count == 4,
        AXRead.string(original[0].window, kAXTitleAttribute) == tag + " Passed",
        AXRead.string(original[2].window, kAXTitleAttribute) != original[2].title
      else { throw GuideError.changed }
      print("PASS Chrome order, TextEdit readback, Preview page change")
      try await original[1].activate()
      let area = try await original[1].find(.insert(""))
      guard AXRead.string(area, kAXValueAttribute) == "小O Test 42" else { throw GuideError.changed }
      do {
        _ = try await original[1].execute(.insert("overwrite"))
        throw GuideError.changed
      } catch let failure as ActionFailure {
        guard failure.reason.contains("保留原文"),
          AXRead.string(area, kAXValueAttribute) == "小O Test 42"
        else { throw GuideError.changed }
      }
      print("PASS existing text protected")
      exit(0)
    } catch {
      print("FAIL", error.localizedDescription)
      exit(1)
    }
  }
}
