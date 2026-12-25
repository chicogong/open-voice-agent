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
      if let path = env["XIAO_COMMANDS"] {
        sound.state = .off
        try await original[0].activate()
        if env["XIAO_SCREEN_CHECK"] == "1" {
          let start = Date()
          ask("看看这个页面，Items 是多少？只回答数字。")
          await job?.value
          print("Visual answer", message.stringValue, Int(-start.timeIntervalSinceNow * 1000), "ms")
          guard lastScreen != nil, message.stringValue.contains("37") else {
            throw GuideError.model
          }
          ask("那项目名称是什么？")
          await job?.value
          print("Follow-up", message.stringValue)
          guard message.stringValue.lowercased().contains("orchid") else { throw GuideError.model }
          let pictureStart = Date()
          ask("这个页面的大色块是什么颜色？只说颜色。")
          await job?.value
          print("Colour", message.stringValue, Int(-pictureStart.timeIntervalSinceNow * 1000), "ms")
          guard message.stringValue.contains("绿") else { throw ActionFailure("Wrong colour") }
          print("PASS real Chrome visual questions")
          a.local.state = .on
          let goal = "请按这个顺序帮我操作，先点预览，接下来再点下一步"
          guard (try? ActionPlan.parse(goal, count: 3)) == nil, SpokenIntent.requestsPlan(goal)
          else {
            throw ActionFailure("Expected non-literal plan")
          }
          let planStart = Date()
          ask(goal)
          await job?.value
          guard a.steps.count == 2, a.steps.allSatisfy({ $0.slot == 0 }),
            case .click(let first) = a.steps[0].action,
            case .click(let second) = a.steps[1].action,
            ["预览", "preview"].contains(normalized(first)),
            ["下一步", "next"].contains(normalized(second))
          else {
            throw ActionFailure("Model plan mismatch: " + message.stringValue)
          }
          print(
            "PASS local model proposed ordered draft without acting",
            Int(-planStart.timeIntervalSinceNow * 1000), "ms")
          cancelTurn()
          a.local.state = .off
        }
        try await voiceActions(path, windows: windows, originals: original, tag: tag)
        exit(0)
      }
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
        let approve = sheet.subviews.compactMap({ $0 as? NSButton }).first(where: {
          $0.title.hasPrefix("执行")
        })
      else { throw GuideError.changed }
      if let path = env["XIAO_REVIEW_IMAGE"] {
        panel.orderFrontRegardless()
        defer { panel.orderOut(nil) }
        for (view, name) in [(panel.contentView, "panel"), (Optional(sheet), "review")] {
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

extension Guide {
  // Synthetic 48 kHz mono PCM only. Never dispatch an unexpected transcript.
  func voiceActions(_ path: String, windows: [SCWindow], originals: [BoundWindow], tag: String)
    async throws
  {
    var heard = ""
    duplex.remote = false
    duplex.receive = { event in if event.type == "final" { heard = event.text ?? "" } }
    try await duplex.start(replayRate: 48000)
    defer { duplex.stop() }
    for _ in 0..<150 {
      if duplex.ready { break }
      try await Task.sleep(for: .milliseconds(100))
    }
    guard duplex.ready else { throw DuplexError.runtime }
    let commands: [(Int, Int, [Operation])] = [
      (5, 0, [.click("预览"), .click("下一步")]),
      (2, 1, [.insert("今天下午开会")]),
      (3, 2, [.scroll(1)]),
    ]
    for (index, slot, expected) in commands {
      let selected = windows[slot]
      try await originals[slot].activate()
      target = selected
      automation.windows = [selected]
      automation.update()
      let recording = try Data(
        contentsOf: URL(fileURLWithPath: path).appendingPathComponent("in\(index).pcm"))
      heard = ""
      var last = Date()
      for j in stride(from: 0, to: recording.count, by: 3072) {
        let frame = recording.subdata(in: j..<min(recording.count, j + 3072))
        if frame.withUnsafeBytes({ p in p.bindMemory(to: Int16.self).contains { abs(Int($0)) > 650 }
        }) {
          last = Date()
        }
        duplex.inject(frame)
        try await Task.sleep(for: .milliseconds(32))
        if !heard.isEmpty { break }
      }
      guard let plan = try? ActionPlan.parse(heard, count: 1), plan.map(\.action) == expected else {
        throw ActionFailure("Synthetic command mismatch \(index)")
      }
      print("ASR match", index, Int(-last.timeIntervalSinceNow * 1000), "ms")
      ask(heard)
      await job?.value
      guard automation.steps == plan, automation.bound.count == 1,
        automation.bound[0].scope.id == selected.windowID
      else { throw ActionFailure("Unexpected plan") }
      reviewPlan()
      guard
        let button = automation.approval?.subviews.compactMap({ $0 as? NSButton }).first(where: {
          $0.title.hasPrefix("执行")
        })
      else { throw GuideError.changed }
      button.performClick(nil)
      await job?.value
      guard automation.completed.count == expected.count else {
        throw ActionFailure(message.stringValue)
      }
      print(
        "PASS synthetic audio to verified steps", slot, expected.count,
        Int(-last.timeIntervalSinceNow * 1000), "ms")
    }
    guard AXRead.string(originals[0].window, kAXTitleAttribute) == tag + " Passed",
      AXRead.string(originals[2].window, kAXTitleAttribute) != originals[2].title
    else { throw GuideError.changed }
    try await originals[1].activate()
    let area = try await originals[1].find(.insert(""))
    guard AXRead.string(area, kAXValueAttribute) == "今天下午开会" else { throw GuideError.changed }
    print("PASS Chrome, TextEdit and Preview independent readback")
  }
}
