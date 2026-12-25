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
      try testReuse()
      for request in ["你能看到我的屏幕吗", "为什么这个页面打不开", "帮我看看当前窗口", "这个报错怎么解决"] {
        guard AssistantIntent.route(request, selected: false, automation: false) == .screen else {
          throw GuideError.changed
        }
      }
      guard
        AssistantIntent.route("打开谷歌浏览器", selected: false, automation: false)
          == .launch("谷歌浏览器", "com.google.Chrome"),
        AssistantIntent.route("帮我把页面往下滑一点", selected: false, automation: false) == .plan,
        !SpokenIntent.requestsPlan("不要帮我点下一步"),
        !SpokenIntent.requestsPlan("请解释怎么点击预览"),
        (try ActionPlan.parse("帮我先点预览然后点下一步", count: 1)).count == 2,
        (try ActionPlan.parse("输入「先点预览然后点下一步」", count: 1)).first?.action == .insert("先点预览然后点下一步"),
        (try? LocalPlanner.validate(
          [.init(slot: "A", action: "up", argument: "")], request: "帮我往下滑", count: 1)) == nil,
        (try? LocalPlanner.validate(
          [.init(slot: "A", action: "click", argument: "设置")], request: "请按预览", count: 1)) == nil,
        (try? LocalPlanner.validate(
          [.init(slot: "A", action: "insert", argument: "预览")], request: "请按预览", count: 1)) == nil
      else { throw GuideError.changed }
      guard WindowQuestion.followUp("那项目名称是什么？"),
        !WindowQuestion.matches("为什么天空是蓝色的"),
        !SpokenIntent.requestsPlan("请不要点击预览"),
        AssistantIntent.route("输入「看看这个页面有什么」", selected: false, automation: false) == .plan
      else { throw GuideError.changed }
      print("PASS window intent, conversational goal and plan grounding")
      var pauses = SpeechPauses()
      let quiet = Data(count: 1920)
      let speech = Data(repeating: 50, count: 1920)
      for _ in 0..<25 {
        guard pauses.process(quiet).isEmpty else { throw GuideError.speech }
      }
      guard pauses.process(speech) == quiet + quiet + speech,
        pauses.process(speech) == speech,
        AssistantIntent.route("帮我点预", selected: false, automation: false) == .unclearClick,
        AssistantIntent.route("不要看我的屏幕上有什么", selected: false, automation: false) == .rejected,
        SpokenIntent.interruption("停一")
      else { throw GuideError.speech }
      print("PASS bounded Vivian lead, intact speech, incomplete command never clicks")
      guard AssistantIntent.route("你看看我屏幕上有什么", selected: false, automation: false) == .screen,
        AssistantIntent.route("帮我点一下预览按钮", selected: false, automation: false) == .plan,
        try ActionPlan.parse("麻烦你帮我点击一下设置按钮吧", count: 1) == [
          PlannedStep(slot: 0, action: .click("设置"))
        ],
        (try? ActionPlan.parse("别点一下预览按钮", count: 1)) == nil,
        (try? ActionPlan.parse("点击删除按钮", count: 1)) == nil,
        overviewReply([VisibleLabel(text: "Preview", box: .zero)]).answer.contains("预览")
      else { throw GuideError.changed }
      print("PASS screen overview, conversational click and rejection")
      let commands = try ActionPlan.parse("A 点击预览，再点下一步，B 输入「小O，测试」，C 向上滚动", count: 3)
      guard commands.count == 4, commands[2] == PlannedStep(slot: 1, action: .insert("小O，测试"))
      else { throw GuideError.changed }
      for rejected in [
        "点击发送", "C 点下一步", "点击删除", "输入「未结束", "输入", "点击付款",
        Array(repeating: "点预览", count: 13).joined(separator: "，"),
      ] {
        guard (try? ActionPlan.parse(rejected, count: 2)) == nil else { throw GuideError.changed }
      }
      guard SpokenIntent.correction("先找导出，不对，找设置") == "找设置",
        SpokenIntent.acknowledgement("对对"), SpokenIntent.interruption("不对换成设置"),
        SpokenIntent.labelGroup("不要找导出") == nil,
        (try? ActionPlan.parse("不要点击预览", count: 1)) == nil,
        (try? ActionPlan.parse("在A按预览和下一步，去B写上「别点」，去C往下看", count: 3))?.count == 4
      else { throw GuideError.changed }
      print("PASS streaming intent, correction, no-op, protected literal, multi-action grammar")
      print("PASS action grammar, literal text, window and policy limits")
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
      try await Task.sleep(for: .milliseconds(200))
      if let path = env["OVA_ARROW_IMAGE"], let canvas = marker?.contentView as? GuideCanvas,
        let item = canvas.items.first
      {
        let box = CGRect(
          x: item.xNorm * canvas.bounds.width / 1000 - 160,
          y: item.yNorm * canvas.bounds.height / 1000 - 112, width: 320, height: 224)
        if let bitmap = canvas.bitmapImageRepForCachingDisplay(in: box) {
          canvas.cacheDisplay(in: box, to: bitmap)
          try bitmap.representation(using: .png, properties: [:])?.write(
            to: URL(fileURLWithPath: path))
        }
      }
      refreshCompact()
      guard panel.frame.width == 408, marker?.isVisible == true else { throw GuideError.changed }
      if let path = env["OVA_MINI_IMAGE"] {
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
      try await testBilingual(window: window)
      if let path = env["OVA_DUPLEX_FIXTURE"] {
        // First two utterances are the same commands as the text checks below.
        try await duplex.start(replayRate: 48000)
        for _ in 0..<150 {
          if duplex.ready { break }
          try await Task.sleep(for: .milliseconds(100))
        }
        guard duplex.ready else { throw DuplexError.runtime }
        refreshCompact()
        guard mini.listening == true else { throw GuideError.speech }
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var checked = 0
        for i in stride(from: 0, to: data.count, by: 3072) {
          duplex.inject(data.subdata(in: i..<min(i + 3072, data.count)))
          try await Task.sleep(for: .milliseconds(32))
          if checked == 0 && previous.contains("导出") {
            try checkMarker(control, in: fixture)
            checked += 1
          } else if checked == 1 && previous.contains("设置") {
            try checkMarker(NSRect(x: 60, y: 230, width: 180, height: 62), in: fixture)
            checked += 1
          }
        }
        try await Task.sleep(for: .milliseconds(800))
        guard checked == 2, !duplex.active, marker == nil else { throw GuideError.speech }
        refreshCompact()
        guard mini.listening == false else { throw GuideError.speech }
        print("PASS continuous PCM → Silero → X-ASR → 2 native markers → spoken stop")
      }
      if model.isEnabled {
        model.state = .on
        let start = Date()
        input.stringValue = "请帮我找到导出按钮"
        submit()
        await job?.value
        try checkMarker(control, in: fixture)
        guard previous.hasPrefix("请帮我找到导出按钮") else { throw GuideError.changed }
        print(
          "PASS model mode unique label, local=\(worker == nil)",
          Int(Date().timeIntervalSince(start) * 1000), "ms")
        guard worker == nil else { throw GuideError.changed }
        let remoteStart = Date()
        input.stringValue = "画面中将内容导出到外部的控件在哪里？"
        submit()
        await job?.value
        guard worker != nil else { throw GuideError.changed }
        try checkMarker(control, in: fixture)
        print(
          "PASS actual VLM semantic target", Int(Date().timeIntervalSince(remoteStart) * 1000), "ms"
        )
        if CommandLine.arguments.contains("--long") {
          input.stringValue = "那设置呢？"
          submit()
          await job?.value
          try checkMarker(NSRect(x: 60, y: 230, width: 180, height: 62), in: fixture)
          print("PASS Chinese follow-up → Settings")
        }
        stop()
        input.stringValue = "画面中将内容导出到外部的控件在哪里？"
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
      fixture.orderOut(nil)
      practice()
      await job?.value
      guard let practiceWindow, target != nil else { throw GuideError.changed }
      for (q, i) in [("导出在哪里", 2), ("那设置呢", 0), ("预览", 1)] {
        ask(q)
        await job?.value
        try checkMarker(NSRect(x: 40 + i * 200, y: 105, width: 178, height: 52), in: practiceWindow)
      }
      guard offer?.title == "Preview", confirm.isEnabled else { throw GuideError.changed }
      if let path = env["OVA_CLICK_PANEL"] {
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
      confirm.performClick(nil)
      guard message.stringValue.hasPrefix("已点击 Preview"), offer == nil, !confirm.isEnabled else {
        throw GuideError.changed
      }
      ask("预览")
      await job?.value
      panel.orderFrontRegardless()
      ask("确认点击")
      panel.orderOut(nil)
      guard message.stringValue.hasPrefix("已点击 Preview"), offer == nil else {
        throw GuideError.changed
      }
      ask("帮我点一下设置按钮")
      await job?.value
      guard message.stringValue.hasPrefix("已点击 Settings") else { throw GuideError.changed }
      ask("预览")
      await job?.value
      stop()
      guard offer == nil, !confirm.isEnabled else { throw GuideError.changed }
      print("PASS practice manual and command confirm, direct click, stop invalidation")
      practiceWindow.close()
      guard marker == nil, target == nil, !duplex.active else { throw GuideError.changed }
      print("PASS practice window 3/3 and close")
      let testImage = try await snapshot(window)
      let started = Date()
      do {
        _ = try await boundedLabels(testImage, timeout: 0.05) { _ in
          Thread.sleep(forTimeInterval: 0.6)
          return []
        }
        throw GuideError.changed
      } catch let e as ActionFailure {
        guard e.reason.contains("超时"), -started.timeIntervalSinceNow < 0.5 else { throw e }
      }
      print("PASS stalled OCR returns without waiting for worker")
      exit(0)
    } catch {
      print("FAIL desktop smoke:", error.localizedDescription)
      exit(1)
    }
  }

  func testBilingual(window: SCWindow) async throws {
    let labels = try await windowLabels(try await snapshot(window), hintsOnly: true)
    let qs = [
      ("请帮我找到导出按钮", "Export"), ("那设置在哪", "Settings"), ("Export", "Export"),
      ("Settings", "Settings"),
    ]
    for (q, expected) in qs {
      guard matchLabel(labels, question: q).label == expected else { throw GuideError.changed }
    }
    let left = VisibleLabel(text: "Export", box: CGRect(x: 0.1, y: 0.2, width: 0.2, height: 0.1))
    let right = VisibleLabel(text: "Export", box: CGRect(x: 0.7, y: 0.2, width: 0.2, height: 0.1))
    let both = [left, right]
    guard matchLabel(both, question: "导出").x == nil,
      matchLabel(both, question: "右边的导出").x == right.x,
      matchLabel(both, question: "左边的导出").x == left.x,
      refine(Reply(answer: "", x: 799, y: 753, label: "Export"), labels: [right]).x == right.x,
      refine(Reply(answer: "", x: 400, y: 753, label: "Export"), labels: [right]).x == 400
    else { throw GuideError.changed }
    print("PASS bilingual labels, ambiguity, spatial hints, bounded refinement")
    stop()
  }

  func testReuse() throws {
    let stops = [
      "请停止操作", "小O，马上停止！", "别再点了", "取消任务", "stop scrolling",
      "Could you stop the current task please?", "Never mind", "关麦",
    ]
    for text in stops where !StopIntent.matches(text) {
      throw ActionFailure("Missed stop: " + text)
    }
    for text in [
      "输入「停止」", "停止按钮在哪", "点击暂停", "stopwatch", "please stop by the store", "别停止", "帮我写上 stop",
    ] where StopIntent.matches(text) { throw ActionFailure("False stop: " + text) }
    let primary = CGRect(x: 0, y: 0, width: 1600, height: 900)
    let left = CGRect(x: -1280, y: 0, width: 1280, height: 800)
    guard
      PanelGeometry.visibleFrame(
        at: CGPoint(x: -60, y: 800), screens: [(primary, primary), (left, left)]) == left,
      PanelGeometry.visibleFrame(at: .zero, screens: []) == nil
    else { throw GuideError.changed }
    var geometry = PanelAnchor()
    let small = CGSize(width: 352, height: 48)
    let big = CGSize(width: 520, height: 208)
    let dragged = CGRect(origin: CGPoint(x: -1280, y: 100), size: small)
    let expanded = geometry.place(in: left, current: dragged, size: big)
    guard left.contains(expanded),
      geometry.place(in: left, current: expanded, size: small) == dragged,
      primary.contains(geometry.place(in: primary, current: dragged, size: big))
    else { throw GuideError.changed }
    for point in [CGPoint(x: 4, y: 4), CGPoint(x: 1596, y: 896), CGPoint(x: 800, y: 450)] {
      let target = CGRect(x: point.x - 22, y: point.y - 22, width: 44, height: 44)
      let (start, end) = ArrowGeometry.arrowToElement(target, bounds: primary, reach: 72)
      guard primary.contains(start), primary.contains(end), !target.contains(end),
        ArrowGeometry.arrowControl(from: start, to: end) != nil
      else { throw GuideError.changed }
    }
    func captureBar(_ variable: String) throws {
      guard let path = env[variable] else { return }
      panel.orderFrontRegardless()
      defer { panel.orderOut(nil) }
      let view = mini.view
      view.layoutSubtreeIfNeeded()
      guard let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) else {
        throw GuideError.changed
      }
      view.cacheDisplay(in: view.bounds, to: bitmap)
      try bitmap.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: path))
    }
    try captureBar("OVA_IDLE_BAR")
    let original = panel.frame
    guard original.size == CGSize(width: 408, height: 64) else { throw GuideError.changed }
    input.stringValue = "小O draft"
    message.stringValue = String(repeating: "长回答保留在原框中。", count: 25)
    refreshCompact()
    guard panel.frame.height > original.height, panel.frame.maxY == original.maxY,
      panel.contentView === mini.view
    else { throw GuideError.changed }
    message.stringValue = ""
    refreshCompact()
    guard panel.frame == original, input.stringValue == "小O draft" else { throw GuideError.changed }
    input.stringValue = ""
    automation.running = true
    refreshCompact()
    mini.halt.performClick(nil)
    guard !automation.running, !duplex.active else { throw GuideError.changed }
    ask("关闭朗读")
    guard sound.state == .off, handleBarCommand("打开朗读"), sound.state == .on,
      !handleBarCommand("输入「关闭朗读」")
    else { throw GuideError.changed }
    sound.state = .off
    stop()
    refreshCompact()
    automation.toggle.state = .on
    automation.steps = [
      PlannedStep(slot: 0, action: .click("预览")), PlannedStep(slot: 1, action: .insert("小O 练习")),
    ]
    reviewPlan()
    guard panel.frame.height == 298, automation.approval?.superview === mini.view else {
      throw GuideError.changed
    }
    ask("确认执行")
    guard !automation.running, automation.approval != nil else { throw GuideError.changed }
    try captureBar("OVA_REVIEW_BAR")
    ask("取消计划")
    refreshCompact()
    guard automation.approval == nil, automation.steps.isEmpty, panel.frame.height < 150 else {
      throw GuideError.changed
    }
    automation.toggle.state = .off
    stop()
    refreshCompact()
    panel.orderOut(nil)
    print(
      "PASS bilingual stops, two displays, arrow, one bar, draft, inline review, no voice writes")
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
