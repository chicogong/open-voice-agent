import AppKit

enum WakePhrase {
  static func matches(_ text: String) -> Bool {
    ["你好小欧", "你好小哦", "你好小o", "小欧你好", "小o你好", "小欧小欧"].contains(normalized(text))
  }
}

extension Guide {
  // No microphone or desktop actions. One synthetic phrase and one non-personal local chat.
  func streamCheck() async {
    companion.warmChat()
    let links = companion.links
    do {
      guard !WakePhrase.matches("输入你好小欧"), !WakePhrase.matches("你好小欧打开计算器"),
        let path = env["OVA_WAKE_FIXTURE"]
      else { throw GuideError.speech }
      var heard = false
      duplex.receive = { event in
        if event.type == "final", WakePhrase.matches(event.text ?? "") { heard = true }
      }
      try await duplex.start(replayRate: 48000)
      for _ in 0..<100 {
        if duplex.ready { break }
        try await Task.sleep(for: .milliseconds(100))
      }
      guard duplex.ready, !duplex.remote else { throw DuplexError.runtime }
      let sample = try Data(contentsOf: URL(fileURLWithPath: path))
      for i in stride(from: 0, to: sample.count, by: 3072) {
        duplex.inject(sample.subdata(in: i..<min(i + 3072, sample.count)))
        try await Task.sleep(for: .milliseconds(32))
      }
      try await Task.sleep(for: .milliseconds(350))
      guard heard else { throw GuideError.speech }
      panel.orderFrontRegardless()
      mini.close.performClick(nil)
      guard !panel.isVisible, !duplex.active else { throw GuideError.changed }
      print("PASS local wake replay, negative phrases, close stops capture")
      try await links.connect()
      companion.high.state = .on
      duplex.remote = true
      if let path = env["OVA_CONNECTED_IMAGE"] {
        panel.orderFrontRegardless()
        refreshCompact()
        mini.view.layoutSubtreeIfNeeded()
        if let bitmap = mini.view.bitmapImageRepForCachingDisplay(in: mini.view.bounds) {
          mini.view.cacheDisplay(in: mini.view.bounds, to: bitmap)
          try bitmap.representation(using: .png, properties: [:])?.write(
            to: URL(fileURLWithPath: path))
        }
        panel.orderOut(nil)
      }
      if Bundle.main.url(forResource: "voice-done", withExtension: "pcm") != nil
        && CosyAudio.voice == "zh_ref_studio_vivian"
      {
        for (text, id) in CosyAudio.cues {
          let start = Date()
          guard let sample = CosyAudio.prepared(text) else { throw DuplexError.runtime }
          var pauses = SpeechPauses()
          let tempo = try SpeechTempo(rate: SpeechTempo.speed)
          var first: Int?
          try await CosyAudio.stream(AsyncStream { $0.finish() }, prepared: sample) { frame in
            let pcm = pauses.process(frame)
            if let output = try? tempo.process(pcm), !output.isEmpty, first == nil {
              first = Int(-start.timeIntervalSinceNow * 1000)
            }
          }
          guard let first else { throw DuplexError.runtime }
          print("PASS prepared cue", id, first, "ms")
        }
      }
      let (input, pipe) = AsyncStream<String>.makeStream()
      let start = Date()
      var raw = 0
      var fast = 0
      let tempo = try SpeechTempo(rate: 1.25)
      // Opt-in diagnostic export of these fixed synthetic tests only.
      var directSample = Data()
      var chatSample = Data()
      let receiver = Task {
        try await CosyAudio.stream(input) { bytes in
          if raw == 0 { print("firstPCMms", Int(-start.timeIntervalSinceNow * 1000)) }
          directSample.append(bytes)
          raw += bytes.count
          fast += (try? tempo.process(bytes).count) ?? 0
        }
      }
      pipe.yield("你可以直接告诉我，今天想做什么。")
      for _ in 0..<80 {
        if raw > 0 { break }
        try await Task.sleep(for: .milliseconds(50))
      }
      let beforeFinish = raw > 0
      pipe.yield("我会帮你一步一步完成。")
      pipe.finish()
      try await receiver.value
      fast += try tempo.process(Data(), end: true).count
      print("TTS earlyAudio=\(beforeFinish) rawBytes=\(raw) fasterBytes=\(fast)")
      guard beforeFinish, raw > 4800, fast > raw * 7 / 10, fast < raw * 9 / 10 else {
        throw GuideError.model
      }
      let t = Date()
      var count = 0
      let (tokens, text) = AsyncStream<String>.makeStream()
      var bytes = 0
      var cleanBytes = 0
      var pauses = SpeechPauses()
      let playback = try SpeechTempo(rate: SpeechTempo.speed)
      let clean = CosyAudio.voice == "zh_ref_studio_vivian"
      let result = Task {
        try await CosyAudio.stream(tokens) { part in
          if bytes == 0 { print("chatFirstPCMms", Int(-t.timeIntervalSinceNow * 1000)) }
          bytes += part.count
          let ready = clean ? pauses.process(part) : part
          if let data = try? playback.process(ready), !data.isEmpty {
            if cleanBytes == 0 { print("chatPlayableMs", Int(-t.timeIntervalSinceNow * 1000)) }
            chatSample.append(data)
            cleanBytes += data.count
          }
        }
      }
      let reply = try await companion.answer("请用两句话介绍春天，第一句简短一点，总共五十个字。") { token in
        if count == 0 { print("firstTextMs", Int(-t.timeIntervalSinceNow * 1000)) }
        count += 1
        text.yield(token)
      }
      text.finish()
      print(
        "chatTextEndMs", Int(-t.timeIntervalSinceNow * 1000), "chunks", count, "earlyAudio",
        bytes > 0)
      try await result.value
      guard count > 1, !reply.isEmpty, bytes > 4800, cleanBytes > 0 else { throw GuideError.model }
      if let dir = env["XIAOO_SYNTHETIC_PREVIEW"] {
        let folder = URL(fileURLWithPath: dir, isDirectory: true)
        var trim = SpeechPauses()
        let speed = try SpeechTempo(rate: SpeechTempo.speed)
        var cleaned = Data()
        for pos in stride(from: 0, to: directSample.count, by: 1920) {
          let part = directSample.subdata(in: pos..<min(pos + 1920, directSample.count))
          cleaned.append(try speed.process(clean ? trim.process(part) : part))
        }
        cleaned.append(try speed.process(trim.process(Data(), end: true), end: true))
        chatSample.append(try playback.process(pauses.process(Data(), end: true), end: true))
        try cleaned.write(
          to: folder.appendingPathComponent("demo-speech.pcm"), options: .withoutOverwriting)
        try chatSample.write(
          to: folder.appendingPathComponent("demo-answer.pcm"), options: .withoutOverwriting)
      }
      if CommandLine.arguments.contains("--play-sample") {
        var failed = false
        var started = false
        duplex.firstPCM = { started = true }
        duplex.sayCloud("你好，我是小欧。你想让我帮你做什么？") { failed = true }
        for _ in 0..<150 {
          if !duplex.speaking { break }
          try await Task.sleep(for: .milliseconds(100))
        }
        guard started, !failed, !duplex.speaking else { throw DuplexError.route }
        print("PASS cloud playback completed")
      }
      links.close()
      stop()
      print("PASS streaming assistant")
      exit(0)
    } catch {
      links.close()
      stop()
      print("FAIL stream check", error.localizedDescription)
      exit(1)
    }
  }
}
