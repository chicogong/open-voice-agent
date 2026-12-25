import AVFoundation
import AppKit

extension Guide {
  // Explicit, bounded hardware test. Never forward recognized speech to a model or log it.
  func audioCheck() async {
    let boot = DispatchTime.now().uptimeNanoseconds
    var finals = 0
    var targetHeard = false
    let human = CommandLine.arguments.contains("--human")
    let echoOnly = CommandLine.arguments.contains("--echo-only")
    var elapsed: UInt64?
    var failure = false
    var injected: UInt64?
    var onset: UInt64?
    var synthetic = false
    var outputAdvanced = false
    duplex.receive = { [self] event in
      if ["closed", "route", "ready"].contains(event.type) { print(event.type) }
      if event.type == "onset" && duplex.speaking {
        onset = DispatchTime.now().uptimeNanoseconds
        outputAdvanced = outputAdvanced || duplex.playingFrames > 0
      }
      if event.type == "final" && !(event.text ?? "").isEmpty {
        finals += 1
        if normalized(event.text ?? "").contains("设置") { targetHeard = true }
      }
      if ["closed", "route"].contains(event.type) {
        failure = true
        return
      }
      if event.type == "onset" || event.type == "partial" {
        let start = DispatchTime.now().uptimeNanoseconds
        self.audioEvent(event)
        if let onset, !duplex.speaking, elapsed == nil {
          if let injected, onset >= injected {
            print("injectionToVadMs=\((onset-injected)/1_000_000)")
          }
          elapsed = (DispatchTime.now().uptimeNanoseconds - onset) / 1_000_000
          print(
            "playerStopCallUs=\((DispatchTime.now().uptimeNanoseconds - start)/1000) afterVadMs=\(elapsed!) synthetic=\(synthetic)"
          )
        }
      }
    }
    do {
      let replay = ProcessInfo.processInfo.environment["OVA_AUDIO_CHECK_PCM"]
      try await duplex.start(replayRate: replay == nil ? nil : 48000)
      for _ in 0..<150 {
        if duplex.ready || failure { break }
        try await Task.sleep(for: .milliseconds(100))
      }
      guard duplex.ready else { throw DuplexError.route }
      print("readyMs=\((DispatchTime.now().uptimeNanoseconds - boot)/1_000_000)")
      print("READY echoControl=\(duplex.echoControl)")
      fflush(stdout)
      if let replay {
        let data = try Data(contentsOf: URL(fileURLWithPath: replay))
        for i in stride(from: 0, to: data.count, by: 3072) {
          duplex.inject(data.subdata(in: i..<min(i + 3072, data.count)))
          try await Task.sleep(for: .milliseconds(12))
        }
        try await Task.sleep(for: .milliseconds(600))
        print("PCM final count", finals)
        stop()
        exit(finals >= 2 ? 0 : 1)
      }
      try await Task.sleep(for: .milliseconds(400))
      let speech =
        human ? "现在请打断我。我会继续说话，直到听到你的声音，然后自动关麦。" : "这里是小欧的外放测试。我正在为你介绍这个页面，测试完成后会自动关闭麦克风。"
      lastSpoken = speech
      duplex.say(speech)
      for _ in 0..<(human || echoOnly ? 75 : 40) {
        try await Task.sleep(for: .milliseconds(100))
        outputAdvanced = outputAdvanced || duplex.playingFrames > 0
      }
      let rendered = duplex.rendered
      if elapsed == nil, let fixture = env["OVA_INTERRUPT_PCM"], duplex.speaking {
        let data = try Data(contentsOf: URL(fileURLWithPath: fixture))
        synthetic = true
        injected = DispatchTime.now().uptimeNanoseconds
        duplex.substituteFixture(data)
        try await Task.sleep(for: .seconds(2))
      }
      duplex.silence()
      try await Task.sleep(for: .seconds(1))
      if let off = onset {
        print(
          "lastNonSilentMixerBufferAfterVadMs=\(duplex.lastAudioNs > off ? (duplex.lastAudioNs-off)/1_000_000 : 0)"
        )
      }
      print("nonSilentOutputBuffers=\(duplex.audibleBuffers)")
      print("targetHeard=\(targetHeard) onset=\(onset != nil)")
      let ok =
        (!human || (targetHeard && elapsed != nil)) && (!echoOnly || (onset == nil && finals == 0))
        && duplex.audibleBuffers > 0 && rendered && outputAdvanced && duplex.packets > 0
        && duplex.peak > 0 && !failure
        && (env["OVA_INTERRUPT_PCM"] == nil
          || (synthetic && elapsed != nil && finals > 0 && (onset ?? 0) >= (injected ?? 0)))
      print(
        "tapPackets=\(duplex.packets) nonzero=\(duplex.peak > 0) playerScheduled=\(rendered) playerClockAdvanced=\(outputAdvanced) interrupted=\(elapsed != nil) transcripts=\(finals)"
      )
      stop()
      exit(ok ? 0 : 1)
    } catch {
      stop()
      print("FAIL", error.localizedDescription)
      exit(1)
    }
  }
}
