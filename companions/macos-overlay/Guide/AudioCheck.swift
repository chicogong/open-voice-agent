import AVFoundation
import AppKit

extension Guide {
  // Explicit, bounded hardware test. Never forward recognized speech to a model or log it.
  func audioCheck() async {
    let boot = DispatchTime.now().uptimeNanoseconds
    var finals = 0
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
      if event.type == "final" && !(event.text ?? "").isEmpty { finals += 1 }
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
      duplex.say("请现在打断我，说一句帮我找设置。这是小O的连续语音验收，测试结束时会自动关闭麦克风。")
      for _ in 0..<40 {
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
      let ok =
        duplex.audibleBuffers > 0 && rendered && outputAdvanced && duplex.packets > 0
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
