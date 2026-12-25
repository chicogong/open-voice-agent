import AVFoundation
import Foundation

struct AudioEvent: Codable {
  let type: String
  var text: String?
  var at: Int?
}

enum DuplexError: LocalizedError {
  case microphone, route, runtime
  var errorDescription: String? {
    switch self {
    case .microphone: return "请在系统设置 → 隐私与安全性 → 麦克风中允许小O。"
    case .route: return "音频设备不可用，请检查麦克风和输出设备后重试。"
    case .runtime: return "本地语音服务没有启动，请检查桌面运行环境。"
    }
  }
}

// One process per listening session. The audio tap never waits for inference or pipe IO.
final class AudioPipe: @unchecked Sendable {
  private let process = Process()
  private let writer = DispatchQueue(label: "org.openvoiceagent.audio.write")
  private let available = DispatchSemaphore(value: 0)
  func enableCapture() { for _ in 0..<12 { available.signal() } }
  private var stimulus = Data()
  func substitute(_ bytes: Data) { writer.async { [self] in stimulus = bytes } }
  // All reference state lives on writer. The queued PCM is 24 kHz mono.
  private var reference = ArraySlice<Int16>()
  private var phase = 0
  private var paused = false
  private var pairedRate = 0

  func schedule(_ pcm: AVAudioPCMBuffer) {
    guard pairedRate > 0, let samples = pcm.floatChannelData?[0] else { return }
    let copy = (0..<Int(pcm.frameLength)).map { Int16(max(-1, min(1, samples[$0])) * 32767) }
    writer.async { [self] in
      if reference.count + copy.count <= 24000 * 120 { reference.append(contentsOf: copy) }
    }
  }

  func pauseReference(_ value: Bool) { writer.async { [self] in paused = value } }
  func clearReference() {
    writer.async { [self] in
      reference = []
      phase = 0
      paused = false
    }
  }

  private func paired(_ data: Data) -> Data {
    guard pairedRate > 0 else { return data }
    var result = Data(count: data.count * 2)
    result.withUnsafeMutableBytes { dest in
      data.withUnsafeBytes { src in
        let out = dest.bindMemory(to: Int16.self)
        let mic = src.bindMemory(to: Int16.self)
        for i in mic.indices {
          out[2 * i] = mic[i]
          guard !paused, let sample = reference.first else { continue }
          out[2 * i + 1] = sample
          phase += 24000
          while phase >= pairedRate && !reference.isEmpty {
            reference.removeFirst()
            phase -= pairedRate
          }
        }
      }
    }
    return result
  }
  private let input = Pipe()
  private let output = Pipe()

  func start(
    python: String, models: String, rate: Int, softwareEcho: Bool, remote: Bool,
    receive: @escaping @Sendable (AudioEvent) -> Void
  ) throws {
    process.executableURL = URL(fileURLWithPath: python)
    process.arguments = ["-I", "-u", "-m", "open_voice_agent.desktop_audio", models, String(rate)]
    if remote { process.arguments?.append("--remote-asr") }
    if softwareEcho {
      pairedRate = rate
      process.arguments?.append("--paired")
    }
    process.standardInput = input
    process.standardOutput = output
    try process.run()
    let handle = output.fileHandleForReading
    DispatchQueue.global(qos: .userInitiated).async {
      var pending = Data()
      while true {
        let part = handle.availableData
        if part.isEmpty { break }
        pending.append(part)
        while let end = pending.firstIndex(of: 10) {
          let row = pending[..<end]
          if let event = try? JSONDecoder().decode(AudioEvent.self, from: row) { receive(event) }
          pending.removeSubrange(...end)
        }
        if pending.count > 65536 { break }
      }
      receive(AudioEvent(type: "closed"))
    }
  }

  func send(_ data: Data) {
    guard available.wait(timeout: .now()) == .success else { return }
    writer.async { [self] in
      defer { available.signal() }
      var packet = data
      if !stimulus.isEmpty {
        let count = min(data.count, stimulus.count)
        packet.replaceSubrange(0..<count, with: stimulus.prefix(count))
        stimulus.removeFirst(count)
      }
      try? input.fileHandleForWriting.write(contentsOf: paired(packet))
    }
  }

  func close() {
    if process.isRunning { process.terminate() }
    writer.async { [self] in try? input.fileHandleForWriting.close() }
  }
}

@MainActor
final class Duplex {
  var playbackChanged: (() -> Void)?
  var firstPCM: (() -> Void)?
  var remote = false
  private var cloudTask: Task<Void, Never>?
  private var standalone: AVAudioEngine?
  private var pipe: AudioPipe?
  private var engine: AVAudioEngine?
  private var player: AVAudioPlayerNode?
  private var synth: AVSpeechSynthesizer?
  private var outputID = 0
  private var session = 0
  private var routeObserver: NSObjectProtocol?
  private var outputTapped = false
  private(set) var audibleBuffers = 0
  private(set) var lastAudioNs: UInt64 = 0
  private var sink: AVAudioSinkNode?
  private var watchdog: Task<Void, Never>?
  private(set) var ready = false
  private(set) var echoControl = false
  var echoStatus: String { echoControl ? "系统消回声" : "软件抑回声" }
  private(set) var rendered = false
  private var lastSpeechEnd = Date.distantPast
  var inPlaybackTail: Bool { Date().timeIntervalSince(lastSpeechEnd) < 0.55 }
  private(set) var speaking = false {
    didSet {
      if oldValue && !speaking { lastSpeechEnd = Date() }
      if oldValue != speaking { playbackChanged?() }
    }
  }
  private(set) var packets = 0
  private(set) var peak: Float = 0
  var active: Bool { pipe != nil }
  var receive: ((AudioEvent) -> Void)?
  static var configured: Bool {
    let env = ProcessInfo.processInfo.environment
    return env["OVA_GUIDE_PYTHON"] != nil && env["OVA_GUIDE_AUDIO"] != nil
  }

  private struct UnsupportedVoiceRoute: Error {}
  func start(replayRate: Int? = nil) async throws {
    do {
      // A failed VoiceProcessingIO initialization can leave the next sink without input.
      let runtime = ProcessInfo.processInfo.environment["OVA_GUIDE_PYTHON"] ?? ""
      let dsp = URL(fileURLWithPath: runtime).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("lib/libspeexdsp.1.dylib")
      let software =
        FileManager.default.isReadableFile(atPath: dsp.path)
        && ProcessInfo.processInfo.environment["OVA_SYSTEM_AEC"] != "1"
      try await configure(replayRate: replayRate, useAEC: !software)
    } catch is UnsupportedVoiceRoute {
      // Release the failed voice IO unit before creating a second graph.
      stop()
      let token = session
      try await Task.sleep(for: .milliseconds(180))
      guard session == token else { throw CancellationError() }
      try await configure(replayRate: nil, useAEC: false)
    }
  }

  private func configure(replayRate: Int?, useAEC: Bool) async throws {
    stop()
    let token = session
    guard let python = ProcessInfo.processInfo.environment["OVA_GUIDE_PYTHON"],
      let models = ProcessInfo.processInfo.environment["OVA_GUIDE_AUDIO"]
    else { throw DuplexError.runtime }
    let input = AudioPipe()
    pipe = input
    packets = 0
    peak = 0
    var rate = replayRate ?? 0
    if replayRate == nil {
      guard await AVCaptureDevice.requestAccess(for: .audio) else { throw DuplexError.microphone }
      guard token == session else { throw CancellationError() }
      let graph = AVAudioEngine()
      engine = graph
      let node = graph.inputNode
      _ = graph.outputNode
      if useAEC {
        do { try node.setVoiceProcessingEnabled(true) } catch {
          throw UnsupportedVoiceRoute()
        }
      }
      echoControl = node.isVoiceProcessingEnabled
      let format = node.outputFormat(forBus: 0)
      if CommandLine.arguments.contains("--audio-check") { print("Input:", format) }
      guard format.channelCount > 0, format.sampleRate > 0,
        format.commonFormat == .pcmFormatFloat32,
        !format.isInterleaved
      else { throw DuplexError.route }
      rate = Int(format.sampleRate)
      let out = AVAudioPlayerNode()
      graph.attach(out)
      graph.connect(
        out, to: graph.mainMixerNode,
        format: AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1))
      player = out
      if CommandLine.arguments.contains("--audio-check") {
        let mixer = graph.mainMixerNode
        mixer.installTap(onBus: 0, bufferSize: 512, format: nil) { [weak self] frame, _ in
          guard let channel = frame.floatChannelData?[0],
            (0..<Int(frame.frameLength)).contains(where: { abs(channel[$0]) > 0.0005 })
          else { return }
          let now = DispatchTime.now().uptimeNanoseconds
          Task { @MainActor [weak self] in
            guard let self, self.session == token else { return }
            self.audibleBuffers += 1
            self.lastAudioNs = now
          }
        }
        outputTapped = true
      }
      // A sink follows the device IO quantum. A tap may batch ~100 ms despite bufferSize.
      let diagnostic = CommandLine.arguments.contains("--audio-check")
      let capture = AVAudioSinkNode { [weak self] _, count, buffers in
        guard let raw = buffers.pointee.mBuffers.mData else { return 0 }
        let channel = raw.assumingMemoryBound(to: Float.self)
        var bytes = Data(count: Int(count) * 2)
        var level: Float = 0
        bytes.withUnsafeMutableBytes { mem in
          let pcm = mem.bindMemory(to: Int16.self)
          for i in pcm.indices {
            let value = min(1, max(-1, channel[i]))
            level = max(level, abs(value))
            pcm[i] = Int16(value * 32767)
          }
        }
        input.send(bytes)
        if diagnostic {
          Task { @MainActor [weak self, level] in
            guard let self, self.session == token else { return }
            self.packets += 1
            self.peak = max(self.peak, level)
          }
        }
        return 0
      }
      sink = capture
      graph.attach(capture)
      graph.connect(node, to: capture, format: nil)
      // Resolve unsupported voice-processing routes before paying for model startup.
      // The sink discards frames until the worker is ready.
      do { if useAEC { try graph.start() } } catch {
        if CommandLine.arguments.contains("--audio-check") { print("startError", error) }
        throw UnsupportedVoiceRoute()
      }
    }
    try input.start(
      python: python, models: models, rate: rate, softwareEcho: replayRate == nil && !echoControl,
      remote: remote
    ) { [weak self] event in
      DispatchQueue.main.async {
        guard let self, self.session == token else { return }
        if event.type == "ready" {
          if let graph = self.engine {
            do { if !graph.isRunning { try graph.start() } } catch {
              self.receive?(AudioEvent(type: "route"))
              return
            }
            self.routeObserver = NotificationCenter.default.addObserver(
              forName: .AVAudioEngineConfigurationChange, object: graph, queue: .main
            ) { [weak self] _ in
              Task { @MainActor in
                guard let self, self.session == token else { return }
                self.receive?(AudioEvent(type: "route"))
              }
            }
          }
          self.pipe?.enableCapture()
          self.ready = true
          self.watchdog?.cancel()
        }
        self.receive?(event)
      }
    }
    watchdog = Task { [weak self] in
      do { try await Task.sleep(for: .seconds(15)) } catch { return }
      if self?.session == token { self?.receive?(AudioEvent(type: "closed")) }
    }
  }

  private func play(_ player: AVAudioPlayerNode) {
    guard (engine ?? standalone)?.isRunning == true, player.lastRenderTime != nil else {
      receive?(AudioEvent(type: "route"))
      return
    }
    if #available(macOS 27.0, *) {
      do { try player.playAudio() } catch { receive?(AudioEvent(type: "route")) }
    } else {
      player.play()
    }
  }

  private(set) var held = false
  func hold(_ enabled: Bool) {
    guard let player, speaking, enabled != held else { return }
    held = enabled
    pipe?.pauseReference(enabled)
    if enabled { player.pause() } else if rendered { play(player) }
  }

  var playingFrames: Int64 {
    guard let player, player.isPlaying, let time = player.lastRenderTime else { return 0 }
    return player.playerTime(forNodeTime: time)?.sampleTime ?? 0
  }
  func substituteFixture(_ bytes: Data) { pipe?.substitute(bytes) }
  func inject(_ pcm: Data) { pipe?.send(pcm) }

  func say(_ text: String) {
    silence()
    guard let player, ready else { return }
    let key = outputID
    let speech = AVSpeechSynthesizer()
    synth = speech
    speaking = true
    rendered = false
    let utterance = AVSpeechUtterance(string: text)
    utterance.voice = AVSpeechSynthesisVoice(language: "zh-CN")
    // Play through the same voice-processing graph as the microphone for echo cancellation.
    speech.write(utterance) { [weak self] buffer in
      guard let pcm = buffer as? AVAudioPCMBuffer else { return }
      DispatchQueue.main.async {
        guard let self, self.outputID == key else { return }
        if pcm.frameLength == 0 {
          guard self.rendered else {
            self.speaking = false
            self.synth = nil
            return
          }
          let tail = AVAudioPCMBuffer(pcmFormat: player.outputFormat(forBus: 0), frameCapacity: 1)!
          tail.frameLength = 1
          tail.floatChannelData?[0][0] = 0
          player.scheduleBuffer(tail, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor [weak self] in
              guard let self, self.outputID == key else { return }
              self.speaking = false
              self.synth = nil
            }
          }
          return
        }
        let fmt = player.outputFormat(forBus: 0)
        let capacity =
          AVAudioFrameCount(ceil(Double(pcm.frameLength) * fmt.sampleRate / pcm.format.sampleRate))
          + 64
        guard let converter = AVAudioConverter(from: pcm.format, to: fmt),
          let out = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: capacity)
        else { return }
        converter.primeMethod = .none
        var supplied = false
        let status = converter.convert(to: out, error: nil) { _, flag in
          if supplied {
            flag.pointee = .endOfStream
            return nil
          }
          supplied = true
          flag.pointee = .haveData
          return pcm
        }
        guard status != .error, out.frameLength > 0 else { return }
        self.pipe?.schedule(out)
        player.scheduleBuffer(out)
        if !self.held && !player.isPlaying { self.play(player) }
        if !self.rendered { self.firstPCM?() }
        self.rendered = true
      }
    }
  }

  func sayCloud(_ text: String, failed: @escaping () -> Void) {
    sayCloud(
      AsyncStream { pipe in
        pipe.yield(text)
        pipe.finish()
      }, prepared: CosyAudio.prepared(text), failed: failed)
  }
  func sayCloud(
    _ input: AsyncStream<String>, prepared: Data? = nil, connection: CosyConnection? = nil,
    failed: @escaping () -> Void
  ) {
    silence()
    let key = outputID
    let node: AVAudioPlayerNode
    if let player, ready {
      node = player
    } else {
      let g = AVAudioEngine()
      node = AVAudioPlayerNode()
      g.attach(node)
      g.connect(
        node, to: g.mainMixerNode,
        format: AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1))
      do { try g.start() } catch {
        failed()
        return
      }
      standalone = g
    }
    speaking = true
    rendered = false
    cloudTask = Task { [weak self] in
      do {
        let tempo = try SpeechTempo(rate: SpeechTempo.speed)
        let enqueue: @MainActor (Data) -> Void = { [weak self] data in
          guard !data.isEmpty else { return }
          guard let self, self.outputID == key, !Task.isCancelled else { return }
          let count = data.count / 2
          guard
            let pcm = AVAudioPCMBuffer(
              pcmFormat: node.outputFormat(forBus: 0), frameCapacity: AVAudioFrameCount(count)),
            let channel = pcm.floatChannelData?[0]
          else { return }
          pcm.frameLength = AVAudioFrameCount(count)
          data.withUnsafeBytes { raw in
            for i in 0..<count {
              channel[i] = Float(raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)) / 32768
            }
          }
          self.pipe?.schedule(pcm)
          node.scheduleBuffer(pcm)
          if !self.held && !node.isPlaying { self.play(node) }
          if !self.rendered { self.firstPCM?() }
          self.rendered = true
        }
        var conversionFailed = false
        var pauses = SpeechPauses()
        let clean = CosyAudio.voice == "zh_ref_studio_vivian"
        try await CosyAudio.stream(input, prepared: prepared, connection: connection) { data in
          do {
            let frames = clean ? pauses.process(data) : data
            if !frames.isEmpty { enqueue(try tempo.process(frames)) }
          } catch { conversionFailed = true }
        }
        guard !conversionFailed else { throw DuplexError.runtime }
        enqueue(try tempo.process(pauses.process(Data(), end: true), end: true))
        guard let self, self.outputID == key, !Task.isCancelled else { return }
        let tail = AVAudioPCMBuffer(pcmFormat: node.outputFormat(forBus: 0), frameCapacity: 1)!
        tail.frameLength = 1
        tail.floatChannelData?[0][0] = 0
        node.scheduleBuffer(tail, completionCallbackType: .dataPlayedBack) { [weak self] _ in
          Task { @MainActor in
            guard let self, self.outputID == key else { return }
            self.speaking = false
            self.standalone?.stop()
            self.standalone = nil
          }
        }
      } catch {
        guard let self, self.outputID == key, !Task.isCancelled else { return }
        self.silence()
        failed()
      }
    }
  }

  func silence() {
    cloudTask?.cancel()
    cloudTask = nil
    standalone?.stop()
    standalone = nil
    outputID += 1
    pipe?.clearReference()
    player?.stop()
    held = false
    synth?.stopSpeaking(at: .immediate)
    synth = nil
    speaking = false
  }

  func stop() {
    session += 1
    watchdog?.cancel()
    if let routeObserver { NotificationCenter.default.removeObserver(routeObserver) }
    routeObserver = nil
    silence()
    if let graph = engine {
      graph.stop()
      if outputTapped {
        graph.mainMixerNode.removeTap(onBus: 0)
        outputTapped = false
      }
      if let sink { graph.detach(sink) }
      sink = nil
    }
    player = nil
    engine = nil
    pipe?.close()
    pipe = nil
    lastSpeechEnd = .distantPast
    ready = false
    echoControl = false
  }
}
