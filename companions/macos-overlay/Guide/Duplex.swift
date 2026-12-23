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
  private let available = DispatchSemaphore(value: 12)
  private var stimulus = Data()
  func substitute(_ bytes: Data) { writer.async { [self] in stimulus = bytes } }
  private let input = Pipe()
  private let output = Pipe()

  func start(
    python: String, models: String, rate: Int, receive: @escaping @Sendable (AudioEvent) -> Void
  ) throws {
    process.executableURL = URL(fileURLWithPath: python)
    process.arguments = ["-I", "-u", "-m", "open_voice_agent.desktop_audio", models, String(rate)]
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
      if stimulus.isEmpty {
        try? input.fileHandleForWriting.write(contentsOf: data)
      } else {
        let count = min(data.count, stimulus.count)
        try? input.fileHandleForWriting.write(contentsOf: stimulus.prefix(count))
        stimulus.removeFirst(count)
      }
    }
  }

  func close() {
    if process.isRunning { process.terminate() }
    writer.async { [self] in try? input.fileHandleForWriting.close() }
  }
}

@MainActor
final class Duplex {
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
  private var tapped = false
  private var watchdog: Task<Void, Never>?
  private(set) var ready = false
  private(set) var echoControl = false
  private(set) var rendered = false
  private(set) var speaking = false
  private(set) var packets = 0
  private(set) var peak: Float = 0
  var active: Bool { pipe != nil }
  var receive: ((AudioEvent) -> Void)?
  static var configured: Bool {
    let env = ProcessInfo.processInfo.environment
    return env["OVA_GUIDE_PYTHON"] != nil && env["OVA_GUIDE_AUDIO"] != nil
  }

  func start(replayRate: Int? = nil, useAEC: Bool = true) async throws {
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
      if useAEC {
        do { try node.setVoiceProcessingEnabled(true) } catch {
          return try await start(useAEC: false)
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
      tapped = true
      node.installTap(onBus: 0, bufferSize: 512, format: format) { [weak self] buf, _ in
        guard let channel = buf.floatChannelData?[0] else { return }
        var bytes = Data(count: Int(buf.frameLength) * 2)
        var level: Float = 0
        bytes.withUnsafeMutableBytes { mem in
          let pcm = mem.bindMemory(to: Int16.self)
          for i in 0..<pcm.count {
            let value = min(1, max(-1, channel[i]))
            level = max(level, abs(value))
            pcm[i] = Int16(value * 32767)
          }
        }
        input.send(bytes)
        Task { @MainActor [weak self, level] in
          guard let self, self.session == token else { return }
          self.packets += 1
          self.peak = max(self.peak, level)
        }
      }
    }
    try input.start(python: python, models: models, rate: rate) { [weak self] event in
      DispatchQueue.main.async {
        guard let self, self.session == token else { return }
        if event.type == "ready" {
          do {
            try self.engine?.start()
            self.ready = true
            self.watchdog?.cancel()
            if let graph = self.engine {
              self.routeObserver = NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange, object: graph, queue: .main
              ) { [weak self] _ in
                Task { @MainActor in
                  guard let self, self.session == token else { return }
                  self.receive?(AudioEvent(type: "route"))
                }
              }
            }
          } catch {
            if useAEC {
              Task { @MainActor in
                guard self.session == token else { return }
                do { try await self.start(useAEC: false) } catch {
                  if !(error is CancellationError) { self.receive?(AudioEvent(type: "route")) }
                }
              }
            } else {
              self.receive?(AudioEvent(type: "route"))
            }
            return
          }
        }
        self.receive?(event)
      }
    }
    watchdog = Task { [weak self] in
      do { try await Task.sleep(for: .seconds(15)) } catch { return }
      if self?.session == token { self?.receive?(AudioEvent(type: "closed")) }
    }
  }

  private(set) var held = false
  func hold(_ enabled: Bool) {
    guard let player, speaking, enabled != held else { return }
    held = enabled
    if enabled { player.pause() } else if rendered && engine?.isRunning == true { player.play() }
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
        player.scheduleBuffer(out)
        if !self.held && !player.isPlaying { player.play() }
        self.rendered = true
      }
    }
  }

  func silence() {
    outputID += 1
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
      if tapped {
        graph.inputNode.removeTap(onBus: 0)
        tapped = false
      }
    }
    player = nil
    engine = nil
    pipe?.close()
    pipe = nil
    ready = false
    echoControl = false
  }
}
