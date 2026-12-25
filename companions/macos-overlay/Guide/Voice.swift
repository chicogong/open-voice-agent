import AVFoundation
import Speech

@MainActor final class Voice {
  private let speaker = AVSpeechSynthesizer()
  private let engine = AVAudioEngine()
  private var recording: SFSpeechRecognitionTask?
  private var recognition: SFSpeechAudioBufferRecognitionRequest?
  private var endpoint: Task<Void, Never>?
  private var timeout: Task<Void, Never>?
  private var recognizer: SFSpeechRecognizer?
  private var generation = 0
  private var tapped = false
  var listening: Bool { recognition != nil }

  func silence() { speaker.stopSpeaking(at: .immediate) }

  func stop() {
    generation += 1
    endpoint?.cancel()
    timeout?.cancel()
    if tapped {
      engine.stop()
      engine.inputNode.removeTap(onBus: 0)
      tapped = false
    }
    recognition?.endAudio()
    recognition = nil
    recording?.cancel()
    recording = nil
    speaker.stopSpeaking(at: .immediate)
  }

  func say(_ text: String) {
    let line = AVSpeechUtterance(string: text)
    line.voice = AVSpeechSynthesisVoice(language: "zh-CN")
    speaker.speak(line)
  }

  func listen(update: @escaping (String) -> Void, finish: @escaping (String) -> Void) async throws {
    let token = generation
    guard await AVCaptureDevice.requestAccess(for: .audio), token == generation else {
      throw GuideError.speech
    }
    let status = await withCheckedContinuation { continuation in
      SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0) }
    }
    guard token == generation, status == .authorized,
      let asr = SFSpeechRecognizer(locale: Locale(identifier: "zh-CN")),
      asr.isAvailable, asr.supportsOnDeviceRecognition
    else { throw GuideError.speech }
    recognizer = asr
    let request = SFSpeechAudioBufferRecognitionRequest()
    request.requiresOnDeviceRecognition = true
    request.shouldReportPartialResults = true
    recognition = request
    let node = engine.inputNode
    let format = node.outputFormat(forBus: 0)
    guard format.sampleRate > 0 && format.channelCount > 0 else { throw GuideError.speech }
    node.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in
      request.append(buffer)
    }
    tapped = true
    try engine.start()
    recording = asr.recognitionTask(with: request) { [weak self] result, error in
      let text = result?.bestTranscription.formattedString ?? ""
      let done = result?.isFinal == true || error != nil
      Task { @MainActor in
        guard let self, self.generation == token else { return }
        if !text.isEmpty {
          update(text)
          self.endpoint?.cancel()
          self.endpoint = Task {
            do { try await Task.sleep(for: .milliseconds(1350)) } catch { return }
            guard self.generation == token else { return }
            self.stop()
            finish(text)
          }
        }
        if done {
          self.stop()
          finish(error == nil ? text : "")
        }
      }
    }
    timeout = Task {
      try? await Task.sleep(for: .seconds(15))
      if token == generation {
        stop()
        finish("")
      }
    }
  }
}
