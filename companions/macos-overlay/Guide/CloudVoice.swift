import AVFoundation
import AppKit

// Only the local preview installer supplies SSH aliases. Never accept hosts from model output.
@MainActor final class VoiceLinks {
  private var links: [Process] = []
  private var checked = false
  var connected: Bool { checked && links.count == 2 && links.allSatisfy { $0.isRunning } }
  func close() {
    checked = false
    for process in links where process.isRunning { process.terminate() }
    links.removeAll()
  }
  func connect() async throws {
    close()
    do {
      for (key, local, remote) in [("XiaoOAsrHost", 28302, 18302), ("XiaoOTtsHost", 28202, 18202)] {
        guard let host = Bundle.main.object(forInfoDictionaryKey: key) as? String,
          host.range(of: "^[a-zA-Z0-9][a-zA-Z0-9._-]*$", options: .regularExpression) != nil
        else { throw DuplexError.runtime }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/ssh")
        process.arguments = [
          "-NT", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ExitOnForwardFailure=yes",
          "-o", "ServerAliveInterval=20", "-L", "127.0.0.1:\(local):127.0.0.1:\(remote)", host,
        ]
        process.standardInput = FileHandle.nullDevice
        try process.run()
        links.append(process)
      }
      for _ in 0..<25 {
        try await Task.sleep(for: .milliseconds(250))
        guard links.count == 2 && links.allSatisfy({ $0.isRunning }) else {
          throw DuplexError.runtime
        }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        var available = true
        for port in [28302, 28202] {
          var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
          req.timeoutInterval = 1
          guard let (data, response) = try? await session.data(for: req),
            (response as? HTTPURLResponse)?.statusCode == 200,
            let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            json["status"] as? String == "ok",
            json["sample_rate"] as? Int == (port == 28302 ? 16000 : 24000),
            let model = json["model"] as? String,
            model.lowercased().contains(port == 28302 ? "paraformer" : "cosyvoice3")
          else {
            available = false
            break
          }
        }
        if available && links.count == 2 && links.allSatisfy({ $0.isRunning }) {
          checked = true
          return
        }
      }
      throw DuplexError.runtime
    } catch {
      close()
      throw error
    }
  }
}

enum CosyAudio {
  static let voices = ["zh_ref_studio_vivian", "zh_ref_aishell"]
  static var voice: String {
    let value = UserDefaults.standard.string(forKey: "cosyVoice") ?? ""
    return voices.contains(value) ? value : voices[0]
  }
  // The same continue/finish protocol as the Python WebSocketStreamingTTSProvider.
  static func stream(_ text: String, receive: @escaping @MainActor (Data) -> Void) async throws {
    try await stream(
      AsyncStream { pipe in
        pipe.yield(text)
        pipe.finish()
      }, receive: receive)
  }
  static func stream(_ input: AsyncStream<String>, receive: @escaping @MainActor (Data) -> Void)
    async throws
  {
    let config = URLSessionConfiguration.ephemeral
    config.timeoutIntervalForRequest = 6
    config.timeoutIntervalForResource = 25
    let session = URLSession(configuration: config)
    let socket = session.webSocketTask(with: URL(string: "ws://127.0.0.1:28202/v1/audio/stream")!)
    let id = UUID().uuidString
    socket.resume()
    defer {
      socket.cancel(with: .goingAway, reason: nil)
      session.invalidateAndCancel()
    }
    try await withTaskCancellationHandler {
      let voiceID = voice
      let sender = Task {
        do {
          var remaining = 400
          var clause = 0
          for await delta in input {
            try Task.checkCancellation()
            // Avoid starting a new synthesis task for every short Chinese lead-in.
            var text = ""
            for char in delta.prefix(remaining) {
              clause += 1
              if char == "，" && clause <= 8 {
                text.append(" ")
              } else {
                text.append(char)
                if "，。！？；：、,.!?;:".contains(char) { clause = 0 }
              }
            }
            if text.isEmpty { continue }
            remaining -= text.count
            let body = try JSONEncoder().encode([
              "action": "continue-task", "task_id": id, "voice": voiceID, "text": text,
            ])
            try await socket.send(.string(String(decoding: body, as: UTF8.self)))
          }
          try Task.checkCancellation()
          let end = try JSONEncoder().encode(["action": "finish-task", "task_id": id])
          try await socket.send(.string(String(decoding: end, as: UTF8.self)))
        } catch { socket.cancel(with: .goingAway, reason: nil) }
      }
      defer { sender.cancel() }
      var bytes = 0
      var pending = Data()
      while !Task.isCancelled {
        switch try await socket.receive() {
        case .data(let data):
          bytes += data.count
          guard bytes <= 48000 * 60 else { throw DuplexError.runtime }
          // A WebSocket message can end halfway through an Int16 sample.
          pending.append(data)
          while pending.count >= 1920 {
            await receive(Data(pending.prefix(1920)))
            pending.removeFirst(1920)
          }
        case .string(let raw):
          guard let json = try JSONSerialization.jsonObject(with: Data(raw.utf8)) as? [String: Any]
          else { throw DuplexError.runtime }
          if json["event"] as? String == "task-finished" {
            guard bytes > 0, pending.count % 2 == 0 else { throw DuplexError.runtime }
            if !pending.isEmpty { await receive(Data(pending)) }
            return
          }
          if ["task-failed", "task-cancelled"].contains(json["event"] as? String ?? "") {
            throw DuplexError.runtime
          }
        @unknown default: throw DuplexError.runtime
        }
      }
      throw CancellationError()
    } onCancel: {
      socket.cancel(with: .goingAway, reason: nil)
    }
  }
}
