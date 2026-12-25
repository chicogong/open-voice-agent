import AVFoundation
import AppKit

// Only the local preview installer supplies SSH aliases. Never accept hosts from model output.
@MainActor final class VoiceLinks {
  private var links: [Process] = []
  var connected: Bool { links.count == 2 && links.allSatisfy { $0.isRunning } }
  func close() {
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
        guard connected else { throw DuplexError.runtime }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        var available = true
        for port in [28302, 28202] {
          var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
          req.timeoutInterval = 1
          if (try? await session.data(for: req)) == nil {
            available = false
            break
          }
        }
        if available && connected { return }
      }
      throw DuplexError.runtime
    } catch {
      close()
      throw error
    }
  }
}

enum CosyAudio {
  // The same continue/finish protocol as the Python WebSocketStreamingTTSProvider.
  static func stream(_ text: String, receive: @escaping @MainActor (Data) -> Void) async throws {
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
      for payload in [
        [
          "action": "continue-task", "task_id": id, "voice": "zh_ref_aishell",
          "text": String(text.prefix(400)),
        ], ["action": "finish-task", "task_id": id],
      ] {
        let body = try JSONEncoder().encode(payload)
        try await socket.send(.string(String(decoding: body, as: UTF8.self)))
      }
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
