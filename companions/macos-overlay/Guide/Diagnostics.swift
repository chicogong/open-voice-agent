import Foundation

// Callers cannot pass free-form strings. Never put content, window names or IDs on disk.
enum TraceEvent: String, Codable {
  case axAllowed, axUnavailable, screenAllowed, screenUnavailable, micAllowed, micUnavailable,
    localASR, remoteASR
  case modelPlan, windowAnswer, windowFallback, firstToken, online, offline, wake, launch,
    micRequest, micReady, audioError, speechStart,
    firstPartial, endpoint, final, submitted
  case practiceRefresh, answer, knowledge, planReady, planStart, stepVerified, planFailed
  case captured, localTarget, modelTarget, targetChanged, firstPCM, voiceFailed, stopped
  case launchVerified, failed, bound, dismissed, chat, locate, operate, launchRequest, clock
}

enum Diagnostics {
  static let directory = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(
    "Library/Logs/XiaoO")
  static let queue = DispatchQueue(label: "org.openvoiceagent.diagnostics", qos: .utility)
  static let session =
    (CommandLine.arguments.contains {
      ["--smoke", "--assistant-check", "--stream-check", "--audio-check"].contains($0)
    } ? "test-" : "") + UUID().uuidString.prefix(8)
  struct Entry: Codable {
    let time: Int64
    let session: String
    let build: Int
    let turn: Int
    let event: TraceEvent
    let elapsedMs: Int?
    let step: Int?
  }
  static func record(_ event: TraceEvent, turn: Int, since: TimeInterval? = nil, step: Int? = nil) {
    guard UserDefaults.standard.object(forKey: "diagnosticsOff") as? Bool != true else { return }
    let item = Entry(
      time: Int64(Date().timeIntervalSince1970 * 1000), session: String(session),
      build: Int(Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "") ?? 0,
      turn: turn, event: event,
      elapsedMs: since.map { max(0, Int((ProcessInfo.processInfo.systemUptime - $0) * 1000)) },
      step: step)
    queue.async { try? append(item, to: directory) }
  }
  static func append(_ item: Entry, to base: URL, limit: Int = 524288) throws {
    let fm = FileManager.default
    try fm.createDirectory(
      at: base, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    let file = base.appendingPathComponent("events.jsonl")
    let previous = base.appendingPathComponent("previous.jsonl")
    var data = try JSONEncoder().encode(item)
    data.append(10)
    if let attrs = try? fm.attributesOfItem(atPath: file.path) {
      guard attrs[.type] as? FileAttributeType == .typeRegular else { return }
      if (attrs[.size] as? Int ?? 0) + data.count > limit {
        if fm.fileExists(atPath: previous.path) { try fm.removeItem(at: previous) }
        try fm.moveItem(at: file, to: previous)
      }
    }
    if !fm.fileExists(atPath: file.path) {
      guard fm.createFile(atPath: file.path, contents: nil, attributes: [.posixPermissions: 0o600])
      else { return }
    }
    let handle = try FileHandle(forWritingTo: file)
    defer { try? handle.close() }
    try handle.seekToEnd()
    try handle.write(contentsOf: data)
  }
}

@MainActor final class TurnTrace {
  var began: TimeInterval?
  var mic: TimeInterval?
  var speech: TimeInterval?
  var partial = false
  var utterance = 0
  var turn = 0
  var now: TimeInterval { ProcessInfo.processInfo.systemUptime }
  func begin() {
    turn += 1
    began = now
    log(.submitted)
  }
  func log(_ event: TraceEvent, step: Int? = nil) {
    let since: TimeInterval?
    switch event {
    case .micRequest:
      mic = now
      since = nil
    case .micReady: since = mic
    case .speechStart:
      utterance = turn + 1
      speech = now
      partial = false
      since = nil
    case .endpoint: since = speech
    case .firstPartial:
      if partial { return }
      partial = true
      since = speech
    case .final:
      since = speech
      speech = nil
    case .launch, .stopped, .audioError: since = nil
    default: since = began
    }
    let id =
      [TraceEvent.speechStart, .firstPartial, .endpoint, .final].contains(event) ? utterance : turn
    Diagnostics.record(event, turn: id, since: since, step: step)
  }
}
