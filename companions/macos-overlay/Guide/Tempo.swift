import Foundation

// Speed is applied before BOTH playout and the echo reference, once per sentence stream.
final class SpeechTempo {
  private let handle: sonicStream
  private let bypass: Bool
  static var speed: Float {
    get {
      let value = UserDefaults.standard.float(forKey: "cosyRate")
      return [Float(1), 1.15, 1.25, 1.4].contains(value) ? value : 1.15
    }
    set { UserDefaults.standard.set(newValue, forKey: "cosyRate") }
  }
  init(rate: Float) throws {
    guard let stream = sonicCreateStream(24000, 1) else { throw DuplexError.runtime }
    handle = stream
    bypass = rate == 1
    sonicSetSpeed(handle, rate)
  }
  deinit { sonicDestroyStream(handle) }
  func process(_ data: Data, end: Bool = false) throws -> Data {
    guard data.count % 2 == 0 else { throw DuplexError.runtime }
    if bypass { return data }
    if !data.isEmpty {
      var samples = [Int16](repeating: 0, count: data.count / 2)
      _ = samples.withUnsafeMutableBytes { data.copyBytes(to: $0) }
      guard sonicWriteShortToStream(handle, &samples, Int32(data.count / 2)) == 1 else {
        throw DuplexError.runtime
      }
    }
    if end && sonicFlushStream(handle) != 1 { throw DuplexError.runtime }
    let n = sonicSamplesAvailable(handle)
    guard n > 0 else { return Data() }
    var out = [Int16](repeating: 0, count: Int(n))
    let count = sonicReadShortFromStream(handle, &out, n)
    guard count == n else { throw DuplexError.runtime }
    return out.withUnsafeBytes { Data($0) }
  }
}

// Vivian sometimes starts a clause with a faint reference tail followed by
// over a second of room noise. Work on 40 ms PCM16 frames before Sonic and AEC.
struct SpeechPauses {
  private var started = false
  private var quiet = Data()
  private var skipped = 0
  private let frame = 1920

  mutating func process(_ data: Data, end: Bool = false) -> Data {
    let voiced = data.withUnsafeBytes { bytes in
      stride(from: 0, to: bytes.count, by: 2).contains {
        abs(Int(bytes.loadUnaligned(fromByteOffset: $0, as: Int16.self))) > 2000
      }
    }
    if !voiced && !end {
      if started && skipped < 4 {
        skipped += 1
        return data
      }
      quiet.append(data)
      let limit = frame * (started ? 3 : 2)
      if quiet.count > limit { quiet.removeFirst(quiet.count - limit) }
      return Data()
    }
    defer {
      quiet.removeAll(keepingCapacity: true)
      skipped = 0
      started = true
    }
    return quiet + data
  }
}
