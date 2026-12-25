import Foundation

@main enum TraceTest {
  static func main() throws {
    let fm = FileManager.default
    let folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? fm.removeItem(at: folder) }
    for i in 0..<40 {
      let item = Diagnostics.Entry(
        time: 1234, session: "ab", build: 9, turn: i, event: .stepVerified, elapsedMs: i * 5,
        step: 1)
      try Diagnostics.append(item, to: folder, limit: 512)
    }
    let files = try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
    precondition(files.count == 2)
    for file in files {
      let data = try Data(contentsOf: file)
      let attributes = try fm.attributesOfItem(atPath: file.path)
      precondition(attributes[.posixPermissions] as? Int == 0o600)
      precondition(data.count <= 512)
      for line in data.split(separator: 10) {
        let decoded = try JSONDecoder().decode(Diagnostics.Entry.self, from: Data(line))
        let row = try JSONSerialization.jsonObject(with: Data(line)) as! [String: Any]
        precondition(
          Set(row.keys) == ["time", "turn", "event", "elapsedMs", "session", "step", "build"])
        precondition(decoded.elapsedMs == 5 * decoded.turn && decoded.event == .stepVerified)
      }
    }
    print("PASS two bounded files, 0600, known fields and event codes only")
  }
}
