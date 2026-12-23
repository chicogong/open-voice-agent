// OvaOverlay — Lightweight click-through floating guide overlay for macOS (L1 Skydive-style).
//
// Zero third-party dependencies (AppKit + Foundation only).
// Needs NO Accessibility permission because it never clicks or intercepts input.
//
// Control protocol (one JSON object per line on stdin):
//   {"type":"highlight","x":294,"y":800,"label":"开始对话","color":"#ef4444","ttl_ms":6000}
//   {"type":"clear"}
//   {"type":"quit"}
// Coordinates (x, y) are normalized [0, 1000] with top-left origin.

import AppKit
import Foundation

@MainActor
final class OverlayController: NSObject, NSApplicationDelegate {
  private var window: NSWindow?
  private let canvas = OverlayCanvasView()
  private var renderTimer: Timer?
  private var activeScreenFrame: NSRect = .zero

  func applicationDidFinishLaunching(_ notification: Notification) {
    setupWindow()
    startRenderTimer()
    startStdinReader()
    emitJSON([
      "type": "ready",
      "width": Int(activeScreenFrame.width),
      "height": Int(activeScreenFrame.height),
    ])
  }

  private func setupWindow() {
    let screen = NSScreen.main ?? NSScreen.screens.first
    let frame = screen?.frame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
    activeScreenFrame = frame

    let win = NSWindow(
      contentRect: frame,
      styleMask: .borderless,
      backing: .buffered,
      defer: false
    )
    win.backgroundColor = .clear
    win.isOpaque = false
    win.hasShadow = false
    win.ignoresMouseEvents = true
    win.level = .screenSaver
    win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
    canvas.frame = NSRect(origin: .zero, size: frame.size)
    win.contentView = canvas
    win.orderFrontRegardless()
    window = win
  }

  private func startRenderTimer() {
    renderTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) {
      [weak self] _ in
      MainActor.assumeIsolated {
        guard let self else { return }
        let now = Date()
        let before = self.canvas.items.count
        self.canvas.items.removeAll { $0.expiresAt <= now }
        if !self.canvas.items.isEmpty || before != self.canvas.items.count {
          self.canvas.needsDisplay = true
        }
      }
    }
  }

  private func startStdinReader() {
    let handle = FileHandle.standardInput
    DispatchQueue.global(qos: .userInteractive).async { [weak self] in
      var buffer = Data()
      while true {
        let chunk = handle.availableData
        if chunk.isEmpty {
          DispatchQueue.main.async {
            NSApplication.shared.terminate(nil)
          }
          break
        }
        buffer.append(chunk)
        while let newlineRange = buffer.range(of: Data([0x0A])) {
          let lineData = buffer.subdata(in: buffer.startIndex..<newlineRange.lowerBound)
          buffer.removeSubrange(buffer.startIndex...newlineRange.lowerBound)
          guard
            let line = String(data: lineData, encoding: .utf8)?.trimmingCharacters(
              in: .whitespacesAndNewlines),
            !line.isEmpty
          else { continue }
          DispatchQueue.main.async {
            self?.handleCommandLine(line)
          }
        }
      }
    }
  }

  private func handleCommandLine(_ line: String) {
    guard let data = line.data(using: .utf8),
      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
      let type = obj["type"] as? String
    else {
      emitJSON(["type": "error", "message": "invalid JSON command"])
      return
    }

    switch type {
    case "highlight":
      guard let xVal = (obj["x"] as? NSNumber)?.doubleValue,
        let yVal = (obj["y"] as? NSNumber)?.doubleValue,
        xVal >= 0, xVal <= 1000, yVal >= 0, yVal <= 1000
      else {
        emitJSON(["type": "error", "message": "x and y must be numbers in [0, 1000]"])
        return
      }
      let label = (obj["label"] as? String) ?? ""
      let colorHex = (obj["color"] as? String) ?? "#ef4444"
      let ttlMs = max(200, min(60_000, (obj["ttl_ms"] as? NSNumber)?.doubleValue ?? 6000.0))
      let replace = (obj["replace"] as? Bool) ?? true
      let now = Date()
      let item = HighlightItem(
        xNorm: xVal,
        yNorm: yVal,
        label: label,
        color: NSColor.fromHex(colorHex),
        expiresAt: now.addingTimeInterval(ttlMs / 1000.0),
        createdAt: now
      )
      if replace {
        canvas.items = [item]
      } else {
        canvas.items.append(item)
      }
      canvas.needsDisplay = true
      let xPt = Int((xVal / 1000.0) * Double(activeScreenFrame.width))
      let yPt = Int((yVal / 1000.0) * Double(activeScreenFrame.height))
      emitJSON(["type": "highlighted", "x_pt": xPt, "y_pt": yPt, "label": label])
    case "clear":
      canvas.items.removeAll()
      canvas.needsDisplay = true
      emitJSON(["type": "cleared"])
    case "quit":
      NSApplication.shared.terminate(nil)
    default:
      emitJSON(["type": "error", "message": "unsupported command type: \(type)"])
    }
  }

  private func emitJSON(_ payload: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: payload),
      let text = String(data: data, encoding: .utf8)
    else { return }
    FileHandle.standardOutput.write(Data((text + "\n").utf8))
  }
}

@main
struct OverlayMain {
  @MainActor static func main() {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let controller = OverlayController()
    app.delegate = controller
    app.run()
  }
}
