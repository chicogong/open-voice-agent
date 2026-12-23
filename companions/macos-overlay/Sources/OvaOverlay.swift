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

struct HighlightItem: Sendable {
    let xNorm: Double
    let yNorm: Double
    let label: String
    let color: NSColor
    let expiresAt: Date
    let createdAt: Date
}

extension NSColor {
    static func fromHex(_ hex: String) -> NSColor {
        var cleaned = hex.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleaned.hasPrefix("#") {
            cleaned.removeFirst()
        }
        guard cleaned.count == 6, let rgb = UInt32(cleaned, radix: 16) else {
            return NSColor(calibratedRed: 0.94, green: 0.27, blue: 0.27, alpha: 1.0)
        }
        let r = CGFloat((rgb >> 16) & 0xFF) / 255.0
        let g = CGFloat((rgb >> 8) & 0xFF) / 255.0
        let b = CGFloat(rgb & 0xFF) / 255.0
        return NSColor(calibratedRed: r, green: g, blue: b, alpha: 1.0)
    }
}

final class OverlayCanvasView: NSView {
    var items: [HighlightItem] = []

    override var isFlipped: Bool { true }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.clear.setFill()
        dirtyRect.fill()

        let now = Date()
        let w = bounds.width
        let h = bounds.height

        for item in items where item.expiresAt > now {
            let cx = CGFloat(item.xNorm / 1000.0) * w
            let cy = CGFloat(item.yNorm / 1000.0) * h
            let age = now.timeIntervalSince(item.createdAt)
            let remaining = item.expiresAt.timeIntervalSince(now)
            let fadeIn = min(1.0, age / 0.16)
            let fadeOut = remaining < 0.45 ? max(0.0, remaining / 0.45) : 1.0
            let alpha = CGFloat(fadeIn * fadeOut)

            // Smooth pulsing halo inspired by persistent screen guides.
            let pulse = CGFloat(0.5 + 0.5 * sin(age * 5.2))
            let outerRadius: CGFloat = 30.0 + pulse * 10.0
            let innerRadius: CGFloat = 22.0

            let haloRect = NSRect(
                x: cx - outerRadius,
                y: cy - outerRadius,
                width: outerRadius * 2,
                height: outerRadius * 2
            )
            let halo = NSBezierPath(ovalIn: haloRect)
            item.color.withAlphaComponent(0.18 * alpha * (1.0 - pulse * 0.35)).setFill()
            halo.fill()
            halo.lineWidth = 2.0
            item.color.withAlphaComponent(0.55 * alpha * (1.0 - pulse * 0.25)).setStroke()
            halo.stroke()

            let ringRect = NSRect(
                x: cx - innerRadius,
                y: cy - innerRadius,
                width: innerRadius * 2,
                height: innerRadius * 2
            )
            let ring = NSBezierPath(ovalIn: ringRect)
            ring.lineWidth = 3.5
            item.color.withAlphaComponent(0.95 * alpha).setStroke()
            ring.stroke()

            let dot = NSBezierPath(ovalIn: NSRect(x: cx - 4.5, y: cy - 4.5, width: 9, height: 9))
            NSColor.white.withAlphaComponent(alpha).setFill()
            dot.fill()
            dot.lineWidth = 1.8
            item.color.withAlphaComponent(alpha).setStroke()
            dot.stroke()

            if !item.label.isEmpty {
                let attrs: [NSAttributedString.Key: Any] = [
                    .font: NSFont.systemFont(ofSize: 13.5, weight: .semibold),
                    .foregroundColor: NSColor.white.withAlphaComponent(alpha),
                ]
                let text = NSAttributedString(string: item.label, attributes: attrs)
                let textSize = text.size()
                let padX: CGFloat = 10
                let padY: CGFloat = 5
                let pillW = textSize.width + padX * 2
                let pillH = textSize.height + padY * 2
                var pillX = cx + innerRadius + 12
                if pillX + pillW > w - 16 {
                    pillX = max(16, cx - innerRadius - 12 - pillW)
                }
                var pillY = cy - pillH / 2
                pillY = max(16, min(h - pillH - 16, pillY))

                let pillRect = NSRect(x: pillX, y: pillY, width: pillW, height: pillH)
                let pillPath = NSBezierPath(roundedRect: pillRect, xRadius: 7, yRadius: 7)
                NSColor(calibratedWhite: 0.08, alpha: 0.88 * alpha).setFill()
                pillPath.fill()
                pillPath.lineWidth = 1.2
                item.color.withAlphaComponent(0.85 * alpha).setStroke()
                pillPath.stroke()

                text.draw(at: NSPoint(x: pillX + padX, y: pillY + padY))
            }
        }
    }
}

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
        renderTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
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
                    guard let line = String(data: lineData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines),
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

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let controller = OverlayController()
    app.delegate = controller
    app.run()
}
