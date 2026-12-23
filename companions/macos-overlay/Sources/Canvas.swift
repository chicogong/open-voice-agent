import AppKit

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
