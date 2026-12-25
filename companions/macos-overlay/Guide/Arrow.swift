import AppKit

final class GuideCanvas: OverlayCanvasView {
  override func draw(_ dirtyRect: NSRect) {
    super.draw(dirtyRect)
    let now = Date()
    for item in items where item.expiresAt > now {
      let center = CGPoint(
        x: bounds.width * item.xNorm / 1000, y: bounds.height * item.yNorm / 1000)
      let target = CGRect(x: center.x - 22, y: center.y - 22, width: 44, height: 44)
      let (start, end) = ArrowGeometry.arrowToElement(target, bounds: bounds, reach: 72)
      guard bounds.contains(start), let control = ArrowGeometry.arrowControl(from: start, to: end)
      else { continue }
      let path = NSBezierPath()
      path.move(to: start)
      path.curve(
        to: end,
        controlPoint1: CGPoint(x: (start.x + 2 * control.x) / 3, y: (start.y + 2 * control.y) / 3),
        controlPoint2: CGPoint(x: (end.x + 2 * control.x) / 3, y: (end.y + 2 * control.y) / 3))
      let angle = ArrowGeometry.headAngle(from: start, to: end, control: control)
      let (left, right) = ArrowGeometry.headCorners(tip: end, angle: angle)
      path.move(to: left)
      path.line(to: end)
      path.line(to: right)
      path.lineCapStyle = .round
      path.lineJoinStyle = .round
      let fade = max(
        0,
        min(
          1, now.timeIntervalSince(item.createdAt) / 0.16,
          item.expiresAt.timeIntervalSince(now) / 0.45))
      NSColor.white.withAlphaComponent(0.85 * fade).setStroke()
      path.lineWidth = 6
      path.stroke()
      item.color.withAlphaComponent(fade).setStroke()
      path.lineWidth = 3.5
      path.stroke()
    }
  }
}
