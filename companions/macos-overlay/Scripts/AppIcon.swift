import AppKit

let input = URL(fileURLWithPath: ".build/XiaoO.app/Contents/Resources/xiao-o-mascot.svg")
let icon = NSImage(contentsOf: input)!
let folder = URL(fileURLWithPath: ".build/XiaoO.iconset")
try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
for pixels in [16, 32, 128, 256, 512] {
  for factor in [1, 2] {
    let size = pixels * factor
    let rep = NSBitmapImageRep(
      bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size, bitsPerSample: 8,
      samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
      bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)!
    icon.draw(in: NSRect(x: 0, y: 0, width: size, height: size))
    NSGraphicsContext.restoreGraphicsState()
    let name = "icon_\(pixels)x\(pixels)" + (factor == 1 ? "" : "@2x") + ".png"
    try rep.representation(using: .png, properties: [:])!.write(
      to: folder.appendingPathComponent(name))
  }
}
