import AppKit

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let window = NSWindow(
  contentRect: NSRect(x: 0, y: 0, width: 600, height: 320), styleMask: [.titled],
  backing: .buffered, defer: false)
window.title = "Xiao O external fixture"
window.center()
if let screen = NSScreen.main {
  // Leave the center free for system prompts and exercise a non-centered transform.
  window.setFrameOrigin(NSPoint(x: screen.visibleFrame.minX + 24, y: screen.visibleFrame.minY + 24))
}
window.backgroundColor = .white
window.ignoresMouseEvents = false
let label = NSTextField(labelWithString: "Export")
label.frame = NSRect(x: 365, y: 80, width: 180, height: 62)
label.textColor = .white
label.font = .systemFont(ofSize: 32, weight: .bold)
label.backgroundColor = .systemBlue
label.drawsBackground = true
label.alignment = .center
window.contentView?.addSubview(label)
final class Receiver: NSObject {
  @objc func click(_ button: NSButton) {
    button.title = "Clicked"
    button.window?.title = "Preview received"
  }
}
let receiver = Receiver()
let button = NSButton(title: "Preview", target: receiver, action: #selector(Receiver.click(_:)))
button.frame = NSRect(x: 40, y: 182, width: 180, height: 54)
button.bezelStyle = .rounded
button.controlSize = .large
window.contentView?.addSubview(button)
FileHandle.standardInput.readabilityHandler = { input in
  let data = input.availableData
  guard let byte = data.first else {
    input.readabilityHandler = nil
    return
  }
  DispatchQueue.main.async { button.isEnabled = byte == 1 }
}
window.orderFrontRegardless()
Timer.scheduledTimer(withTimeInterval: 80, repeats: false) { _ in exit(0) }
app.run()
