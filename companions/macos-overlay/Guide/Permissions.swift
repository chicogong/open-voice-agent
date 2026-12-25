import AVFoundation
import AppKit

extension Guide {
  var permissionStatus: [(String, String, Bool)] {
    [
      ("麦克风", "Microphone", AVCaptureDevice.authorizationStatus(for: .audio) == .authorized),
      ("屏幕录制", "ScreenCapture", CGPreflightScreenCaptureAccess()),
      ("辅助功能", "Accessibility", AXIsProcessTrusted()),
    ]
  }

  func permissionsItem() -> NSMenuItem {
    let root = NSMenuItem(title: "系统权限", action: nil, keyEquivalent: "")
    let items = NSMenu()
    for (label, key, allowed) in permissionStatus {
      let item = items.addItem(
        withTitle: label, action: #selector(authorize(_:)), keyEquivalent: "")
      item.target = self
      item.representedObject = key
      item.state = allowed ? .on : .off
    }
    root.submenu = items
    return root
  }

  @objc func authorize(_ sender: NSMenuItem) {
    guard let key = sender.representedObject as? String,
      let entry = permissionStatus.first(where: { $0.1 == key })
    else { return }
    stop()
    if entry.2 {
      message.stringValue = entry.0 + "已授权。"
      return
    }
    if key == "Microphone", AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
      Task {
        let allowed = await AVCaptureDevice.requestAccess(for: .audio)
        message.stringValue = allowed ? "已授权。点击开麦即可说话。" : "请在系统设置里允许小O使用麦克风。"
      }
      return
    }
    message.stringValue = "请为小O开启" + entry.0 + "。若系统提示重新打开，请按提示操作。"
    if key == "ScreenCapture" && CGRequestScreenCaptureAccess() {
      message.stringValue = "已允许录屏，请按系统提示重新打开小O。"
      return
    }
    if key == "Accessibility" {
      let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
      _ = AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary)
    }
    if let url = URL(
      string: "x-apple.systempreferences:com.apple.preference.security?Privacy_" + key)
    {
      NSWorkspace.shared.open(url)
    }
  }
}
