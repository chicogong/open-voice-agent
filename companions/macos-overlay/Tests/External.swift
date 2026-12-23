import AppKit
import ScreenCaptureKit

extension Guide {
  func runSmoke() async {
    guard CGPreflightScreenCaptureAccess() else {
      print("SKIP cross-process capture: permission required")
      exit(2)
    }
    let fixture = Process()
    let controls = Pipe()
    fixture.standardInput = controls
    fixture.executableURL = URL(
      fileURLWithPath: FileManager.default.currentDirectoryPath + "/.build/test/Fixture")
    do {
      model.state = .off
      try fixture.run()
      try await Task.sleep(for: .milliseconds(1100))
      let windows = try await SCShareableContent.excludingDesktopWindows(
        true, onScreenWindowsOnly: true)
      guard
        let window = windows.windows.first(where: {
          $0.owningApplication?.processID == fixture.processIdentifier
            && $0.title == "Xiao O external fixture"
        })
      else { throw GuideError.changed }
      target = window
      input.stringValue = "Export"
      submit()
      await job?.value
      guard let marker, marker.isVisible, marker.ignoresMouseEvents,
        let point = (marker.contentView as? OverlayCanvasView)?.items.first
      else { throw GuideError.changed }
      let x = marker.frame.minX + point.xNorm * marker.frame.width / 1000 - window.frame.minX
      let y =
        marker.frame.maxY - point.yNorm * marker.frame.height / 1000
        - (NSScreen.screens[0].frame.maxY - window.frame.maxY)
      guard CGRect(x: 365, y: 80, width: 180, height: 62).contains(CGPoint(x: x, y: y)) else {
        throw GuideError.changed
      }
      print("PASS external titled AppKit process", x, y)
      guard offer == nil else { throw GuideError.changed }
      if AXIsProcessTrusted() {
        ask("预览")
        await job?.value
        print("Preview result", message.stringValue, confirm.title)
        guard offer?.ax != nil else { throw GuideError.changed }
        try controls.fileHandleForWriting.write(contentsOf: Data([0]))
        try await Task.sleep(for: .milliseconds(350))
        confirm.performClick(nil)
        await job?.value
        guard offer == nil, message.stringValue.contains("目标已变化") else { throw GuideError.changed }
        print("PASS disabled target rejected after highlight")
        try controls.fileHandleForWriting.write(contentsOf: Data([1]))
        try await Task.sleep(for: .milliseconds(350))
        ask("预览")
        await job?.value
        guard offer?.ax != nil else { throw GuideError.changed }
        confirm.performClick(nil)
        guard !confirm.isEnabled, offer == nil else { throw GuideError.changed }
        confirm.performClick(nil)
        await job?.value
        print(message.stringValue)
        try await Task.sleep(for: .milliseconds(400))
        let changed = try await SCShareableContent.excludingDesktopWindows(
          true, onScreenWindowsOnly: true)
        guard
          changed.windows.contains(where: {
            $0.windowID == window.windowID && $0.title == "Preview received"
          }), offer == nil
        else { throw GuideError.changed }
        print("PASS external AXPress verified by independent window title change")
      } else {
        print("SKIP AX permission unavailable")
      }
      fixture.terminate()
      exit(0)
    } catch {
      if fixture.isRunning { fixture.terminate() }
      print("FAIL", error.localizedDescription, message.stringValue)
      exit(1)
    }
  }
}
