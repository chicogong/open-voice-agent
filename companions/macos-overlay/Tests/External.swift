import AppKit
import ScreenCaptureKit

extension Guide {
  func runSmoke() async {
    guard CGPreflightScreenCaptureAccess() else {
      print("SKIP cross-process capture: permission required")
      exit(2)
    }
    let fixture = Process()
    fixture.executableURL = URL(
      fileURLWithPath: FileManager.default.currentDirectoryPath + "/.build/test/Fixture")
    do {
      model.state = .off
      try fixture.run()
      try await Task.sleep(for: .milliseconds(700))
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
      fixture.terminate()
      exit(0)
    } catch {
      if fixture.isRunning { fixture.terminate() }
      print("FAIL", error.localizedDescription, message.stringValue)
      exit(1)
    }
  }
}
