import AppKit

typealias WholePhrase = PhraseRules.WholePhrase

enum StopIntent {
  private static let chinese = WholePhrase(
    #"(?:小[o欧哦])?(?:请|麻烦|帮我)?(?:现在|马上|立即|赶紧)?(?:停|停止|停止说话|停止播放|停止滚动|停止操作|停止执行|停止任务|取消任务|取消操作|取消执行|别点了|别再点了|不要再点了|别操作了|别说了|不用了|关麦|关闭麦克风)(?:吧|了)?"#
  )
  static func matches(_ text: String) -> Bool {
    guard text.count <= 160 else { return false }
    let phrase = text.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
    return chinese.match(normalized(phrase)) != nil || VoiceStop.isStop(phrase)
  }
}

// Port of Opensky app/bar-bounds.js BarBounds.place/fit. AppKit's y increases upwards.
// Keep the unclamped anchor when expanding at the edge so shrinking undoes the shift.
struct PanelAnchor {
  var last: CGRect?
  var center: CGFloat = 0
  var top: CGFloat = 0

  mutating func place(in area: CGRect, current: CGRect?, size: CGSize) -> CGRect {
    if let current, current.intersects(area) {
      if last != current {
        center = current.midX
        top = current.maxY
      }
    } else {
      let origin = PanelGeometry.floatingOrigin(size: size, visibleFrame: area)
      center = origin.x + size.width / 2
      top = origin.y + size.height
    }
    let desired = CGRect(
      x: (center - size.width / 2).rounded(), y: top - size.height, width: size.width,
      height: size.height)
    let result = PanelGeometry.clamped(desired, to: area)
    last = result
    return result
  }
}

@MainActor final class MiniBar {
  var anchor = PanelAnchor()
  var screens = NSScreen.screens.map { $0.frame }
  var expanded: NSView?
  let view = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: 352, height: 48))
  let state = NSTextField(labelWithString: "")
  let caption = NSTextField(labelWithString: "")
  var timer: Timer?

  func build(_ guide: Guide) {
    view.material = .popover
    view.blendingMode = .behindWindow
    view.state = .active
    view.wantsLayer = true
    view.layer?.cornerRadius = 20
    view.layer?.masksToBounds = true
    view.layer?.backgroundColor = NSColor.windowBackgroundColor.withAlphaComponent(0.92).cgColor
    state.frame = NSRect(x: 14, y: 13, width: 84, height: 21)
    state.font = .systemFont(ofSize: 13, weight: .semibold)
    view.addSubview(state)
    caption.frame = NSRect(x: 98, y: 13, width: 124, height: 21)
    caption.font = .systemFont(ofSize: 13)
    caption.lineBreakMode = .byTruncatingTail
    view.addSubview(caption)
    for (i, title) in ["停止", "展开"].enumerated() {
      let button = NSButton(
        title: title, target: guide,
        action: i == 0 ? #selector(Guide.stop) : #selector(Guide.toggleCompact))
      button.frame = NSRect(x: 222 + i * 60, y: 8, width: 60, height: 32)
      if i == 0 { button.contentTintColor = .systemRed }
      view.addSubview(button)
    }
  }
}

extension Guide {
  func placePanel(summon: Bool = false) {
    let screens = NSScreen.screens.map { (frame: $0.frame, visible: $0.visibleFrame) }
    guard let pointerArea = PanelGeometry.visibleFrame(at: NSEvent.mouseLocation, screens: screens)
    else { return }
    let area = summon ? pointerArea : (panel.screen?.visibleFrame ?? pointerArea)
    let size =
      mini.expanded == nil ? CGSize(width: 520, height: 240) : CGSize(width: 352, height: 48)
    let proposed = mini.anchor.place(
      in: area, current: mini.anchor.last == nil ? nil : panel.frame, size: size)
    panel.setFrame(proposed, display: true)
  }

  func applicationDidChangeScreenParameters(_ notification: Notification) {
    let screens = NSScreen.screens.map { $0.frame }
    defer {
      mini.screens = screens
      placePanel()
    }
    guard screens != mini.screens else { return }
    if marker != nil || job != nil || automation.running || automation.approval != nil {
      cancelTurn()
      message.stringValue = "显示器布局已变化，请重新定位。"
    }
  }

  @objc func toggleCompact() {
    if let original = mini.expanded {
      mini.timer?.invalidate()
      mini.timer = nil
      mini.expanded = nil
      placePanel()
      panel.contentView = original
    } else {
      panel.makeFirstResponder(nil)
      mini.expanded = panel.contentView
      // Detach before changing size so the full controls retain their frames.
      panel.contentView = nil
      placePanel()
      panel.contentView = mini.view
      refreshCompact()
      mini.timer = Timer.scheduledTimer(withTimeInterval: 0.15, repeats: true) {
        [weak self] timer in
        MainActor.assumeIsolated {
          guard let self else {
            timer.invalidate()
            return
          }
          self.refreshCompact()
        }
      }
    }
  }

  func refreshCompact() {
    let hot = duplex.active || voice.listening || mic.title == "取消"
    mini.state.stringValue = hot ? "● 麦克风开" : "○ 麦克风关"
    mini.state.textColor = hot ? .systemOrange : .secondaryLabelColor
    let status: String
    if automation.running {
      status = message.stringValue
    } else if automation.approval != nil {
      status = "等待审核"
    } else if duplex.held {
      status = "正在听…"
    } else if let item = (marker?.contentView as? GuideCanvas)?.items.first, !item.label.isEmpty {
      status = "已定位 · " + item.label
    } else if duplex.speaking {
      status = "正在朗读"
    } else if hot && live.stringValue.hasPrefix("● ") && !live.stringValue.hasPrefix("● 连续") {
      status = String(live.stringValue.dropFirst(2))
    } else if message.stringValue.hasPrefix("请看标记处的「") {
      status = message.stringValue.replacingOccurrences(of: "请看标记处的「", with: "上次 · ")
        .replacingOccurrences(of: "」。", with: "")
    } else if target == nil {
      status = "展开选择窗口"
    } else {
      status = message.stringValue
    }
    mini.caption.stringValue = status
    mini.caption.toolTip = status
  }
}
