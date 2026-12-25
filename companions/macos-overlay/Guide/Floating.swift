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

@MainActor final class StatusText: NSTextField {
  var changed: (() -> Void)?
  override var stringValue: String { didSet { if oldValue != stringValue { changed?() } } }
}

@MainActor final class MiniBar {
  static let width: CGFloat = 408
  var anchor = PanelAnchor()
  var screens = NSScreen.screens.map { $0.frame }
  let view = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: width, height: 64))
  let header = NSView(frame: NSRect(x: 0, y: 0, width: width, height: 64))
  let state = NSTextField(labelWithString: "")
  let more = NSButton()
  let halt = NSButton()
  let readout = NSScrollView()
  let text = NSTextView()
  let rule = NSBox()
  var updating = false
  var extra: CGFloat = 0
  var previous = ""
  var height: CGFloat { 64 + extra }
  var listening: Bool?
  let audio = NSButton()
  let close = NSButton()

  func build(_ guide: Guide) {
    view.material = .popover
    view.blendingMode = .behindWindow
    view.state = .active
    view.wantsLayer = true
    view.layer?.cornerRadius = 22
    view.layer?.masksToBounds = true
    view.layer?.backgroundColor = NSColor.windowBackgroundColor.withAlphaComponent(0.94).cgColor
    view.addSubview(header)
    func icon(
      _ button: NSButton, _ x: CGFloat, _ size: CGFloat, _ symbol: String, _ name: String,
      _ action: Selector
    ) {
      button.frame = NSRect(x: x, y: (64 - size) / 2, width: size, height: size)
      button.isBordered = false
      button.title = ""
      button.image = NSImage(systemSymbolName: symbol, accessibilityDescription: name)
      button.imagePosition = .imageOnly
      button.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 16, weight: .semibold)
      button.target = guide
      button.action = action
      button.toolTip = name
      button.setAccessibilityLabel(name)
      header.addSubview(button)
    }
    icon(close, 5, 24, "xmark.circle.fill", "关闭并关麦", #selector(Guide.toggle))
    close.frame.origin.y = 34
    close.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 13, weight: .medium)
    close.contentTintColor = .secondaryLabelColor
    icon(audio, 31, 40, "mic.fill", "开麦", #selector(Guide.dictate))
    audio.wantsLayer = true
    audio.layer?.cornerRadius = 20
    audio.contentTintColor = .white
    icon(halt, 330, 32, "stop.fill", "停止并关麦", #selector(Guide.stop))
    halt.contentTintColor = .systemRed
    icon(more, 365, 32, "ellipsis", "更多操作", #selector(Guide.moreActions))
    more.contentTintColor = .secondaryLabelColor
    state.frame = NSRect(x: 82, y: 34, width: 248, height: 18)
    state.font = .systemFont(ofSize: 12, weight: .medium)
    state.lineBreakMode = .byTruncatingTail
    header.addSubview(state)
    let input = guide.input
    input.frame = NSRect(x: 80, y: 9, width: 248, height: 24)
    input.isBordered = false
    input.drawsBackground = false
    input.focusRingType = .none
    input.font = .systemFont(ofSize: 15, weight: .medium)
    input.usesSingleLineMode = true
    input.setAccessibilityLabel("说出或输入需求")
    input.target = guide
    input.action = #selector(Guide.submit)
    header.addSubview(input)
    rule.boxType = .separator
    view.addSubview(rule)
    readout.drawsBackground = false
    readout.hasVerticalScroller = true
    readout.autohidesScrollers = true
    text.isEditable = false
    text.isSelectable = true
    text.drawsBackground = false
    text.isVerticallyResizable = true
    text.textContainer?.widthTracksTextView = true
    text.font = .systemFont(ofSize: 14)
    text.textColor = .labelColor
    readout.documentView = text
    view.addSubview(readout)
    guide.confirm.bezelStyle = .rounded
    view.addSubview(guide.confirm)
  }
}

extension Guide {
  func placePanel(summon: Bool = false) {
    let screens = NSScreen.screens.map { (frame: $0.frame, visible: $0.visibleFrame) }
    guard let pointerArea = PanelGeometry.visibleFrame(at: NSEvent.mouseLocation, screens: screens)
    else { return }
    let area = summon ? pointerArea : (panel.screen?.visibleFrame ?? pointerArea)
    let proposed = mini.anchor.place(
      in: area, current: mini.anchor.last == nil ? nil : panel.frame,
      size: CGSize(width: MiniBar.width, height: mini.height))
    if panel.frame != proposed { panel.setFrame(proposed, display: true) }
    mini.header.frame.origin.y = mini.extra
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

  func scheduleUpdate() {
    guard !mini.updating else { return }
    mini.updating = true
    DispatchQueue.main.async { [weak self] in
      self?.mini.updating = false
      self?.refreshCompact()
    }
  }

  func refreshCompact() {
    let bar = mini
    let hot = duplex.active || voice.listening || mic.title == "取消"
    let review = automation.approval != nil
    let waiting = hot && !duplex.ready && !voice.listening
    let speaking = duplex.speaking && !duplex.held
    let busy =
      automation.running || review || hot || speaking || companion.conversation != nil
      || marker != nil
    let phase: String
    if waitingForWake && duplex.ready {
      phase = "本机待唤醒 · 麦克风开"
    } else if review {
      phase = "请核对操作"
    } else if automation.running {
      phase = "正在操作"
    } else if !mic.isEnabled {
      phase = "连接中"
    } else if live.stringValue.hasPrefix("合成失败") || live.stringValue.hasPrefix("增强语音未连接") {
      phase = hot ? "正在听 · 仅文字" : "仅文字"
    } else if waiting {
      phase = "准备开麦"
    } else if speaking {
      phase = "正在朗读"
    } else if hot {
      phase = "正在听"
    } else {
      phase = "轻点开麦"
    }
    let context =
      companion.document?.lastPathComponent
      ?? (practiceActive ? "练习" : target?.owningApplication?.applicationName)
    var items = ["小O", phase]
    if !waitingForWake {
      if companion.high.state == .on {
        items.append(
          companion.links.connected
            ? (companion.localRecognition ? "本机" : "L40") + " / L20 · \(SpeechTempo.speed)×" : "未连接"
        )
      } else {
        items.append("本机语音")
      }
    }
    if let context, context != "小O" { items.append(context) }
    bar.state.stringValue = items.joined(separator: "  ·  ")
    bar.state.toolTip = bar.state.stringValue
    bar.state.textColor = hot ? .systemOrange : .secondaryLabelColor
    bar.audio.isEnabled = mic.isEnabled
    if hot != bar.listening {
      let label = hot ? "停止并关麦" : "开麦"
      bar.audio.image = NSImage(
        systemSymbolName: hot ? "waveform" : "mic.fill", accessibilityDescription: label)
      bar.audio.setAccessibilityLabel(label)
      bar.audio.toolTip = label
      bar.audio.layer?.backgroundColor =
        (hot
        ? NSColor.systemOrange : NSColor(calibratedRed: 0.17, green: 0.18, blue: 0.21, alpha: 1))
        .cgColor
      bar.listening = hot
    }
    bar.halt.isHidden = !busy && message.stringValue.isEmpty
    let transcript = hot && live.stringValue.hasPrefix("● ") && !live.stringValue.hasPrefix("● 连续")
    input.placeholderString =
      waitingForWake
      ? "说「你好小欧」后等我就绪"
      : transcript ? String(live.stringValue.dropFirst(2)) : (hot ? "说说你想做什么…" : "想让我做什么？")
    let reply = message.stringValue
    let click = confirm.isEnabled && !review
    let display = !review && !reply.isEmpty
    let width: CGFloat = 376
    var lines: CGFloat = 0
    if display {
      lines = min(
        124,
        ceil(
          (reply as NSString).boundingRect(
            with: CGSize(width: width - 24, height: 10000),
            options: [.usesLineFragmentOrigin, .usesFontLeading],
            attributes: [.font: bar.text.font!]
          ).height) + 6)
    }
    let extra: CGFloat = review ? 234 : (display ? lines + 20 : 0) + (click ? 39 : 0)
    if extra != bar.extra {
      bar.extra = extra
      placePanel()
    }
    bar.rule.isHidden = extra == 0
    bar.rule.frame = NSRect(x: 17, y: extra, width: 374, height: 1)
    bar.readout.isHidden = !display
    confirm.isHidden = !click
    if click { confirm.frame = NSRect(x: 242, y: 7, width: 150, height: 32) }
    if display {
      bar.readout.frame = NSRect(x: 16, y: extra - lines - 10, width: width, height: lines)
      if bar.previous != reply {
        bar.text.frame = NSRect(x: 0, y: 0, width: width, height: lines)
        bar.text.string = reply
        bar.text.scrollToBeginningOfDocument(nil)
        bar.previous = reply
      }
    }
  }
}
