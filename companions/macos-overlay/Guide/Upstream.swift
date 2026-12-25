// Generated excerpts. See upstreams.json and THIRD_PARTY_NOTICES.txt.
import Foundation

// https://github.com/walidboulanouar/freefall/blob/5eacc6ac6225f3ae2a6d122ddeb70dbf8dff1f9d/app/Sources/FreefallCore/CommandBox.swift
enum PanelGeometry {
    /// `frame` moved the least to lie fully inside the visible frame; made
    /// smaller only when it is larger than the visible frame, keeping its top
    /// edge so the ask field stays at the top.
    public static func clamped(_ frame: CGRect, to v: CGRect) -> CGRect {
        let w = min(frame.width, v.width), h = min(frame.height, v.height)
        let x = min(max(frame.minX, v.minX), v.maxX - w)
        let top = min(max(frame.maxY, v.minY + h), v.maxY)
        return CGRect(x: x, y: top - h, width: w, height: h)
    }

    /// Window origin (bottom-left) of the floating command box: centred,
    /// `gap` under the top of the visible frame (the menu bar), and always
    /// fully inside it.
    public static func floatingOrigin(size: CGSize, visibleFrame v: CGRect, gap: CGFloat = 12) -> CGPoint {
        let want = CGRect(x: (v.midX - size.width / 2).rounded(), y: (v.maxY - size.height - gap).rounded(),
                          width: size.width, height: size.height)
        return clamped(want, to: v).origin
    }

    /// The visible frame of the display the floating box opens on: the one
    /// the pointer is on, else the first in `screens` (NSScreen.screens
    /// lists the primary display, the one at the origin, first). `screens`
    /// pairs each display's frame with its visible frame.
    public static func visibleFrame(at pointer: CGPoint, screens: [(frame: CGRect, visible: CGRect)]) -> CGRect? {
        // Every edge counts as on the display: NSEvent.mouseLocation can sit
        // on a top or right edge, which CGRect.contains leaves out. Where two
        // displays touch, the one listed first wins.
        let on = screens.first { s in
            s.frame.minX <= pointer.x && pointer.x <= s.frame.maxX && s.frame.minY <= pointer.y && pointer.y <= s.frame.maxY
        }
        return (on ?? screens.first)?.visible
    }
}

// https://github.com/Anil-matcha/open-skydive/blob/ccca46659947037fbd21566807e83c683329b83c/app/Sources/OpenSkydiveCore/DrawGeometry.swift
enum ArrowGeometry {
    /// An arrow that comes in from outside the element (up-left first, then
    /// the other corners) and stops just short of its edge.
    public static func arrowToElement(_ el: CGRect, bounds: CGRect?, reach: Double = 90) -> (CGPoint, CGPoint) {
        let c = CGPoint(x: el.midX, y: el.midY)
        let dirs: [(Double, Double)] = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        var start = CGPoint(x: el.minX - reach, y: el.minY - reach * 0.6)
        for (dx, dy) in dirs {
            let s = CGPoint(x: (dx < 0 ? el.minX : el.maxX) + dx * reach, y: (dy < 0 ? el.minY : el.maxY) + dy * reach * 0.6)
            if bounds.map({ $0.insetBy(dx: 12, dy: 12).contains(s) }) ?? true { start = s; break }
        }
        let end = edgePoint(of: el.insetBy(dx: -6, dy: -6), from: start, center: c)
        return (start, end)
    }

    /// Where the segment from `p` to the centre enters `r`.
    public static func edgePoint(of r: CGRect, from p: CGPoint, center c: CGPoint) -> CGPoint {
        let dx = p.x - c.x, dy = p.y - c.y
        guard dx != 0 || dy != 0 else { return c }
        let tx = dx == 0 ? Double.infinity : (r.width / 2) / abs(dx)
        let ty = dy == 0 ? Double.infinity : (r.height / 2) / abs(dy)
        let t = min(tx, ty, 1)
        return CGPoint(x: c.x + dx * t, y: c.y + dy * t)
    }
    /// Control point of a curved arrow (quadratic), bending to the side that
    /// points up the screen like the companion's flight; nil when straight.
    public static func arrowControl(from a: CGPoint, to b: CGPoint, straight: Bool = false) -> CGPoint? {
        if straight { return nil }
        let dx = b.x - a.x, dy = b.y - a.y
        let d = hypot(dx, dy)
        guard d > 1 else { return nil }
        var n = CGPoint(x: -dy / d, y: dx / d)
        if n.y > 0 || (n.y == 0 && n.x > 0) { n = CGPoint(x: -n.x, y: -n.y) }
        let bend = min(d * 0.2, 80)
        return CGPoint(x: (a.x + b.x) / 2 + n.x * bend, y: (a.y + b.y) / 2 + n.y * bend)
    }

    /// Direction (radians) the arrow head points: along the curve at its end.
    public static func headAngle(from a: CGPoint, to b: CGPoint, control: CGPoint?) -> Double {
        let from = control ?? a
        return atan2(b.y - from.y, b.x - from.x)
    }

    /// The two back corners of an arrow head at `tip`.
    public static func headCorners(tip: CGPoint, angle: Double, size: Double = 14) -> (CGPoint, CGPoint) {
        let spread = Double.pi / 7
        return (CGPoint(x: tip.x - cos(angle - spread) * size, y: tip.y - sin(angle - spread) * size),
                CGPoint(x: tip.x - cos(angle + spread) * size, y: tip.y - sin(angle + spread) * size))
    }
}

// https://github.com/pvasylets/DiveSky/blob/b47f58d1803210494dab5cf9ad069bfbcd09bb76/Sources/DiveSkyCore/Commands.swift
enum CommandParser {
    static func canonical(_ text: String) -> String {
        text.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}

// https://github.com/pvasylets/DiveSky/blob/b47f58d1803210494dab5cf9ad069bfbcd09bb76/Sources/DiveSkyCore/VoiceTurn.swift
enum VoiceStop {
    private static let stopRequest = WholePhrase(#"(?:(?:hey|wait|okay|ok|no|please|just|can you|could you|would you) ){0,3}(?:stop(?: (?:what(?:ever)? (?:you['’]re|you are) doing|all (?:actions|commands|tasks)|that|this|right there|there|everything|doing (?:it|that|this)|(?:the |this |that |the current )?(?:action|command|scroll|scrolling|movement|task|playback)))?|(?:cancel|abort)(?: (?:the whole thing|that|this|it|everything|(?:the |that |this |the current )?(?:action|task|operation|command|request)))?|hold (?:on|up|it)(?: (?:for )?(?:a|one) (?:sec|second|moment))?|pause (?:there|that|for a second)|never ?mind(?: that)?)(?: (?:please|now|right now|thanks|immediately)){0,2}"#)

    public static func isStop(_ text: String) -> Bool {
        let normalized = CommandParser.canonical(text)
            .trimmingCharacters(in: CharacterSet(charactersIn: ".!?, "))
        let words = normalized.replacingOccurrences(of: ", ", with: " ")
        if stopRequest.match(words) != nil || ["don’t do that stop", "don't do that stop", "do not do that stop"].contains(words) { return true }
        return ["stop that", "stop this", "stop scrolling", "please stop scrolling", "stop moving",
                "stop whatever you're doing", "stop whatever you’re doing", "stop what you're doing",
                "hold on", "hold it", "stop the action", "cancel this action", "cancel the action",
                "cancel the command", "cancel this", "never mind", "never mind that", "nevermind",
                "stop", "stop now", "please stop", "stop please", "cancel", "cancel that",
                "стоп", "остановись", "остановись пожалуйста", "пожалуйста остановись", "отмена",
                "отмени", "хватит", "прекрати", "всё стоп", "стоп сейчас", "останови выполнение",
                "cancel now", "stop listening", "please cancel", "abort", "stop everything",
                "zatrzymaj", "zatrzymaj się", "anuluj", "przerwij", "koniec", "proszę stop", "stop proszę"].contains(words)
    }
}

// https://github.com/pvasylets/DiveSky/blob/b47f58d1803210494dab5cf9ad069bfbcd09bb76/Sources/DiveSkyCore/WholePhrase.swift
enum PhraseRules {
/// A compiled, full-string rule. Patterns are source constants and cannot
/// be supplied by commands, window text or a model.
struct WholePhrase: Sendable {
    private let regex: NSRegularExpression

    init(_ pattern: StaticString) {
        do {
            regex = try NSRegularExpression(pattern: #"\A(?:"# + pattern.description + #")\z"#)
        } catch {
            preconditionFailure("Invalid phrase rule \(pattern)")
        }
    }

    func match(_ phrase: String) -> NSTextCheckingResult? {
        regex.firstMatch(in: phrase, range: NSRange(phrase.startIndex..., in: phrase))
    }

    func capture(_ phrase: String, index: Int = 1) -> String? {
        guard let result = match(phrase), index < result.numberOfRanges,
              let range = Range(result.range(at: index), in: phrase) else { return nil }
        return String(phrase[range])
    }
}
}

// https://github.com/owainlewis/skyfall/blob/d934fa9062916eaa71dc67441366d507ab904592/Sources/Skyfall/Commands.swift
enum CommandSafety {
    static func safe(_ text: String, limit: Int = 500) -> Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && text.utf8.count <= limit
            && !text.unicodeScalars.contains {
                CharacterSet.controlCharacters.contains($0) || CharacterSet.newlines.contains($0)
                    || $0.properties.generalCategory == .format
            }
    }
}
