import UIKit

// Points stay in ink coordinates. Resizing the view changes only the viewport.
struct Ink {
    var lines = [[CGPoint]]()
    var width: CGFloat = 4

    var box: CGRect {
        lines.joined().reduce(CGRect.null) { $0.union(CGRect(origin: $1, size: .zero)) }
    }

    func paint(_ context: CGContext) {
        context.setLineWidth(width)
        context.setLineCap(.round)
        context.setLineJoin(.round)
        context.setStrokeColor(UIColor.black.cgColor)
        context.setFillColor(UIColor.black.cgColor)
        for line in lines {
            guard let first = line.first, let last = line.last else { continue }
            if line.count == 1 {
                context.fillEllipse(in: CGRect(origin: first, size: .zero).insetBy(dx: -width/2, dy: -width/2))
                continue
            }
            context.move(to: first)
            var previous = first
            for point in line.dropFirst() {
                let middle = CGPoint(x: (previous.x + point.x)/2, y: (previous.y + point.y)/2)
                context.addQuadCurve(to: middle, control: previous)
                previous = point
            }
            context.addLine(to: last)
            context.strokePath()
        }
    }

    // Exclude the visual guide, hints and screen margins. Use a white, opaque
    // crop and preserve the pen width instead of stretching the bitmap.
    func png() -> Data {
        let area = box.insetBy(dx: -2*width, dy: -2*width).integral
        let format = UIGraphicsImageRendererFormat()
        format.opaque = true
        format.scale = min(2, 2200 / area.width, 1024 / area.height)
        format.preferredRange = .standard
        return UIGraphicsImageRenderer(size: area.size, format: format).pngData { renderer in
            let c = renderer.cgContext
            c.setFillColor(UIColor.white.cgColor)
            c.fill(CGRect(origin: .zero, size: area.size))
            c.translateBy(x: -area.minX, y: -area.minY)
            paint(c)
        }
    }
}

final class InkCanvas: UIView {
    private(set) var ink = Ink()
    private var viewport = CGAffineTransform.identity
    private var lastSize = CGSize.zero
    private var pen: UITouch?
    var changed: (() -> Void)?
    var drawing: Bool { pen != nil }
    var count: Int { ink.lines.count }

    override init(frame: CGRect) {
        super.init(frame: frame)
        backgroundColor = .white
        layer.cornerRadius = 24
        layer.cornerCurve = .continuous
        clipsToBounds = true
        layer.borderWidth = 1
        layer.borderColor = UIColor(white: 0.89, alpha: 1).cgColor
        contentMode = .redraw
        isAccessibilityElement = true
        accessibilityIdentifier = "ink.canvas"
        accessibilityLabel = "Поле для письма"
        accessibilityValue = "0"
        accessibilityTraits = [.allowsDirectInteraction]
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layoutSubviews() {
        super.layoutSubviews()
        if bounds.size != lastSize && !drawing {
            lastSize = bounds.size
            fit()
        }
    }

    private func fit() {
        viewport = .identity
        if count > 0 && !bounds.isEmpty {
            let box = ink.box.insetBy(dx: -12, dy: -12)
            let scale = min(1, bounds.width/box.width, bounds.height/box.height)
            viewport = CGAffineTransform(translationX: bounds.midX, y: bounds.midY)
                .scaledBy(x: scale, y: scale).translatedBy(x: -box.midX, y: -box.midY)
        }
        setNeedsDisplay()
    }

    func clear() {
        pen = nil
        ink = Ink()
        fit()
        notify()
    }

    func undo() {
        guard count > 0 else { return }
        pen = nil
        ink.lines.removeLast()
        if count == 0 { fit() }
        notify()
    }

    func example() {
        let file = Bundle.main.url(forResource: "example", withExtension: "json")!
        let raw = try! JSONDecoder().decode([[CGPoint]].self, from: Data(contentsOf: file))
        let box = Ink(lines: raw).box
        let scale = min(bounds.width * 0.78 / box.width, bounds.height * 0.52 / box.height)
        ink = Ink(lines: raw.map { $0.map { CGPoint(x: $0.x * scale, y: $0.y * scale) } })
        fit()
        notify()
    }

    private func notify() {
        accessibilityValue = String(count)
        setNeedsDisplay()
        changed?()
    }

    override func draw(_ rect: CGRect) {
        guard let c = UIGraphicsGetCurrentContext() else { return }
        c.saveGState()
        c.setStrokeColor(UIColor(red: 0.83, green: 0.87, blue: 0.95, alpha: 1).cgColor)
        c.setLineDash(phase: 0, lengths: [6, 6])
        c.setLineWidth(1.25)
        c.move(to: CGPoint(x: 26, y: bounds.height * 0.68))
        c.addLine(to: CGPoint(x: bounds.width - 26, y: bounds.height * 0.68))
        c.strokePath()
        c.restoreGState()
        c.concatenate(viewport)
        ink.paint(c)
    }

    private func point(_ touch: UITouch) -> CGPoint {
        let p = touch.location(in: self)
        return CGPoint(x: min(max(p.x, 0), bounds.width), y: min(max(p.y, 0), bounds.height))
            .applying(viewport.inverted())
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard pen == nil, let touch = touches.first else { return }
        pen = touch
        ink.lines.append([point(touch)])
        notify()
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = pen, touches.contains(touch) else { return }
        for sample in event?.coalescedTouches(for: touch) ?? [touch] {
            let p = point(sample), last = ink.lines[count-1].last!
            if hypot(p.x-last.x, p.y-last.y) > 0.5 { ink.lines[count-1].append(p) }
        }
        setNeedsDisplay()
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = pen, touches.contains(touch) else { return }
        touchesMoved(touches, with: event)
        pen = nil
        notify()
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let touch = pen, touches.contains(touch) else { return }
        pen = nil
        ink.lines.removeLast()
        notify()
    }
}
