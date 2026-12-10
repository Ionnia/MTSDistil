import UIKit

private let blue = UIColor(red: 0.15, green: 0.31, blue: 0.82, alpha: 1)
private let navy = UIColor(red: 0.06, green: 0.11, blue: 0.21, alpha: 1)
private let muted = UIColor(red: 0.35, green: 0.40, blue: 0.5, alpha: 1)
private let green = UIColor(red: 0.0, green: 0.42, blue: 0.31, alpha: 1)
private let storage = URL.documentsDirectory
private let smoke = ProcessInfo.processInfo.arguments.contains("--verify-example")

// One worker owns the model, prefix KV and temporary PNG. Its only cross-thread
// mutation is the atomic cancellation flag from Engine.cpp.
private final class Recognizer {
    private let system = try! String(contentsOf: Bundle.main.url(forResource: "system", withExtension: "txt")!,
                                     encoding: .utf8)
    private var cached = false

    func read(_ ink: Ink, publish: @escaping (String) -> Void) -> (String, Metrics)? {
        let file = FileManager.default.temporaryDirectory.appending(path: "current-ink.png")
        defer { try? FileManager.default.removeItem(at: file) }
        do { try ink.png().write(to: file, options: .atomic) } catch { return nil }
        let state = StreamState(publish)
        var stats = Metrics()
        let ok = withExtendedLifetime(state) {
            transcribe(file.path, system, cached, &stats, Unmanaged.passUnretained(state).toOpaque()) {
                receiver, ptr, count in
                Unmanaged<StreamState>.fromOpaque(receiver!).takeUnretainedValue().append(ptr!, count: Int(count))
            }
        }
        // Never assume a cancelled first request has produced a valid prefix.
        cached = ok && (cached || !stats.cancelled)
        guard ok else { return nil }
        return (markdown(String(decoding: state.bytes, as: UTF8.self)), stats)
    }
}

private func label(_ text: String, _ size: CGFloat, _ weight: UIFont.Weight = .medium) -> UILabel {
    let v = UILabel()
    v.text = text
    v.textColor = navy
    v.font = .systemFont(ofSize: size, weight: weight)
    v.adjustsFontSizeToFitWidth = true
    v.minimumScaleFactor = 0.65
    return v
}

private func button(_ id: String, _ title: String, _ symbol: String) -> UIButton {
    var config = UIButton.Configuration.tinted()
    config.image = UIImage(systemName: symbol)
    config.imagePadding = 8
    config.attributedTitle = AttributedString(title, attributes: AttributeContainer([.font: UIFont.systemFont(ofSize: 19, weight: .semibold)]))
    config.baseForegroundColor = blue
    config.cornerStyle = .capsule
    config.contentInsets = .init(top: 12, leading: 17, bottom: 12, trailing: 17)
    let v = UIButton(configuration: config)
    v.accessibilityIdentifier = "ink." + id
    return v
}

private func horizontal(_ children: [UIView]) -> UIStackView {
    let stack = UIStackView(arrangedSubviews: children)
    stack.axis = .horizontal
    stack.alignment = .center
    stack.spacing = 12
    return stack
}

final class InkPad: UIViewController {
    private let canvas = InkCanvas()
    private let hint = label("Напишите одну строку", 30, .semibold)
    private let help = label("Удерживайте кнопку мыши и ведите по полю", 19, .regular)
    private let output = UITextView()
    private let empty = label("Здесь появится текст или формула LaTeX", 22, .regular)
    private let status = label("Загрузка модели…", 20, .semibold)
    private let indicator = UIView()
    private let undo = button("undo", "Отменить", "arrow.uturn.backward")
    private let clear = button("clear", "Очистить", "eraser")
    private let example = button("example", "Пример", "scribble")
    private let copyText = button("copy", "", "doc.on.doc")
    private let worker = DispatchQueue(label: "ink.ocr", qos: .userInitiated)
    private let recognizer = Recognizer()
    private var ready = false, loading = true
    private var revision = 0, generation = 0
    private var running: Int?
    private var pending = false
    private var debounce: DispatchWorkItem?, pause: DispatchWorkItem?

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = UIColor(red: 0.947, green: 0.957, blue: 0.979, alpha: 1)
        view.tintColor = blue
        let mark = UIImageView(image: UIImage(systemName: "pencil.line",
            withConfiguration: UIImage.SymbolConfiguration(pointSize: 32, weight: .semibold)))
        mark.tintColor = blue
        indicator.layer.cornerRadius = 5
        indicator.backgroundColor = .systemOrange
        status.accessibilityIdentifier = "ink.status"
        status.textColor = muted
        let title = horizontal([mark, label("Строка", 36, .bold), UIView(), indicator, status])
        let actions = horizontal([undo, clear, UIView(), example])
        let card = UIView()
        card.layer.cornerRadius = 24
        card.layer.cornerCurve = .continuous
        card.backgroundColor = .white
        let heading = horizontal([label("Распознанный текст", 24, .semibold), UIView(), copyText])
        copyText.accessibilityLabel = "Скопировать результат"
        output.accessibilityIdentifier = "ink.output"
        output.isEditable = false
        output.isSelectable = true
        output.backgroundColor = .clear
        output.textContainerInset = .zero
        output.textContainer.lineFragmentPadding = 0
        output.font = .systemFont(ofSize: 29)
        output.textColor = navy
        empty.textColor = muted
        hint.textColor = muted
        help.textColor = muted
        for v in [hint, help, empty] { v.isUserInteractionEnabled = false }
        let area = view.safeAreaLayoutGuide
        for v in [title, canvas, actions, card] {
            v.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(v)
            v.leadingAnchor.constraint(equalTo: area.leadingAnchor, constant: 28).isActive = true
            v.trailingAnchor.constraint(equalTo: area.trailingAnchor, constant: -28).isActive = true
        }
        for v in [heading, output, empty] {
            v.translatesAutoresizingMaskIntoConstraints = false
            card.addSubview(v)
        }
        for v in [hint, help] {
            v.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(v)
            v.centerXAnchor.constraint(equalTo: canvas.centerXAnchor).isActive = true
            v.widthAnchor.constraint(lessThanOrEqualTo: canvas.widthAnchor, constant: -28).isActive = true
        }
        NSLayoutConstraint.activate([
            indicator.widthAnchor.constraint(equalToConstant: 10),
            indicator.heightAnchor.constraint(equalToConstant: 10),
            title.topAnchor.constraint(equalTo: area.topAnchor, constant: 20),
            title.heightAnchor.constraint(equalToConstant: 52),
            canvas.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 20),
            actions.topAnchor.constraint(equalTo: canvas.bottomAnchor, constant: 16),
            actions.heightAnchor.constraint(equalToConstant: 52),
            card.topAnchor.constraint(equalTo: actions.bottomAnchor, constant: 22),
            card.bottomAnchor.constraint(equalTo: area.bottomAnchor, constant: -24),
            card.heightAnchor.constraint(equalTo: area.heightAnchor, multiplier: 0.32),
            heading.topAnchor.constraint(equalTo: card.topAnchor, constant: 16),
            heading.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 24),
            heading.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -20),
            output.topAnchor.constraint(equalTo: heading.bottomAnchor, constant: 16),
            output.leadingAnchor.constraint(equalTo: heading.leadingAnchor),
            output.trailingAnchor.constraint(equalTo: heading.trailingAnchor),
            output.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -18),
            empty.topAnchor.constraint(equalTo: output.topAnchor),
            empty.leadingAnchor.constraint(equalTo: output.leadingAnchor),
            empty.trailingAnchor.constraint(lessThanOrEqualTo: output.trailingAnchor),
            hint.bottomAnchor.constraint(equalTo: canvas.centerYAnchor, constant: -4),
            help.topAnchor.constraint(equalTo: hint.bottomAnchor, constant: 9)
        ])
        undo.addAction(UIAction { [weak self] _ in self?.reset(undo: true) }, for: .touchUpInside)
        clear.addAction(UIAction { [weak self] _ in self?.reset(undo: false) }, for: .touchUpInside)
        example.addAction(UIAction { [weak self] _ in self?.canvas.example() }, for: .touchUpInside)
        copyText.addAction(UIAction { [weak self] _ in UIPasteboard.general.string = self?.output.text }, for: .touchUpInside)
        canvas.changed = { [weak self] in self?.changed() }
        changed()
        worker.async {
            let loaded = loadGGUF(storage.appending(path: "decoder.gguf").path,
                                  storage.appending(path: "vision.gguf").path, 96, false)
            DispatchQueue.main.async {
                self.loading = false
                self.ready = loaded
                if !loaded { self.show("Ошибка загрузки", .systemRed); return }
                if self.canvas.count == 0 { self.show("Можно писать", green) }
                self.startPending()
                if smoke {
                    self.view.layoutIfNeeded()
                    self.example.sendActions(for: .touchUpInside)
                }
            }
        }
    }

    private func show(_ text: String, _ color: UIColor) {
        status.text = text
        status.textColor = color
        indicator.backgroundColor = color
    }

    private func display(_ text: String, draft: Bool) {
        output.textColor = draft ? muted : navy
        output.text = text
        empty.isHidden = !text.isEmpty
        copyText.isEnabled = !draft && !text.isEmpty
    }

    private func reset(undo: Bool) {
        generation += 1
        if running != nil { cancelDraft(true) }
        display("", draft: false)
        if undo { canvas.undo() } else { canvas.clear() }
    }

    private func changed() {
        revision += 1
        let rev = revision
        debounce?.cancel()
        pause?.cancel()
        pending = false
        let blank = canvas.count == 0
        hint.isHidden = !blank
        help.isHidden = !blank
        undo.isEnabled = !blank && !canvas.drawing
        clear.isEnabled = !blank
        example.isEnabled = blank
        if blank {
            generation += 1
            if running != nil { cancelDraft(true) }
            display("", draft: false)
            if ready { show("Можно писать", green) }
            return
        }
        if !ready && !loading { return }
        if ready { show(output.text.isEmpty ? "Распознаю…" : "Черновик", blue) }
        output.textColor = muted
        copyText.isEnabled = false
        guard !canvas.drawing else { return }
        // While writing, finish a draft and retain at most one newer revision.
        // A pause gives the last complete snapshot priority over a stale job.
        let schedule = DispatchWorkItem { [weak self] in
            guard let self, self.revision == rev else { return }
            self.pending = true
            self.startPending()
        }
        debounce = schedule
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(100), execute: schedule)
        let priority = DispatchWorkItem { [weak self] in
            guard let self, self.revision == rev, let active = self.running, active != rev else { return }
            cancelDraft(true)
        }
        pause = priority
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(430), execute: priority)
    }

    private func startPending() {
        guard ready, pending, running == nil, !canvas.drawing, canvas.count > 0 else { return }
        pending = false
        let rev = revision, session = generation, ink = canvas.ink
        running = rev
        cancelDraft(false)
        show(output.text.isEmpty ? "Распознаю…" : "Черновик", blue)
        worker.async {
            let result = self.recognizer.read(ink) { part in
                DispatchQueue.main.async {
                    guard session == self.generation, self.running == rev else { return }
                    if !self.output.text.hasPrefix(part) { self.display(part, draft: true) }
                    self.show("Черновик", blue)
                }
            }
            DispatchQueue.main.async {
                self.running = nil
                defer { self.startPending() }
                guard session == self.generation else { return }
                guard let (text, stats) = result else {
                    if rev == self.revision { self.show("Ошибка чтения", .systemRed) }
                    return
                }
                if stats.cancelled { return }
                let current = rev == self.revision
                self.display(text, draft: !current || !stats.stopped)
                if !current { self.show("Черновик", blue) }
                else if text.isEmpty { self.show("Нет текста", muted) }
                else if !stats.stopped { self.show("Неполный ответ", muted) }
                else { self.show("Готово", green) }
                if smoke && current {
                    let data: [String: Any] = ["text": text, "strokes": ink.lines.count, "prefix": stats.prefix,
                        "image": stats.image, "stop": stats.stopped, "generated": stats.generated,
                        "padded_rgb_sha256": String(cString: stats.rgbHash)]
                    try! JSONSerialization.data(withJSONObject: data, options: .sortedKeys)
                        .write(to: storage.appending(path: "example-result.json"), options: .atomic)
                }
            }
        }
    }
}
