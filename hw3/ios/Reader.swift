import UIKit

@main
final class Application: UIResponder, UIApplicationDelegate {
    func application(_ application: UIApplication, configurationForConnecting session: UISceneSession,
                     options: UIScene.ConnectionOptions) -> UISceneConfiguration {
        let config = UISceneConfiguration(name: "Reader", sessionRole: session.role)
        config.delegateClass = ReaderScene.self
        return config
    }
}

final class ReaderScene: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?
    func scene(_ scene: UIScene, willConnectTo session: UISceneSession, options: UIScene.ConnectionOptions) {
        let window = UIWindow(windowScene: scene as! UIWindowScene)
        #if INK_PAD
        window.rootViewController = InkPad()
        #elseif STROKE_REPLAY
        window.rootViewController = StrokeReader()
        #else
        window.rootViewController = Reader()
        #endif
        self.window = window
        window.makeKeyAndVisible()
    }
}

private struct Run: Decodable {
    let profile: String
    let gpu, cache: Bool
    let budget: Int32
    let system: String
    let images: [String]
}

private let folder = URL.documentsDirectory
private func now() -> Double { CACurrentMediaTime() }

// Keep partial UTF-8 bytes between tokens. Never show an incomplete code point.
final class StreamState {
    var bytes = Data()
    let publish: (String) -> Void
    init(_ publish: @escaping (String) -> Void) { self.publish = publish }

    func append(_ ptr: UnsafePointer<CChar>, count: Int) {
        bytes.append(UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt8.self), count: count)
        if let text = String(data: bytes, encoding: .utf8),
           !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { publish(text) }
    }
}

private func infer(_ run: Run, _ image: String, index: Int, started: Double,
                   publish: @escaping (String) -> Void) -> [String: Any] {
    var load = 0.0
    if index == 0 {
        let before = now()
        precondition(loadGGUF(folder.appending(path: "decoder.gguf").path,
                              folder.appending(path: "vision.gguf").path, run.budget, run.gpu))
        load = now() - before
    }
    var stats = Metrics()
    let state = StreamState(publish)
    let success = withExtendedLifetime(state) {
        transcribe(folder.appending(path: image + ".png").path, run.system, run.cache && index > 1,
                   &stats, Unmanaged.passUnretained(state).toOpaque()) { receiver, ptr, count in
            Unmanaged<StreamState>.fromOpaque(receiver!).takeUnretainedValue().append(ptr!, count: Int(count))
        }
    }
    precondition(success)
    let text = String(decoding: state.bytes, as: UTF8.self)
    return ["profile": run.profile, "image": image, "cold": index == 0, "load_s": load,
            "prediction": text, "generated": stats.generated, "prefix": stats.prefix,
            "image_tokens": stats.image, "suffix": stats.suffix, "cached": stats.reused,
            "decode_span_s": stats.lastToken - stats.firstToken, "generation_s": now()-started,
            "finish_reason": stats.stopped ? "stop" : "length"]
}

// Same single-line Markdown rules as hw3/replay.py. The checker replays every result in Python.
func markdown(_ raw: String) -> String {
    let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).precomposedStringWithCanonicalMapping
    if s.contains("\n") || s.contains("`") || s.contains(#"\$"#) { return s }
    if s.hasPrefix("$$"), s.hasSuffix("$$"), s.count > 4 {
        let middle = s.dropFirst(2).dropLast(2).trimmingCharacters(in: .whitespacesAndNewlines)
        if !middle.isEmpty && !middle.contains("$") { return "$" + middle + "$" }
    }
    if s.contains("$") { return s }
    if s.contains(#"\("#) || s.contains(#"\)"#) {
        let regex = try! NSRegularExpression(pattern: #"\\\(([^$\n]*?)\\\)"#)
        let matches = regex.matches(in: s, range: NSRange(s.startIndex..., in: s))
        guard matches.count == s.components(separatedBy: #"\("#).count-1,
              matches.count == s.components(separatedBy: #"\)"#).count-1 else { return s }
        var result = s
        for m in matches.reversed() {
            let body = (s as NSString).substring(with: m.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
            if body.isEmpty { return s }
            result = (result as NSString).replacingCharacters(in: m.range, with: "$" + body + "$")
        }
        return result
    }
    let signs = CharacterSet(charactersIn: "=<>")
    if s.range(of: #"^[A-Za-z0-9\s.,+*/^_=(){}\[\]<>|∠°α-ωΑ-Ω∀∈⊆∪∩√−×·~→-]+$"#, options: .regularExpression) != nil,
       s.rangeOfCharacter(from: signs) != nil,
       s.range(of: #"[A-Za-z]{4,}"#, options: .regularExpression) == nil,
       s.split(omittingEmptySubsequences: false, whereSeparator: {"=<>".contains($0)})
        .filter({!$0.isEmpty}).allSatisfy({ $0.contains(where: {$0.isLetter || $0.isNumber}) }),
       !("=<>".contains(s.first!) || "=<>".contains(s.last!)) {
        return "$" + s + "$"
    }
    return s
}

private final class Reader: UIViewController {
    private let input = UIImageView()
    private let header = UILabel(), caption = UILabel(), output = UILabel(), timing = UILabel()
    private let worker = DispatchQueue(label: "reader.inference", qos: .userInitiated)
    private let run = try! JSONDecoder().decode(Run.self, from: Data(contentsOf: folder.appending(path: "run.json")))
    private var link: CADisplayLink!
    private var started = 0.0, first = 0.0
    private var frame = 0, firstFrame = 0, lastFrame = 0, index = 0, updates = 0
    private var firstText = ""
    private var record = [String: Any]()

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemGroupedBackground
        input.contentMode = .scaleAspectFit
        input.heightAnchor.constraint(equalToConstant: 180).isActive = true
        input.backgroundColor = .white
        input.clipsToBounds = true
        input.layer.cornerRadius = 12
        header.font = .systemFont(ofSize: 34, weight: .bold)
        header.text = "Распознавание строки"
        caption.font = .monospacedSystemFont(ofSize: 18, weight: .medium)
        caption.textColor = .secondaryLabel
        output.font = .systemFont(ofSize: 29)
        output.numberOfLines = 0
        timing.font = .monospacedDigitSystemFont(ofSize: 17, weight: .medium)
        timing.textColor = .systemIndigo
        let stack = UIStackView(arrangedSubviews: [header, caption, input, output, timing])
        stack.axis = .vertical
        stack.spacing = 24
        stack.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(stack)
        NSLayoutConstraint.activate([stack.centerYAnchor.constraint(equalTo: view.centerYAnchor),
            stack.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 44),
            stack.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -44)])
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        guard link == nil else { return }
        UIApplication.shared.isIdleTimerDisabled = true
        link = CADisplayLink(target: self, selector: #selector(tick))
        link.add(to: .main, forMode: .common)
        start()
    }

    private func start() {
        let image = run.images[index]
        firstFrame = 0; lastFrame = 0; updates = 0; first = 0; firstText = ""
        output.text = "…"
        caption.text = "\(run.profile)   /   \(image)"
        timing.text = index == 0 ? "Загрузка весов" : "Строка \(index) из \(run.images.count-1)"
        let t = now()
        started = t
        input.image = UIImage(contentsOfFile: folder.appending(path: image + ".png").path)
        worker.async { [run, index] in
            let row = infer(run, image, index: index, started: t) { text in
                DispatchQueue.main.async {
                    self.output.text = text
                    self.updates += 1
                    if self.firstFrame == 0 {
                        self.firstText = text
                        self.firstFrame = self.frame + 2
                    }
                }
            }
            let final = markdown(row["prediction"] as! String)
            DispatchQueue.main.async {
                self.record = row
                self.record["markdown"] = final
                self.output.text = final
                self.timing.text = "Готово"
                self.lastFrame = self.frame + 2
            }
        }
    }

    // Allow one frame for UIKit commit, then observe the next display-link callback.
    // This is an app-side proxy for presentation, not a hardware display timestamp.
    @objc private func tick() {
        frame += 1
        if frame == firstFrame { first = now()-started }
        guard lastFrame == frame else { return }
        record["final_s"] = now()-started
        record["first_s"] = first
        record["first_piece"] = firstText
        record["updates"] = updates
        record["peak_bytes"] = lifetimePeak()
        record["active"] = view.window?.windowScene?.activationState == .foregroundActive
        let data = try! JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .withoutEscapingSlashes])
        try! data.write(to: folder.appending(path: "\(index).json"), options: .atomic)
        index += 1
        if index < run.images.count {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { self.start() }
        } else {
            link.invalidate()
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }
}
