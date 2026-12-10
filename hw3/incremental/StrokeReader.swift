import CryptoKit
import UIKit

private struct Stroke: Decodable {
    let path: String
    let at_ms: Int
}

private struct Line: Decodable {
    let id, arm: String
    let frames: [Stroke]
}

private struct Replay: Decodable {
    let system: String
    let lines: [Line]
}

// Only the driver has the schedule. OCR sees one already delivered snapshot.
private struct Snapshot {
    let path: String
    let rev: Int
    let final: Bool
}

private typealias Record = [String: Any]
private let documents = URL.documentsDirectory
private func ms() -> Double { CACurrentMediaTime() * 1000 }

private func recognize(_ item: Snapshot, system: String, cold: Bool,
                       publish: @escaping (String) -> Void) -> Record {
    let start = ms()
    var load = 0.0
    if cold {
        precondition(loadGGUF(documents.appending(path: "decoder.gguf").path,
                              documents.appending(path: "vision.gguf").path, 96, false))
        load = ms() - start
    }
    var stats = Metrics()
    let state = StreamState(publish)
    let ok = withExtendedLifetime(state) {
        transcribe(item.path, system, !cold, &stats, Unmanaged.passUnretained(state).toOpaque()) {
            receiver, bytes, count in
            Unmanaged<StreamState>.fromOpaque(receiver!).takeUnretainedValue().append(bytes!, count: Int(count))
        }
    }
    precondition(ok && (!stats.cancelled || !item.final))
    let raw = String(decoding: state.bytes, as: UTF8.self)
    let final = stats.cancelled ? "" : markdown(raw)
    return ["rev": item.rev, "start_ms": start, "end_ms": ms(), "load_ms": load,
            "raw": raw, "markdown": final, "generated": stats.generated, "cancelled": stats.cancelled,
            "finish_reason": stats.cancelled ? "cancel" : (stats.stopped ? "stop" : "length"),
            "prefix": stats.prefix, "image_tokens": stats.image, "suffix": stats.suffix, "cached": stats.reused,
            "width": stats.width, "height": stats.height, "rgb_sha256": String(cString: stats.rgbHash),
            "decode_span_ms": 1000 * (stats.lastToken - stats.firstToken)]
}

final class StrokeReader: UIViewController {
    private let run = try! JSONDecoder().decode(Replay.self,
        from: Data(contentsOf: documents.appending(path: "run.json")))
    private let worker = DispatchQueue(label: "reader.inference", qos: .userInitiated)
    private let input = UIImageView()
    private let header = UILabel(), caption = UILabel(), output = UILabel(), status = UILabel()
    private var link: CADisplayLink!
    private var driver: DispatchSourceTimer?
    private var index = 0
    private var started = 0.0
    private var frames = [Record](), jobs = [Record](), ui = [Record]()
    private var update: Record?, sampled: Record?
    private var busy = false, ended = false, discarded = false
    private var pending: Snapshot?
    private var line: Line { run.lines[index] }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .systemGroupedBackground
        header.font = .systemFont(ofSize: 34, weight: .bold)
        caption.font = .monospacedSystemFont(ofSize: 18, weight: .medium)
        caption.textColor = .secondaryLabel
        input.contentMode = .scaleAspectFit
        input.heightAnchor.constraint(equalToConstant: 180).isActive = true
        input.backgroundColor = .white
        input.clipsToBounds = true
        input.layer.cornerRadius = 12
        output.font = .systemFont(ofSize: 29)
        output.numberOfLines = 0
        status.font = .monospacedDigitSystemFont(ofSize: 18, weight: .medium)
        status.textColor = .systemIndigo
        status.numberOfLines = 0
        let stack = UIStackView(arrangedSubviews: [header, caption, input, output, status])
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
        frames = []; jobs = []; ui = []
        ended = false
        output.text = ""
        input.image = nil
        header.text = line.arm == "live" ? "Распознавание по ходу письма" : "Распознавание готовой строки"
        caption.text = line.id
        status.text = index == 0 ? "Загрузка модели" : "Ожидание ввода"
        let origin = DispatchTime.now()
        started = ms()
        let timer = DispatchSource.makeTimerSource(flags: .strict, queue: .main)
        driver = timer
        timer.setEventHandler {
            let i = self.frames.count
            let final = i + 1 == self.line.frames.count
            self.arrive(self.line.frames[i], rev: i + 1, final: final)
            if final {
                self.driver?.cancel()
                self.driver = nil
            } else {
                self.driver?.schedule(deadline: origin + .milliseconds(self.line.frames[i + 1].at_ms))
            }
        }
        timer.schedule(deadline: origin + .milliseconds(line.frames[0].at_ms))
        timer.activate()
    }

    private func arrive(_ stroke: Stroke, rev: Int, final: Bool) {
        let t = ms()
        precondition(rev == frames.count + 1 && !ended)
        if final {
            ended = true
            if busy { cancelDraft(true) }
            output.textColor = .secondaryLabel
            if index > 0 { status.text = "Проверка всей строки" }
        }
        let file = documents.appending(path: stroke.path)
        let data = try! Data(contentsOf: file)
        input.image = UIImage(data: data)!
        let sha = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        frames.append(["rev": rev, "arrive_ms": t, "sha256": sha])
        caption.text = "\(line.id)   /   Кадр \(rev)"
        if final || line.arm == "live" {
            pending = Snapshot(path: file.path, rev: rev, final: final)
            dispatchLatest()
        }
    }

    // Never queue more than the latest received snapshot. Finish one draft even
    // while strokes arrive faster than OCR, but preempt it on the final event.
    private func dispatchLatest() {
        guard !busy, let item = pending else { return }
        busy = true
        pending = nil
        discarded = false
        cancelDraft(false)
        let dispatched = ms(), system = run.system, cold = index == 0
        worker.async {
            let result = recognize(item, system: system, cold: cold) { piece in
                DispatchQueue.main.async { self.show(item, piece, nil) }
            }
            DispatchQueue.main.async {
                if !(result["cancelled"] as! Bool) {
                    self.show(item, result["raw"] as! String, result["markdown"] as? String)
                }
                var job = result
                job["dispatch_ms"] = dispatched
                job["discarded_ui"] = self.discarded
                self.jobs.append(job)
                self.busy = false
                self.dispatchLatest()
            }
        }
    }

    private func show(_ item: Snapshot, _ piece: String, _ completed: String?) {
        guard !ended || item.final else { discarded = true; return }
        // Keep unconfirmed characters only while the new prefix agrees. Measure
        // the actual current-model output (piece) separately from displayed text.
        let old = output.text ?? ""
        let text = completed ?? (old.utf8.starts(with: piece.utf8) ? old : piece)
        let label = NSMutableAttributedString(string: text, attributes: [.foregroundColor: UIColor.secondaryLabel])
        let length = ((completed ?? piece) as NSString).length
        label.addAttribute(.foregroundColor, value: UIColor.label, range: NSRange(location: 0, length: length))
        output.attributedText = label
        if item.final {
            status.text = completed == nil ? "Проверка всей строки" : "Готово"
        } else {
            status.text = "Черновик по кадру \(item.rev)"
        }
        update = ["rev": item.rev, "piece": piece, "done": completed != nil, "sent_ms": ms()]
    }

    // Capture at most one UILabel value per refresh, then count presentation on
    // the following tick. Tokens overwritten within a frame get no display credit.
    @objc private func tick() {
        let t = ms()
        if var event = sampled {
            event["at_ms"] = t
            ui.append(event)
            sampled = nil
            if ended && (event["rev"] as! Int) == frames.count && (event["done"] as! Bool) {
                save()
                return
            }
        }
        if var event = update {
            event["text"] = output.text!
            event["sample_ms"] = t
            sampled = event
            update = nil
        }
    }

    private func save() {
        let row: Record = ["id": line.id, "arm": line.arm, "start_ms": started,
            "frames": frames, "jobs": jobs, "ui": ui, "load_ms": jobs[0]["load_ms"]!,
            "peak_bytes": lifetimePeak(), "active": view.window?.windowScene?.activationState == .foregroundActive]
        let data = try! JSONSerialization.data(withJSONObject: row, options: [.sortedKeys, .withoutEscapingSlashes])
        try! data.write(to: documents.appending(path: "\(index).json"), options: .atomic)
        index += 1
        if index < run.lines.count {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1) { self.start() }
        } else {
            link.invalidate()
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }
}
