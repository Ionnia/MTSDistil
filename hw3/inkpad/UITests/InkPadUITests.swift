import XCTest

final class InkPadUITests: XCTestCase {
    @MainActor
    func testInkAndRecognition() throws {
        continueAfterFailure = false
        let app = XCUIApplication(bundleIdentifier: "edu.hse.mtsdistil.InkPad")
        app.activate()
        let fields = app.descendants(matching: .any)
        let canvas = fields["ink.canvas"]
        let status = fields["ink.status"]
        let output = fields["ink.output"]
        let undo = app.buttons["ink.undo"]
        let clear = app.buttons["ink.clear"]

        func wait(_ label: String) {
            XCTAssertTrue(status.wait(for: \.label, toEqual: label, timeout: 30))
        }
        func strokes(_ count: Int) {
            XCTAssertEqual(canvas.value as? String, String(count))
        }
        func text() -> String { output.value as? String ?? "" }
        func record(_ name: String) {
            let shot = XCTAttachment(screenshot: app.screenshot())
            shot.name = name
            shot.lifetime = .keepAlways
            add(shot)
            print("INK \(name) strokes=\(canvas.value ?? "?") status=\(status.label) output=\(text())")
        }
        func draw(_ x: CGFloat, _ y: CGFloat, _ x2: CGFloat, _ y2: CGFloat) {
            let start = canvas.coordinate(withNormalizedOffset: CGVector(dx: x, dy: y))
            let end = canvas.coordinate(withNormalizedOffset: CGVector(dx: x2, dy: y2))
            start.press(forDuration: 0.08, thenDragTo: end, withVelocity: .slow, thenHoldForDuration: 0)
        }

        XCTAssertTrue(canvas.waitForExistence(timeout: 10))
        XCTAssertTrue(canvas.isHittable)
        strokes(0) // Refuse to overwrite existing handwriting.
        wait("Можно писать")
        XCTAssertEqual(text(), "")
        record("empty")

        draw(0.33, 0.35, 0.43, 0.65)
        draw(0.43, 0.35, 0.33, 0.65)
        wait("Готово")
        strokes(2)
        XCTAssertTrue(output.exists)
        XCTAssertGreaterThanOrEqual(output.frame.minY, canvas.frame.maxY)
        let first = text()
        XCTAssertFalse(first.isEmpty)
        record("two strokes")

        draw(0.48, 0.45, 0.56, 0.45)
        draw(0.48, 0.55, 0.56, 0.55)
        draw(0.62, 0.31, 0.62, 0.66)
        wait("Готово")
        strokes(5)
        XCTAssertFalse(text().isEmpty)
        XCTAssertNotEqual(text(), first)
        record("five strokes")

        draw(0.69, 0.38, 0.73, 0.64)
        print("INK before undo: \(status.label)")
        undo.tap()
        wait("Готово")
        strokes(5)
        record("undone")

        draw(0.69, 0.38, 0.73, 0.64)
        print("INK before clear: \(status.label)")
        clear.tap()
        wait("Можно писать")
        strokes(0)
        XCTAssertEqual(text(), "")
        Thread.sleep(forTimeInterval: 3)
        strokes(0)
        XCTAssertEqual(status.label, "Можно писать")
        XCTAssertEqual(text(), "")
        record("cleared")
    }
}
