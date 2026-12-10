# Проверка свободного письма системными жестами

[Тест XCUITest](InkPadUITests.swift) активирует установленную [«Строку»](../README.md) на выделенном iPad Pro 11″ 3-го поколения. Он рисует жестами на холсте без кнопки «Пример». Движок и веса работают в приложении. [Сводка Xcode](evidence/summary.json) подтверждает успешный тест на iOS Simulator 27.0. В [журнале памяти](evidence/memory.jsonl) минимум запаса 11,36 ГиБ, своп и Swapouts нулевые.

1. С [пустого холста](evidence/empty.png) два жеста по диагонали дали [букву X](evidence/two-strokes.png) в поле под рисунком.
2. Ещё два горизонтальных и один вертикальный штрих изменили [вывод на `$X=|$`](evidence/five-strokes.png). Вертикаль задумывалась как единица. Проверяю расположение и смену текста, точность ответа здесь не гарантирована.
3. После шестого штриха в статусе «Черновик» нажал «Отменить». Снова пять штрихов, [снимок после отмены](evidence/undone.png) побайтно совпал с предыдущим.
4. Ещё раз добавил шестой штрих и в статусе «Черновик» нажал «Очистить». Через три секунды статус «Можно писать», текст пуст, [снимок](evidence/cleared.png) побайтно совпал с исходным. Запоздалый результат не появился.

## Повтор

На запущенном выделенном профиле с установленным приложением нужен пустой холст. Тест прекращается при обнаружении уже начатой записи. Запускать из корня проекта в Bash. Каталог для результатов должен быть новым.

```bash
set -eu
out=$(mktemp -d "$PWD/.local/inkpad-ui.XXXXXX")
cp -R hw3/inkpad/UITests/InkPadUITests.xcodeproj hw3/inkpad/UITests/InkPadUITests.swift "$out/"
udid=6CDC58F5-CC64-44FF-8461-E04387ECF5D5
args=(-project "$out/InkPadUITests.xcodeproj" -scheme InkPadUITests
      -destination "platform=iOS Simulator,id=$udid" -derivedDataPath "$out/DerivedData"
      -parallel-testing-enabled NO -maximum-concurrent-test-simulator-destinations 1
      -jobs 1 -disableAutomaticPackageResolution -skipPackageUpdates)
.venv/bin/python hw2/mac_guard.py "$out/build.jsonl" xcodebuild build-for-testing "${args[@]}"
.venv/bin/python hw2/mac_guard.py "$out/memory.jsonl" xcodebuild test-without-building "${args[@]}" -resultBundlePath "$out/test.xcresult"
xcrun xcresulttool get test-results summary --path "$out/test.xcresult"
xcrun xcresulttool export attachments --path "$out/test.xcresult" --output-path "$out/screens"
```

Снимки выгружены из XCResult и переименованы. Их побайтное совпадение относится к этому запуску, при повторе может измениться время в строке состояния.
