"""Local counterfactual checks. No simulator, OCR model, network or new fixtures."""

import io
import json
import tarfile
import unittest
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw
from ink import HERE, NS, SOURCES, TEST, ink_image, sha, snapshots
from word_frames import bounds, render


def png_hash(image):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return sha(buf.getvalue())


class Inputs(unittest.TestCase):
    def test_ink_advance(self):
        def interrupted_stream():
            yield ET.fromstring(f'<trace xmlns="{NS[1:-1]}" id="0">3 3 0,4 5 70</trace>')
            self.fail("Looked for a future trace before emitting the first image")

        self.assertEqual(next(snapshots(interrupted_stream()))[:2], (70, 2))

    def test_truncated_ink(self):
        data = json.loads((HERE / "fixtures/manifest.json").read_text())
        count = points = 0
        with tarfile.open(SOURCES / "mathwriting-excerpt.tgz") as archive:
            for row in data["samples"]:
                name = f'mathwriting-2024-excerpt/test/{row["id"][3:]}.inkml'
                traces = ET.fromstring(archive.extractfile(name).read()).findall(NS + "trace")
                self.assertEqual(len(traces), len(row["frames"]))
                for i, event in enumerate(row["frames"], 1):
                    cut = ET.Element(NS + "ink")
                    cut.extend(traces[:i])
                    self.assertEqual(png_hash(ink_image(cut)), event["sha256"])
                    samples = traces[i - 1].text.split(",")
                    self.assertEqual(float(samples[-1].split()[-1]), event["at_ms"])
                    self.assertEqual(len(samples), event["points"])
                    points += len(samples)
                    count += 1
        self.assertEqual((len(data["samples"]), count, points), (24, 386, 9944))

    def test_future_pixels(self):
        frozen = json.loads((HERE / "words/manifest.json").read_text())
        test = {r["id"]: r for r in map(json.loads, TEST.read_text().splitlines())}
        source = json.loads((SOURCES / "annotations_test.json").read_text())
        pages = {r["file_name"]: r["id"] for r in source["images"]}
        checked = 0
        for sample in frozen["samples"]:
            row = test[sample["id"]]
            name = row["page"][3:]
            outlines = [a["segmentation"][0] for a in source["annotations"]
                        if a["image_id"] == pages[name] and a["category_id"] == 0
                        and a.get("group_id") == row["polygon_group"]]
            outlines.sort(key=lambda xy: min(xy[::2]))
            self.assertEqual(len(outlines), len(sample["frames"]))
            polygons = [list(zip(xy[::2], xy[1::2])) for xy in outlines]
            with Image.open(SOURCES / ("school-" + name)) as page:
                for i, event in enumerate(sample["frames"][:-1], 1):
                    # Replace every future word with magenta before any crop resampling.
                    left, top, right, bottom = bounds(page.size, polygons[:i])
                    small = page.crop((left, top, right, bottom)).convert("RGB")
                    draw = ImageDraw.Draw(small)
                    for future in polygons[i:]:
                        draw.polygon([(int(x) - left, int(y) - top) for x, y in future], fill="magenta")
                    shifted = [[(x - left, y - top) for x, y in p] for p in polygons[:i]]
                    output = render(small, shifted, final=False)
                    self.assertEqual(png_hash(output), event["sha256"], (row["id"], i))
                    checked += 1
        self.assertEqual((len(frozen["samples"]), checked), (18, 88))


if __name__ == "__main__":
    unittest.main()
