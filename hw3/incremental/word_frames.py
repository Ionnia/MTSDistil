"""Synthetic word arrivals on the public photographs. No real pen trajectories or timing."""

from collections import defaultdict
import json
import math

from PIL import Image, ImageChops, ImageDraw
from ink import HERE, SOURCES, add_sample, clean, frame, require, run, selected, sha

WORD_MS = 1500


def bounds(size, polygons):
    xs, ys = zip(*(p for polygon in polygons for p in polygon))
    return (max(0, math.floor(min(xs)) - 2), max(0, math.floor(min(ys)) - 2),
            min(size[0], math.ceil(max(xs)) + 2), min(size[1], math.ceil(max(ys)) + 2))


def mask(rect, polygons):
    l, t, r, b = rect
    pixels = Image.new("1", (r - l, b - t))
    draw = ImageDraw.Draw(pixels)
    for polygon in polygons:
        draw.polygon([(int(x) - l, int(y) - t) for x, y in polygon], fill=1)
    return pixels


def overlaps(size, polygons):
    # Eligibility check on annotations only. These bounds never enter an OCR input.
    rect = bounds(size, polygons)
    layers = [mask(rect, [p]) for p in polygons]
    return [[i + 1, j + 1] for j, layer in enumerate(layers) for i in range(j)
            if ImageChops.logical_and(layers[i], layer).getbbox()]


def render(page, visible, final):
    rect = bounds(page.size, visible)
    image = page.crop(rect).convert("RGB")
    if not final:
        # Mask BEFORE downsampling. Invisible pixels must not bleed into visible neighbours.
        white = Image.new("RGB", image.size, "white")
        white.paste(image, mask=mask(rect, visible))
        image = white
    # The explicit end-of-line event restores the complete original HW2 crop and its background.
    image.thumbnail((1500, 180))
    return image


def word_data():
    """Reconstruct the separate simulated word reveal test from local School Notebooks RU data."""
    source = (SOURCES / "annotations_test.json").read_bytes()
    data = json.loads(source)
    pages = {p["file_name"]: p["id"] for p in data["images"]}
    groups = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] == 0 and "group_id" in a:
            groups[a["image_id"], a["group_id"]].append(a)
    samples, files, excluded = [], {}, {}
    for row in selected("text"):
        key, page_name = row["id"], row["page"].removeprefix("ru-")
        group = groups[pages[page_name], row["polygon_group"]]
        words = sorted(group, key=lambda w: min(w["segmentation"][0][::2]))
        require(" ".join(clean(w["attributes"]["translation"]) for w in words) == row["reference"], key)
        polygons = []
        for word in words:
            xy, = word["segmentation"]
            polygons.append(list(zip(xy[::2], xy[1::2], strict=True)))
        path = SOURCES / ("school-" + page_name)
        with Image.open(path) as page:
            collisions = overlaps(page.size, polygons)
            if collisions:
                excluded[key] = collisions
                continue
            frames, visible = [], []
            for index, polygon in enumerate(polygons, 1):
                visible.append(polygon)
                image = render(page, visible, final=index == len(polygons))
                frames.append(frame(key, index, index * WORD_MS, image))
        samples.append(add_sample(row, frames, "text", photo_sha256=sha(path.read_bytes())))
        files.update({f["path"]: data for f, data in frames})
    return dict(source_sha256=sha(source), clock="synthetic whole words", word_ms=WORD_MS,
                excluded_overlap=excluded, samples=samples), files


if __name__ == "__main__":
    run(HERE / "words", word_data)
