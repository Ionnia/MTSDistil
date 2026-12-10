"""Build the standalone InkPad bundle. Only x/y coordinates go into the example."""
import hashlib
import json
from pathlib import Path
import plistlib
import sys
import tarfile
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "hw1/experiments"))
from run import SYSTEM

BUNDLE = "edu.hse.mtsdistil.InkPad"
EXAMPLE = "mw-002ae6d5dd4173e4"


def example():
    manifest = json.loads((ROOT / "hw3/incremental/fixtures/manifest.json").read_text())
    row = next(s for s in manifest["samples"] if s["id"] == EXAMPLE)
    with tarfile.open(ROOT / ".local/hw-public-sources/mathwriting-excerpt.tgz") as archive:
        xml = archive.extractfile(f"mathwriting-2024-excerpt/test/{EXAMPLE[3:]}.inkml").read()
    if hashlib.sha256(xml).hexdigest() != row["inkml_sha256"]:
        raise ValueError("Unexpected MathWriting source")
    return [[list(map(float, p.split()[:2])) for p in stroke.text.split(",")]
            for stroke in ET.fromstring(xml).findall("{*}trace")]


def build(app):
    info = plistlib.loads((ROOT / "hw3/ios/Info.plist").read_bytes())
    info.update(CFBundleIdentifier=BUNDLE, CFBundleName="InkPad", CFBundleDisplayName="Строка",
                UIUserInterfaceStyle="Light", UISupportedInterfaceOrientations=[
                    "UIInterfaceOrientation" + s for s in
                    ("Portrait", "PortraitUpsideDown", "LandscapeLeft", "LandscapeRight")])
    # A rounded freehand stroke on the same blue as the on-screen mark.
    icon = Image.new("RGB", (1024, 1024), "#2855D9")
    draw = ImageDraw.Draw(icon)
    points = [(176, 661), (255, 524), (358, 361), (436, 270), (464, 282),
              (415, 464), (360, 670), (386, 697), (557, 482), (617, 457),
              (596, 612), (630, 652), (724, 622), (832, 556)]
    for _ in range(4):
        points = [points[0]] + [((1-t)*x+t*u, (1-t)*y+t*v)
                               for (x,y),(u,v) in zip(points, points[1:]) for t in (.25,.75)] + [points[-1]]
    draw.line(points, fill="white", width=77, joint="curve")
    for x,y in (points[0],points[-1]):
        draw.ellipse((x-38,y-38,x+38,y+38), fill="white")
    for size, name in [(152, "Mark76@2x"), (167, "Mark83.5@2x")]:
        icon.resize((size, size), Image.Resampling.LANCZOS).save(app / f"{name}.png")
    info["CFBundleIcons~ipad"] = dict(CFBundlePrimaryIcon=dict(CFBundleIconFiles=["Mark76", "Mark83.5"]))
    (app / "Info.plist").write_bytes(plistlib.dumps(info))
    (app / "system.txt").write_text(SYSTEM)
    (app / "example.json").write_text(json.dumps(example()))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
