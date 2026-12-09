"""Cache only the JPEGs from the fixed official test, validating the ZIP CRCs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hw2/training"), str(ROOT / "hw3")]
from public_data import BASE, RemoteZipFile, fetch, region
from check_school_pool import SHA256
from hashlib import file_digest

CACHE = ROOT / ".local/hw-public-sources"
PAGES = ROOT / "data/school-ru-test/pages"


def main():
    PAGES.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    test = CACHE / "annotations_test.json"
    fetch(BASE + test.name, test)
    with test.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SHA256["test"]:
            raise ValueError("Annotation revision")
    pages = [i["file_name"] for i in json.loads(test.read_bytes())["images"]]
    with zipfile.ZipFile(RemoteZipFile()) as archive:
        info = {Path(i.filename).name: i for i in archive.infolist()}
        offsets = sorted(i.header_offset for i in archive.infolist()) + [archive.start_dir]
        ends = dict(zip(offsets, offsets[1:]))
        def download(name):
            item = info[name]
            dest = PAGES / name
            for path in (dest, CACHE / ("school-" + name)):
                if path.exists() and zlib.crc32(path.read_bytes()) == item.CRC:
                    if path != dest:
                        dest.write_bytes(path.read_bytes())
                    return
            start = item.header_offset
            raw, _ = region(start, ends[start] - 1)
            header = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
            image = raw[header:header + item.compress_size]
            if item.compress_type == zipfile.ZIP_DEFLATED:
                image = zlib.decompress(image, -15)
            if len(image) != item.file_size or zlib.crc32(image) != item.CRC:
                raise ValueError(name)
            dest.write_bytes(image)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for i, _ in enumerate(pool.map(download, pages), 1):
                if i % 10 == 0:
                    print(i, "verified", flush=True)


if __name__ == "__main__":
    main()
