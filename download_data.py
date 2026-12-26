"""Download the phantom spectra and the simulated basis into the folder data/ (60 MB, about one minute).

Run: python download_data.py
data_files.txt lists every file that we need, with its checksum (SHA-256). A file that is
already there and has the right checksum is not downloaded again.
Licence of the data: AGPL-3.0, so we never commit them.
"""
import hashlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
# The long number is the version (git commit) of the repository, so the data can never change
SOURCES = {
    "spectra": "https://qyber.black/mrs/data-megapress-spectra/-/raw/5970a04bc892db295b698ccee9e02727e17c370b/",
    "basis": "https://qyber.black/mrs/data-mrsnet-basis/-/raw/2d3471e453be331acc93d8c030217016c83b9236/",
}


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def download(line):
    """Fetch one file of the list, compare its checksum, save it."""
    expected, name = line.split()  # name is for example spectra/E3/info.json
    target = HERE / "data" / name
    if target.exists() and checksum(target.read_bytes()) == expected:
        return "already there"
    source, path = name.split("/", 1)
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(SOURCES[source] + path, timeout=60).read()
            break
        except OSError:  # network problem: try again, but not for ever
            if attempt == 3:
                raise
    if checksum(data) != expected:
        raise ValueError(f"{name}: the file is not the one that we used")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return "downloaded"


if __name__ == "__main__":
    lines = (HERE / "data_files.txt").read_text().splitlines()
    with ThreadPoolExecutor(8) as pool:  # 8 downloads at a time
        results = list(pool.map(download, lines))
    print({r: results.count(r) for r in set(results)}, "of", len(lines), "files, all checksums are right")
