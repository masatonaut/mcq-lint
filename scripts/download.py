"""Download the files each check reads, at pinned revisions.

    python -I scripts/download.py                 # everything
    python -I scripts/download.py belebele        # one dataset

Files go to data/raw/<name>/ with the paths they have on the Hub. A file is
checked against the SHA-256 the Hub records for it, or its size when the Hub
records none. Files that already match are not downloaded again.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
HEADERS = {"User-Agent": "mcq-lint"}


def test_parquet(path: str) -> bool:
    return path.endswith("/test-00000-of-00001.parquet")


# name: (Hub dataset, revision, which files)
SOURCES = {
    "global-mmlu": [("CohereLabs/Global-MMLU", "0e619dbeb34206cd48705a1a0ea7fb21cae09993", test_parquet)],
    "mmlu-prox": [("li-lab/MMLU-ProX", "8e6106a6c6ce1c5027e66cc338143cf997b2aa09", test_parquet)],
    "belebele": [("facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b",
                  lambda p: p.startswith("data/") and p.endswith(".jsonl"))],
    "jmmlu": [("nlp-waseda/JMMLU", "3637b25e444ccfdcde4d23a783cbe8e674faa01b", lambda p: p == "JMMLU.zip")],
    "mmmlu": [
        ("openai/MMMLU", "325a01dc3e173cac1578df94120499aaca2e2504",
         lambda p: p.startswith("test/mmlu_") and p.endswith(".csv")),
        ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe",
         lambda p: p == "all/test-00000-of-00001.parquet"),
    ],
}


def fetch(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120)


def listing(repo: str, revision: str) -> list[dict]:
    with fetch(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true") as r:
        return json.load(r)["siblings"]


def matches(path: Path, size: int, sha256: str | None) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    if sha256 is None:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == sha256


def download(name: str) -> None:
    for repo, revision, wanted in SOURCES[name]:
        files = [f for f in listing(repo, revision) if wanted(f["rfilename"])]
        if not files:
            raise SystemExit(f"{repo}@{revision[:7]}: no matching files")
        total = 0
        for f in files:
            target = RAW / name / f["rfilename"]
            size, sha256 = f["size"], (f.get("lfs") or {}).get("sha256")
            total += size
            if matches(target, size, sha256):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{f['rfilename']}"
            with fetch(url) as response, part.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            if not matches(part, size, sha256):
                raise SystemExit(f"{repo}: {f['rfilename']} does not match the recorded file")
            part.rename(target)
        print(f"{name}: {len(files)} files from {repo}@{revision[:7]}, {total / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    for chosen in sys.argv[1:] or SOURCES:
        download(chosen)
