from pathlib import Path
import hashlib
import time
from zipfile import ZipFile

import requests

from verify import fingerprint


def get_checked(path, spec):
    if path.stat().st_size != spec["bytes"] or fingerprint(path) != spec["sha256"]:
        raise ValueError(f"wrong size or SHA-256: {path.name}")
    print("verified", path.name, spec["bytes"], flush=True)


def retrieve(session, url, path, spec):
    """Resume pinned large files at verified-length boundaries and verify the full digest."""
    if path.exists():
        get_checked(path, spec)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    size = spec["bytes"]
    total = spec.get("total_bytes", size)
    ranged = size != total or size >= 128 * 1024**2
    if tmp.exists() and tmp.stat().st_size > size:
        raise ValueError(f"oversized partial download: {tmp.name}")
    while not tmp.exists() or tmp.stat().st_size < size:
        start = tmp.stat().st_size if tmp.exists() and ranged else 0
        end = min(size, start + 16*1024**2) - 1 if ranged else size - 1
        headers = {"Accept-Encoding": "identity"}
        if ranged:
            headers["Range"] = f"bytes={start}-{end}"
        for attempt in range(6):
            try:
                with session.get(url, headers=headers, stream=True, timeout=(15, 90)) as r:
                    r.raise_for_status()
                    if ranged and (r.status_code != 206 or
                                   r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"):
                        raise ValueError(f"unexpected range for {path.name}")
                    data = r.content
                    if len(data) != end - start + 1:
                        raise ValueError(f"incomplete range for {path.name}")
                break
            except (requests.RequestException, ValueError) as exc:
                if attempt == 5:
                    raise RuntimeError(f"download failed: {path.name} at {start}") from None
                print("retry", path.name, start, type(exc).__name__, flush=True)
                time.sleep(2**attempt)
        with tmp.open("ab" if start else "wb") as f:
            if f.tell() != start or f.write(data) != len(data):
                raise OSError("partial download changed or short write")
        if end+1 == size or (end+1) % (256*1024**2) == 0:
            print("received", path.name, end+1, "/", size, flush=True)
    get_checked(tmp, spec)
    tmp.rename(path)


def extract(archive, out):
    out = out.resolve()
    with ZipFile(archive) as z:
        for item in z.infolist():
            if archive.name == "upstream.zip":
                # Skip the unrelated web application and its deeply nested source tree.
                rel = item.filename.removeprefix("llama.cpp-b13171/")
                if not (rel.startswith(("conversion/", "gguf-py/gguf/", "ggml/src/ggml-hexagon/"))
                        or rel in ("convert_hf_to_gguf.py", "src/llama-model.cpp",
                                   "src/llama-arch.cpp", "src/models/qwen4exp.cpp")):
                    continue
            target = (out / item.filename).resolve()
            if not target.is_relative_to(out):
                raise ValueError("invalid archive path")
            if item.is_dir():
                continue
            data = z.read(item)
            if target.exists():
                if fingerprint(target) != hashlib.sha256(data).hexdigest():
                    raise ValueError(f"tool differs from archive: {target.name}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as f:
                    f.write(data)


def fetch(work, manifest):
    repo = manifest["repository"]
    rev = manifest["revision"]
    base = f"https://huggingface.co/{repo}/resolve/{rev}/"
    ref = manifest["reference"]
    with requests.Session() as session:
        for name, entry in manifest["archives"].items():
            retrieve(session, entry["url"], work/name, entry)
        retrieve(session, base+ref["name"], work/"reference.header", ref)
        for name, entry in sorted(manifest["files"].items(), key=lambda item:item[1]["bytes"]):
            retrieve(session, base+name, work/"source"/name, entry)
    for name in manifest["archives"]:
        extract(work/name, work/Path(name).stem)
