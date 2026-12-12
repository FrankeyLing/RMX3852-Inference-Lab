"""Fetch and verify the official b13171 Snapdragon archive, or use an offline copy."""
import argparse
import hashlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".deps"
ARCHIVE = "llama-b13171-bin-android-arm64-snapdragon.tar.gz"
URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/" + ARCHIVE
SIZE = 73_287_301
DIGEST = "6196a7780f2f0b417e900720a1621b05ad2ffc4529c6077a2ebab49b8ec1ef3c"
LIBS = ("ggml", "ggml-base", "ggml-cpu", "ggml-hexagon", "ggml-htp-v73",
        "ggml-opencl", "ggml-rpc", "llama", "mtmd")
FILES = ("llama-b13171/LICENSE",) + tuple("llama-b13171/lib/lib" + name + ".so" for name in LIBS)


def verify(path: Path) -> None:
    if path.stat().st_size != SIZE:
        raise ValueError(f"Expected a {SIZE}-byte release archive.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("The release archive does not match the pinned SHA-256 digest.")


def prepare(path: Path | None) -> None:
    CACHE.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as scratch:
        stage = Path(scratch)
        if path is None:
            path = CACHE / ARCHIVE
            if not path.exists():
                print("Downloading", URL, flush=True)
                temporary = stage / ARCHIVE
                with urllib.request.urlopen(URL, timeout=120) as response, temporary.open("xb") as dst:
                    shutil.copyfileobj(response, dst)
                verify(temporary)
                temporary.replace(path)
        verify(path)
        # No archive-controlled destination paths or symbolic links.
        with tarfile.open(path, "r:gz") as bundle:
            for name in FILES:
                member = bundle.getmember(name)
                if not member.isfile() or member.size == 0:
                    raise ValueError("Missing release file: " + name)
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        for name in FILES:
            target = CACHE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(target)
        print("Verified b13171 release and prepared", len(LIBS), "libraries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Official archive already available on disk")
    try:
        prepare(parser.parse_args().archive)
    except (OSError, ValueError, tarfile.TarError, KeyError) as error:
        sys.exit(f"Could not prepare runtime: {error}")
