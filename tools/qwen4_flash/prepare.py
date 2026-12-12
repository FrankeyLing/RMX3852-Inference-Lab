"""Stage only the sources for a local b13171 rebuild. No downloads or device access."""
from pathlib import Path
import argparse
import hashlib
import tarfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = "87436fb8d5c089eb4949cb6cc5374108dfb30617b9f57cf4f886295cc4133499"
URL = "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13171"

def prepare(archive: Path) -> None:
    with archive.open("rb") as fp:
        if hashlib.file_digest(fp,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("b13171 archive mismatch")
    upstream=ROOT/"upstream"
    files={}
    with tarfile.open(archive,"r:gz") as bundle:
        for item in bundle:
            if not item.isfile(): continue
            parent,_,name=item.name.partition("/")
            if parent!="llama.cpp-b13171": raise ValueError("Wrong archive root")
            if not (name=="LICENSE" or name.startswith(("src/","include/","ggml/include/","ggml/src/"))): continue
            if name!="LICENSE" and not name.endswith((".c",".h",".cpp",".hpp",".inc",".in")): continue
            if name.startswith("ggml/src/") and name.count("/")>2: continue
            target=upstream/name
            if not target.resolve().is_relative_to(upstream.resolve()) or target.is_symlink() or target in files:
                raise ValueError("Wrong archive path")
            files[target]=bundle.extractfile(item).read()
    for s in ["LICENSE","src/models/qwen4exp.cpp","src/llama-graph.cpp","src/llama-model.cpp","include/llama.h",
              "ggml/include/ggml.h","ggml/src/ggml-impl.h"]:
        if upstream/s not in files: raise ValueError("Missing "+s)
    if upstream.exists() and any(f.is_file() and f not in files for f in upstream.rglob("*")):
        raise ValueError("Unexpected files in upstream. Use a clean build directory.")
    for target,data in files.items():
        if target.exists() and target.read_bytes()!=data: raise ValueError("Existing source mismatch")
    for target,data in files.items():
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists(): target.write_bytes(data)
    print("Verified b13171 source archive, staged",len(files),"files")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--archive",type=Path,required=True,help=URL)
    prepare(parser.parse_args().archive)
