"""Build only the expert read-advice variant from the parent probe and prepared libraries."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PRODUCTS = {
    "before": ("flashprobe-fixed-expert-random",
               "1933a23a7b043f12146519ce568181f91752893f13bc3180b2b07933ac742d12"),
    "after": ("flashprobe-fixed-expert-after-prefill",
              "205ed78fc0ac0bc121356e3815b50c264e695bf705c927c3784de32e8f956a4c"),
}
SOURCE = {
    "probe.cpp": "a43a3d7a397cc21d4c93f34ed209216322a4f880187c11279884377e40a353ac",
    "stream.hpp": "f34a839a6a6f5e79c1d18bd1ad8af2b7a56d14072146d9706f2e046627aef07e",
    "shard_guard.hpp": "873c6f3120b66431ff0995357eb0873e2f0ab235dbf06c1528f8fe27a5700238",
    "fixed_rows.hpp": "8caa6c5b026a733f84b97ea30c5df501f8f840e23cb9c597c5970603f568a9df",
    "mtp_names.hpp": "76ddd9bf44bc87c81c0979307b4250c5b73138b8340ac14d86b4112e4f661252",
    "row_api.h": "217602ad8700b7d53e2be1b464a4c9539fa337ab4437476b5af0dc4671900d49",
}


def check_digest(path, expected, source=False):
    content = path.read_bytes()
    if source:
        content = content.replace(b"\r\n", b"\n")
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name}: expected {expected}, got {digest}")
    return content


def build(repo, ndk, when):
    product, expected = PRODUCTS[when]
    runtime = BASE / "runtime"
    native = repo / "build/native"
    stock = repo / ".deps/llama-b13171/lib"
    tools = ndk / "toolchains/llvm/prebuilt/windows-x86_64/bin"
    upstream = BASE / "upstream"
    out = HERE / "obj"
    out.mkdir(exist_ok=True)
    if out.resolve() != out:
        raise ValueError("Unexpected output directory")
    check_digest(runtime / "libllama.so", "21e9b55aba438004f0240f357df4cb33b950270fcb08cb98ec141bcd6695f643")
    check_digest(native / "libggml-base.so", "ea7721ff8d96c26602057ef1ed4dae781465aed97620a7b962cc66cd4b4c79fb")
    check_digest(stock / "libggml.so", "19831e808e448247eb5ec4e7abdc474894ca66c7dcfd408827f544831cbb2e17")
    inputs = {name: check_digest(BASE / name, sha, True) for name, sha in SOURCE.items()}
    with tempfile.TemporaryDirectory(dir=out, prefix="expert-") as folder:
        staging = Path(folder)
        # All patched files and compiler temporaries stay under advice/obj.
        env = dict(os.environ, TEMP=folder, TMP=folder, GIT_CEILING_DIRECTORIES=str(out))
        for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            env.pop(var, None)

        def run(*cmd, **kw):
            return subprocess.run(list(map(str, cmd)), cwd=staging, check=True, env=env, **kw)

        for name in ("probe.cpp", "stream.hpp"):
            (staging / name).write_bytes(inputs[name])
        patch = (HERE / "expert_read.patch").read_bytes().replace(b"\r\n", b"\n")
        run("git", "apply", "--no-index", "--check", "--whitespace=error", "-", input=patch)
        run("git", "apply", "--no-index", "--whitespace=error", "-", input=patch)
        include = [upstream / "src", upstream / "include", upstream / "ggml/include",
                   upstream / "ggml/src", HERE, BASE]
        run(tools / "clang++.exe", "--target=aarch64-linux-android30", "-std=c++17", "-O2",
            "-fPIC", "-DNDEBUG", "-DLLAMA_SHARED", "-DLLAMA_BUILD", "-DFIXED_RUNTIME=1",
            *(["-DEXPERT_AFTER_PREFILL=1"] if when == "after" else []),
            *["-I" + str(path) for path in include], "-fPIE", "-pie", "probe.cpp",
            "-L" + str(runtime), "-lllama", "-static-libstdc++", "-Wl,--no-undefined",
            "-Wl,-z,now", "-Wl,-z,relro", "-Wl,-z,max-page-size=16384",
            "-Wl,--exclude-libs,ALL", "-L" + str(native), "-L" + str(stock),
            "-lggml", "-lggml-base", "-llog", "-lm", "-ldl", "-o", product)
        run(tools / "llvm-strip.exe", "--strip-unneeded", product)
        dynamic = run(tools / "llvm-readelf.exe", "-d", product, capture_output=True, text=True).stdout
        if ("libc++_shared.so" in dynamic or
                any(name not in dynamic for name in ("libllama.so", "libggml.so", "libggml-base.so"))):
            raise ValueError("Unexpected shared dependencies")
        check_digest(staging / product, expected)
        (staging / product).replace(out / product)
    print(product, (out / product).stat().st_size, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ndk", type=Path, required=True)
    parser.add_argument("--when", required=True, choices=("before","after"))
    args = parser.parse_args()
    build(args.repo.resolve(strict=True), args.ndk.resolve(strict=True), args.when)
