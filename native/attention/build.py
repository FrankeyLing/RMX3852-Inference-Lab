"""Build the Android b13171 scheduler and check the upstream exported symbols."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "build/native"
UPSTREAM = ROOT / ".deps/llama-b13171/lib/libggml-base.so"
TARGET = "--target=aarch64-linux-android30"
SOURCES = (
    "ggml.c", "ggml.cpp", "ggml-alloc.c", "ggml-backend.cpp",
    "ggml-backend-meta.cpp", "ggml-opt.cpp", "ggml-threading.cpp",
    "ggml-quants.c", "gguf.cpp",
)


def toolchain():
    ndk = os.environ.get("ANDROID_NDK_ROOT")
    if not ndk:
        raise SystemExit("Set ANDROID_NDK_ROOT to the Android NDK r30 directory.")
    tools = Path(ndk).resolve() / "toolchains/llvm/prebuilt/windows-x86_64/bin"
    for name in ("clang.exe", "clang++.exe", "llvm-strip.exe", "llvm-nm.exe"):
        if not (tools / name).is_file():
            raise SystemExit(f"Missing tool: {tools / name}")
    return tools


def symbols(nm, path):
    text = subprocess.check_output([nm, "-D", "--defined-only", path], text=True)
    return {line.split()[-1] for line in text.splitlines() if line.strip()}


def build():
    tools = toolchain()
    if not UPSTREAM.is_file():
        raise SystemExit(f"Install llama.cpp b13171 Android libraries. Missing {UPSTREAM}")
    nm = tools / "llvm-nm.exe"
    required = symbols(nm, UPSTREAM)
    if "ggml_backend_sched_new" not in required:
        raise SystemExit("The reference library does not export the b13171 scheduler.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "libggml-base.so"
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="attention-") as temp:
        obj = Path(temp)
        env = dict(os.environ, TMP=temp, TEMP=temp)
        # Embed the same source that is reviewed and edited in stream.cl.
        kernel = (HERE / "stream.cl").read_text(encoding="utf-8")
        if ')attn"' in kernel or not kernel.strip():
            raise SystemExit("Cannot embed stream.cl as a C++ raw string.")
        (obj / "stream_kernel.inc").write_bytes(('R"attn(\n' + kernel + '\n)attn"\n').encode())
        common = [
            TARGET, "-O3", "-DNDEBUG", "-fvisibility=hidden", "-fPIC",
            "-DGGML_BUILD", "-DGGML_SHARED", "-DGGML_SCHED_MAX_COPIES=4",
            "-Iggml/src", "-Iggml/include", "-I.", "-I", obj,
        ]

        def compile_source(name):
            cpp = name.endswith(".cpp")
            compiler = tools / ("clang++.exe" if cpp else "clang.exe")
            out = obj / (name + ".o")
            subprocess.run([
                compiler, "-std=c++17" if cpp else "-std=gnu11", *common,
                "-c", Path("ggml/src") / name, "-o", out,
            ], cwd=HERE, env=env, check=True)
            return out

        with ThreadPoolExecutor(max_workers=7) as pool:
            objects = list(pool.map(compile_source, SOURCES))
        lib = obj / target.name
        subprocess.run([
            tools / "clang++.exe", TARGET, "-shared", "-static-libstdc++",
            "-Wl,--no-undefined", "-Wl,-u,__cxa_demangle", "-Wl,-soname,libggml-base.so",
            "-Wl,-z,max-page-size=16384", "-o", lib, *objects, "-lm", "-ldl",
        ], cwd=HERE, env=env, check=True)
        subprocess.run([tools / "llvm-strip.exe", "--strip-unneeded", lib], env=env, check=True)
        missing = required - symbols(nm, lib)
        if missing:
            raise SystemExit(f"Missing upstream symbols: {sorted(missing)}")
        print(f"Verified {len(required)} upstream exports.")
        lib.replace(target)
    print(target.relative_to(ROOT), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
