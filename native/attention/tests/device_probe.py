"""Compile the Android graphics probe and Qwen3.5-9B single-layer comparison."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ATTENTION = HERE.parent
ROOT = ATTENTION.parents[1]
NATIVE = ROOT / "build/native"
LIBS = ROOT / ".deps/llama-b13171/lib"


def embed(folder, filename, include):
    kernel = (ATTENTION / filename).read_text(encoding="utf-8")
    if not kernel.strip() or ')attn"' in kernel or "\0" in kernel:
        raise SystemExit(f"Cannot embed {filename} as a C++ raw string.")
    # Keep the exact delimiters and newlines used by the scheduler build.
    source = ("\n" + kernel + "\n").encode()
    (folder / include).write_bytes(b'R"attn(' + source + b')attn"\n')
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--variant", choices=("portable", "adreno"), required=True)
    args = parser.parse_args()
    ndk = os.environ.get("ANDROID_NDK_ROOT")
    if not ndk:
        parser.error("Set ANDROID_NDK_ROOT to the Android NDK r30 directory.")
    compiler = Path(ndk).resolve() / "toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe"
    for path in (compiler, LIBS / "libggml.so", NATIVE / "libggml-base.so"):
        if not path.is_file():
            parser.error(f"Missing build prerequisite: {path}")
    output = NATIVE / "tests/attention" / args.variant
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix="compile-") as tmp:
        folder = Path(tmp)
        source = embed(folder, "stream.cl", "stream_kernel.inc")
        flags = []
        if args.variant == "adreno":
            flags.append("-DCB_QWEN9_ADRENO=1")
            source = embed(folder, "qwen9_adreno.cl", "qwen9_adreno.inc")
        digest = hashlib.sha256(source).hexdigest()
        print("variant", args.variant, "source_sha256", digest)
        common = [
            compiler, "--target=aarch64-linux-android30", "-std=c++17", "-O3",
            "-fPIE", "-pie", "-static-libstdc++", "-Wall", "-Wextra", "-Werror",
            "-Wl,-z,max-page-size=16384", "-Wl,-s", *flags, "-I", folder, "-I", ATTENTION,
            f'-DDEVICE_VARIANT="{args.variant}"', f'-DSOURCE_DIGEST="{digest}"',
        ]
        targets = {
            "device_probe": [],
            "device_layer": [
                "-I", ATTENTION / "ggml/include", "-isystem", ATTENTION / "ggml/src",
                "-L", NATIVE, "-L", LIBS, "-lggml", "-lggml-base",
            ],
        }
        for name, extra in targets.items():
            binary = folder / name
            subprocess.run([
                *common, HERE / (name + ".cpp"), *extra, "-ldl", "-lm", "-o", binary,
            ], check=True, env=dict(os.environ, TMP=tmp, TEMP=tmp), cwd=folder)
            if source not in binary.read_bytes():
                raise SystemExit(f"{name} is missing the selected kernel.")
        # Replace both outputs only after both builds and source checks succeed.
        for name in targets:
            target = output / name
            (folder / name).replace(target)
            print(target.relative_to(ROOT), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
