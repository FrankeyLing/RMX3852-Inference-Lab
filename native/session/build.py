"""Build the Android offline inference process with the b13171 runtime ABI."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "build/native"
LIB = ROOT / ".deps/llama-b13171/lib"
GGML = HERE.parent / "attention/ggml/include"


def toolchain():
    ndk = os.environ.get("ANDROID_NDK_ROOT")
    if not ndk:
        raise SystemExit("Set ANDROID_NDK_ROOT to the Android NDK r30 directory.")
    tools = Path(ndk).resolve() / "toolchains/llvm/prebuilt/windows-x86_64/bin"
    for name in ("clang++.exe", "llvm-strip.exe", "llvm-readelf.exe", "llvm-nm.exe"):
        if not (tools / name).is_file():
            raise SystemExit(f"Missing tool: {tools / name}")
    return tools


def verify_vision_api(tools):
    # Vision is loaded with dlopen. Keep it out of the text-only dependency list.
    vision = LIB / "libmtmd.so"
    if not vision.is_file():
        print("Image support requires libmtmd.so at runtime. Skipping its export check.")
        return
    refs = (HERE / "vision.hpp").read_text(encoding="utf-8")
    imports = set(re.findall(r"VISION_API\((mtmd_\w+)\)", refs))
    text = subprocess.check_output([tools / "llvm-nm.exe", "-D", "--defined-only", vision], text=True)
    exported = {line.split()[-1] for line in text.splitlines() if line.strip()}
    if not imports or imports - exported:
        raise SystemExit(f"Incompatible libmtmd.so: {sorted(imports - exported)}")
    print(f"Verified {len(imports)} image entry points.")


def build(*, measure=False, compare=False):
    if measure and compare:
        raise ValueError("Choose a single probe")
    tools = toolchain()
    for name in ("libllama.so", "libggml.so", "libggml-base.so"):
        if not (LIB / name).is_file():
            raise SystemExit(f"Install llama.cpp b13171 Android libraries. Missing {LIB / name}")
    if not (GGML / "ggml.h").is_file():
        raise SystemExit(f"Missing the shared headers under {GGML}")
    verify_vision_api(tools)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / ("tests/measure/session_compare" if compare else
                       "tests/measure/session_measure" if measure else "libsession.so")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="session-") as temp:
        env = dict(os.environ, TEMP=temp, TMP=temp)
        exe = Path(temp) / target.name
        subprocess.run([
            tools / "clang++.exe", "--target=aarch64-linux-android30", "-std=c++17",
            "-Wall", "-Wextra", "-Werror", "-O3", "-fPIE", "-pie", "-static-libstdc++",
            "-fvisibility=hidden", "-fvisibility-inlines-hidden", "-ffunction-sections",
            "-fdata-sections", "-Wl,--gc-sections", "-Wl,--no-undefined", "-Wl,-z,now",
            "-Wl,-z,relro", "-Wl,-z,max-page-size=16384", "-Wl,--exclude-libs,ALL",
            *(["-DCB_DEVICE_BENCH=1"] if measure or compare else []),
            *(["-DCB_COMPARE=1"] if compare else []),
            "-I", HERE / "include", "-I", GGML, "session.cpp",
            "-L", OUTPUT, "-L", LIB, "-lllama", "-lggml", "-lggml-base", "-lm", "-ldl", "-o", exe,
        ], cwd=HERE, env=env, check=True)
        subprocess.run([tools / "llvm-strip.exe", "--strip-unneeded", exe], env=env, check=True)
        dynamic = subprocess.check_output([tools / "llvm-readelf.exe", "-h", "-d", exe], text=True)
        if "AArch64" not in dynamic or "PIE" not in dynamic or "libmtmd.so" in dynamic:
            raise SystemExit("Unexpected process format or hard dependency on libmtmd.so.")
        exe.replace(target)
    print(target.relative_to(ROOT), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--measure", action="store_true", help="build a separate probe for synthetic prompts")
    parser.add_argument("--compare", action="store_true", help="compare the two pruned models with a 32-token limit")
    build(**vars(parser.parse_args()))
