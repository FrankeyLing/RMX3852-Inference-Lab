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
EXPERT_ADVICE = {"off": 0, "before": 1, "after-prefill": 2}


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


def flash_library(probe,tools,temp,env):
    # Use only the objects verified by the standalone tests. Give the Android
    # library a unique soname so the two executables cannot resolve one another's runtime.
    patch = probe / "qwen4exp-fixed4096.patch"
    if hashlib.sha256(patch.read_bytes()).hexdigest() != "8b6c0f728e90051d0b7f12083fbc61a353a899a5cba5780afa2f787dc2ccce55":
        raise ValueError("Unexpected row cache patch")
    header = (probe / "row_api.h").read_text(encoding="utf-8").encode("utf-8")
    if hashlib.sha256(header).hexdigest() != "217602ad8700b7d53e2be1b464a4c9539fa337ab4437476b5af0dc4671900d49":
        raise ValueError("Unexpected row cache API")
    sources = sorted((probe / "patched/src").glob("*.cpp"))
    objects = [probe/"obj"/(src.stem+".o") for src in sources]
    objects += [probe/"obj"/("unity_%02d.o"%i) for i in range(12)]
    if len(objects)!=45 or not all(path.is_file() for path in objects):
        raise ValueError("Run the full standalone build first")
    for name in ("libllama.so","libllama-flash.so"):
        target = temp / name
        if name=="libllama-flash.so":
            # Keep the standalone control build unchanged. Recompile only the unit
            # containing the row-cache verifier for Android app storage.
            units=[o for o in objects if o.name.startswith("unity_") and
                   '/qwen4exp.cpp"' in o.with_suffix(".cpp").read_text(encoding="utf8")]
            if len(units)!=1:
                raise ValueError("Expected one Qwen4exp unit")
            unit=units[0]
            replacement=temp/unit.name
            subprocess.run([tools/"clang++.exe","--target=aarch64-linux-android30","-std=c++17",
                "-O2","-fPIC","-DNDEBUG","-DLLAMA_SHARED","-DLLAMA_BUILD","-DCB_SHARED_IDENTITY=1",
                "-Ipatched/src","-I",HERE/"include","-I",GGML,"-Iupstream/include","-Iupstream/ggml/include",
                "-Iupstream/ggml/src","-I",HERE,"-c",unit.with_suffix(".cpp"),"-o",replacement],
                cwd=probe,env=env,check=True)
            objects[objects.index(unit)]=replacement
        subprocess.run([tools/"clang++.exe","--target=aarch64-linux-android30","-std=c++17","-O2",
            "-fPIC","-shared","-Wl,-soname,"+name,*objects,"-static-libstdc++","-Wl,--no-undefined","-Wl,-z,now",
            "-Wl,-z,relro","-Wl,-z,max-page-size=16384","-Wl,--exclude-libs,ALL","-L",OUTPUT,"-L",LIB,
            "-lggml","-lggml-base","-llog","-lm","-ldl","-o",target],env=env,check=True)
        subprocess.run([tools/"llvm-strip.exe","--strip-unneeded",target],env=env,check=True)
        info = subprocess.check_output([tools/"llvm-readelf.exe","-d",target],text=True)
        if not any("SONAME" in line and "["+name+"]" in line for line in info.splitlines()):
            raise ValueError("Incorrect flash library name")
        if name=="libllama.so":
            if hashlib.sha256(target.read_bytes()).hexdigest() != "21e9b55aba438004f0240f357df4cb33b950270fcb08cb98ec141bcd6695f643":
                raise ValueError("Flash runtime does not reproduce the checked standalone binary")
    return temp/"libllama-flash.so"


def build(*, measure=False, compare=False, flash=None, expert_advice=None):
    if sum((measure, compare, flash is not None)) > 1:
        raise ValueError("Choose a single probe")
    extra = []
    if expert_advice is not None:
        if flash is None or expert_advice not in EXPERT_ADVICE:
            raise ValueError("Explicit expert advice requires --flash and a supported mode")
        src = flash / "patched/src"
        digest = hashlib.sha256((src/"llama-model.h").read_bytes()).hexdigest()
        if digest != "c94d5296dc747c57d58e112aa5983d89b0f6aa3e7f687b096aa9e5ba1fe7a0b6":
            raise ValueError("Unexpected b13171 model header")
        # Include the internal and extension headers from one directory only.
        for header in ("llama-arch.h", "llama-ext.h"):
            if (src/header).read_text(encoding="utf-8") != (HERE/"include"/header).read_text(encoding="utf-8"):
                raise ValueError("Inconsistent b13171 header: "+header)
        extra = ["-DCB_EXPERT_ADVICE="+str(EXPERT_ADVICE[expert_advice]), "-I", src,
                 "-isystem", flash/"upstream/include", "-isystem", flash/"upstream/ggml/include",
                 "-isystem", flash/"upstream/ggml/src"]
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
    if flash is not None:
        target = OUTPUT / "libsession-flash.so"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="session-") as temp:
        env = dict(os.environ, TEMP=temp, TMP=temp)
        exe = Path(temp) / target.name
        runtime = flash_library(flash,tools,Path(temp),env) if flash else None
        runtime_args = [runtime] if flash else ["-lllama"]
        subprocess.run([
            tools / "clang++.exe", "--target=aarch64-linux-android30", "-std=c++17",
            "-Wall", "-Wextra", "-Werror", "-O3", "-fPIE", "-pie", "-static-libstdc++",
            "-fvisibility=hidden", "-fvisibility-inlines-hidden", "-ffunction-sections",
            "-fdata-sections", "-Wl,--gc-sections", "-Wl,--no-undefined", "-Wl,-z,now",
            "-Wl,-z,relro", "-Wl,-z,max-page-size=16384", "-Wl,--exclude-libs,ALL",
            *(["-DCB_DEVICE_BENCH=1"] if measure or compare else []),
            *(["-DCB_COMPARE=1"] if compare else []),
            *(["-DCB_FLASH_ONLY=1","-I",flash] if flash else []),
            *extra,
            "-I", HERE / "include", "-I", GGML, "session.cpp",
            "-L", OUTPUT, "-L", LIB, *runtime_args, "-lggml", "-lggml-base", "-lm", "-ldl", "-o", exe,
        ], cwd=HERE, env=env, check=True)
        subprocess.run([tools / "llvm-strip.exe", "--strip-unneeded", exe], env=env, check=True)
        dynamic = subprocess.check_output([tools / "llvm-readelf.exe", "-h", "-d", exe], text=True)
        if "AArch64" not in dynamic or "PIE" not in dynamic or "libmtmd.so" in dynamic:
            raise SystemExit("Unexpected process format or hard dependency on libmtmd.so.")
        dependencies = set(re.findall(r"Shared library: \[(libllama[^]]*)\]",dynamic))
        if dependencies != {"libllama-flash.so" if flash else "libllama.so"}:
            raise SystemExit("Unexpected process runtime dependency")
        imports = subprocess.check_output([tools / "llvm-nm.exe", "-D", "--undefined-only", exe], text=True)
        if ("_ZNK11llama_model10get_tensorEPKc" in imports) != (expert_advice is not None):
            raise SystemExit("Unexpected expert tensor lookup dependency")
        if expert_advice is not None and bool(re.search(r"\bmadvise\b", imports)) != (expert_advice != "off"):
            raise SystemExit("Unexpected memory advice dependency")
        if runtime:
            runtime.replace(OUTPUT/runtime.name)
        exe.replace(target)
    print(target.relative_to(ROOT), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--measure", action="store_true", help="build a separate probe for synthetic prompts")
    choice.add_argument("--compare", action="store_true", help="compare the two pruned models with a 32-token limit")
    choice.add_argument("--flash", type=Path, help="build only the dedicated session using this standalone probe build")
    parser.add_argument("--expert-advice", choices=EXPERT_ADVICE,
                        help="verify mapped expert weights in the flash process and set the read policy")
    args = parser.parse_args()
    build(measure=args.measure,compare=args.compare,flash=args.flash.resolve(strict=True) if args.flash else None,
          expert_advice=args.expert_advice)
