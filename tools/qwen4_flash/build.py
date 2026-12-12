"""Reproducible local b13171 build. No network, model downloads or device operations."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import sys

here = Path(__file__).resolve().parent
p = argparse.ArgumentParser(allow_abbrev=False)
p.add_argument("--repo", required=True, type=Path)
p.add_argument("--ndk", type=Path, help="Android NDK r30 (default: the repository's .deps/android-ndk-r30).")
p.add_argument("--jobs", required=True, type=int, choices=range(1,9))
p.add_argument("--link-only", action="store_true", help="Only relink an already compiled tree.")
args = p.parse_args()
repo = args.repo.resolve(strict=True)
lib = repo/".deps/llama-b13171/lib"
ndk = (args.ndk or (repo/".deps/android-ndk-r30")).resolve(strict=True)/"toolchains/llvm/prebuilt/windows-x86_64/bin"
os.chdir(here)
native = repo/"build/native"
project_headers = [repo/"native/session/include", repo/"native/attention/ggml/include"]
include = [*project_headers, Path("upstream/include"), Path("upstream/ggml/include"), Path("upstream/ggml/src")]
for filename, current, reference in [
    ("llama.h", project_headers[0], include[2]), ("llama-ext.h",project_headers[0],Path("upstream/src")),
    ("ggml.h", project_headers[1], include[3]),
    ("ggml-backend.h", project_headers[1], include[3])]:
    if (current/filename).read_bytes() != (reference/filename).read_bytes(): raise ValueError(filename+" mismatch")
out = Path("runtime")
obj = Path("obj")
for d in [obj,out]: d.mkdir(exist_ok=True)
os.environ.update(TEMP=str(obj.resolve()), TMP=str(obj.resolve()))

def run(*cmd, **kwargs):
    return subprocess.run([str(arg) for arg in cmd], check=True, **kwargs)

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

if digest(lib/"libllama.so") != "0da05d307b714f59191a68ee30fc8d86899f42bb104e1a06375925d77122413b":
    raise ValueError("Unexpected runtime version")
if not args.link_only:
    run(sys.executable, "-B", "make_patch.py")
    run("git","-C","upstream","apply","--check","../qwen4exp-fixed4096.patch")

sources = sorted(Path("patched/src").glob("*.cpp"))
models = sorted(Path("patched/src/models").glob("*.cpp"))
if (len(sources), len(models)) != (33, 192): raise ValueError("Unexpected source layout")
for n in range(0, len(models), 16):
    u = obj/("unity_%02d.cpp" % (n//16))
    if not args.link_only:
        u.write_bytes("".join('#include "../'+file.as_posix()+'"\n' for file in models[n:n+16]).encode("utf8"))
    sources.append(u)
cxx = [ndk/"clang++.exe", "--target=aarch64-linux-android30", "-std=c++17", "-O2", "-fPIC", "-DNDEBUG",
       "-DLLAMA_SHARED", "-DLLAMA_BUILD", "-Ipatched/src", *["-I"+str(path) for path in include]]
def compile_unit(src):
    target = obj/(src.stem+".o")
    if not args.link_only:
        with (obj/(src.stem+".log")).open("wb") as handle:
            run(*cxx, "-c", src, "-o", target, stdout=handle, stderr=subprocess.STDOUT)
        print(src,flush=True)
    if not target.is_file(): raise ValueError("Missing "+str(target))
    return target

with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
    units = list(pool.map(compile_unit, sources))
link = ["-static-libstdc++", "-Wl,--no-undefined", "-Wl,-z,now", "-Wl,-z,relro", "-Wl,-z,max-page-size=16384",
        "-Wl,--exclude-libs,ALL", "-L"+str(native), "-L"+str(lib), "-lggml", "-lggml-base", "-llog", "-lm", "-ldl"]
run(*cxx, "-shared", "-Wl,-soname,libllama.so", *units, *link, "-o", out/"libllama.so")
run(ndk/"llvm-strip.exe", "--strip-unneeded", out/"libllama.so")
run(*cxx,"-fPIE","-pie","flashcache.cpp","-static-libstdc++","-Wl,-z,now","-Wl,-z,relro",
    "-Wl,-z,max-page-size=16384","-o","flashcache")
run(ndk/"llvm-strip.exe","--strip-unneeded","flashcache")
print("flashcache",digest(Path("flashcache")))
for name, linked, extra in [("flashprobe", lib, []), ("flashprobe-fixed",out,["-DFIXED_RUNTIME=1"]),
                            ("flashprobe-diag",lib,["-DEXPERT_TRACE=1"]),
                            ("flashprobe-fixed-diag",out,["-DFIXED_RUNTIME=1","-DEXPERT_TRACE=1"])]:
    run(*cxx, "-fPIE", "-pie", *extra, "probe.cpp", "-L"+str(linked), "-lllama", *link, "-o", name)
    run(ndk/"llvm-strip.exe","--strip-unneeded",name)
    print(name,digest(Path(name)))
symbols = run(ndk/"llvm-nm.exe","-D","--defined-only",out/"libllama.so",capture_output=True,text=True).stdout
for name in ("q4_ple_configure","q4_ple_snapshot","llama_model_load_from_splits","_ZNK11llama_model10get_tensorEPKc"):
    if " "+name+"\n" not in symbols: raise ValueError(name+" export missing")
need = run(ndk/"llvm-readelf.exe", "-d", out/"libllama.so",capture_output=True,text=True).stdout
for name in ["libggml-base.so","libggml.so"]:
    if name not in need: raise ValueError("missing "+name)
if "libc++_shared.so" in need: raise ValueError("unwanted libc++ dependency")
for path in [out/"libllama.so",native/"libggml-base.so",lib/"libggml.so",Path("qwen4exp-fixed4096.patch")]:
    print(path.name,digest(path))
