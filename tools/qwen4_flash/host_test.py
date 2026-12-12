"""Build upstream CPU kernels locally and compare compact and full-table gather results."""
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile

os.chdir(Path(__file__).resolve().parent)
arc=Path("b13171.tar.gz")
if hashlib.sha256(arc.read_bytes()).hexdigest() != "87436fb8d5c089eb4949cb6cc5374108dfb30617b9f57cf4f886295cc4133499":
    raise ValueError("Archive mismatch")
host=Path("host")
with tarfile.open(arc) as tf:
    for member in tf:
        if not member.isfile() or not member.name.startswith("llama.cpp-b13171/ggml/"): continue
        relative = member.name.split('/',1)[1]
        if relative.startswith("ggml/src/ggml-") and relative.count("/")>=3 and not relative.startswith("ggml/src/ggml-cpu/"):
            continue
        out = host / relative
        if not out.resolve().is_relative_to(host.resolve()): raise ValueError("Unexpected path")
        out.parent.mkdir(parents=True,exist_ok=True)
        payload = tf.extractfile(member).read()
        if not out.exists() or out.read_bytes() != payload:
            out.write_bytes(payload)
# Explicit x86-64 sources for b13171, avoiding toolchain path encoding issues.
from concurrent.futures import ThreadPoolExecutor
build=Path("host-obj")
build.mkdir(exist_ok=True)
(build/"ggml-version.h").write_text('#pragma once\n#define GGML_VERSION "1.2.0"\n#define GGML_COMMIT "88405c1a"\n#define GGML_VERSION_MAJOR (1)\n#define GGML_VERSION_MINOR (2)\n#define GGML_VERSION_PATCH (0)\n',encoding="ascii")
base="""ggml.c ggml.cpp ggml-alloc.c ggml-backend.cpp ggml-backend-meta.cpp ggml-opt.cpp ggml-threading.cpp
ggml-quants.c gguf.cpp ggml-backend-dl.cpp ggml-backend-reg.cpp""".split()
cpu="""ggml-cpu.c ggml-cpu.cpp repack.cpp hbm.cpp quants.c traits.cpp amx/amx.cpp amx/mmq.cpp tiled/tiled.cpp
tiled/tiled-kernel.cpp binary-ops.cpp unary-ops.cpp vec.cpp ops.cpp arch/x86/quants.c arch/x86/repack.cpp""".split()
def compile_source(src):
    output=build/(src.replace("/","_")+".obj")
    args=["cl","/nologo","/c","/utf-8","/MD","/O2","/DNDEBUG","/DWIN32","/D_WINDOWS",
          "/DGGML_SCHED_MAX_COPIES=4","/D_CRT_SECURE_NO_WARNINGS","/D_XOPEN_SOURCE=600",
          "/Ihost/ggml/include","/Ihost/ggml/src","/Ihost/ggml","/Ihost/ggml/src/ggml-cpu","/Ihost-obj",
          "/wd4005","/wd4244","/wd4267","/wd4305","/wd4566","/wd4996","/wd4702"]
    args+=["/std:c11"] if src.endswith(".c") else ["/std:c++17","/EHsc"]
    if src.startswith("ggml-cpu/"):
        args+=["/DGGML_AVX2","/DGGML_BMI2","/DGGML_F16C","/DGGML_FMA","/D__BMI2__","/arch:AVX2"]
    if src.startswith(("ggml-backend-dl","ggml-backend-reg")): args+=["/DGGML_USE_CPU"]
    subprocess.run([*args,"/Fo"+str(output),host/"ggml/src"/src],check=True)
    return output
with ThreadPoolExecutor(5) as pool:
    objects=list(pool.map(compile_source,base+["ggml-cpu/"+s for s in cpu]))
subprocess.run(["cl","/nologo","/EHsc","/MD","/O2","/std:c++17","/Ihost/ggml/include","test_gather.cpp",*objects,"advapi32.lib"],check=True)
subprocess.run(["test_gather.exe"],check=True)
