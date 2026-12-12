"""Run OpenCL attention against a double-precision reference on a Windows host.

Use the x64 Native Tools Command Prompt with an AVX2-capable host CPU and an
OpenCL 1.2 GPU with half loads. The Hexagon backend is a test double.
"""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile


def main():
    here = Path(__file__).resolve().parent
    attention = here.parent
    compiler = shutil.which("cl.exe")
    if not compiler:
        raise SystemExit("Open the x64 Native Tools Command Prompt for Visual Studio.")
    source = (attention / "stream.cl").read_text(encoding="utf-8")
    if ')attn"' in source or not source.strip():
        raise SystemExit("Cannot embed stream.cl as a C++ raw string.")
    with tempfile.TemporaryDirectory(prefix="joint-") as folder:
        obj = Path(folder)
        env = dict(os.environ, TEMP=folder, TMP=folder)
        (obj / "stream_kernel.inc").write_bytes(('R"attn(\n' + source + '\n)attn"\n').encode())
        subprocess.run([
            compiler, "/nologo", "/arch:AVX2", "/O2", "/EHsc", "/std:c++17", "/utf-8",
            "/DCB_JOINT_HOST_TEST=1", "/I.", "/I" + str(attention), str(here / "joint.cpp"), "/Fe:joint.exe",
        ], check=True, cwd=folder, env=env)
        subprocess.run([obj / "joint.exe"], check=True, cwd=folder, env=env)


if __name__ == "__main__":
    main()
