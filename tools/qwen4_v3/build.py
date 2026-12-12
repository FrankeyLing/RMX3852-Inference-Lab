"""Pinned Windows build. Run each stage in order with the same --work directory."""
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from download import extract, fetch, get_checked
from verify import check_payloads, inspect_gguf, validate_source


TOOLS = Path(__file__).resolve().parent
MANIFEST = json.loads((TOOLS/"sources.json").read_text("utf8"))
INTERMEDIATE = "Theunixroot-Qwen4-9B-A3B-v3-BF16.gguf"
FINAL = "Qwen4-9B-A3B-v3-Q3_K_M.gguf"


def validate_env():
    if not __debug__:
        raise RuntimeError("Python assertions are required")
    if os.name != "nt" or sys.version_info[:2] != (3, 14) or sys.maxsize < 2**32:
        raise RuntimeError("use Python 3.14 on 64-bit Windows")
    for line in (TOOLS/"requirements.txt").read_text("utf8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        package, version = line.split("==")
        if metadata.version(package) != version:
            raise RuntimeError("install pinned dependency "+line)


def run(work, cmd, log):
    temp = work/"tmp"
    temp.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in ("PYTHONPATH", "NO_LOCAL_GGUF", "GGML_BACKEND_PATH"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HOME=str(work/"hf"), TORCH_HOME=str(work/"torch"),
               TEMP=str(temp), TMP=str(temp), XDG_CACHE_HOME=str(work/"cache"),
               OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false")
    print("running", log, flush=True)
    with (work/log).open("wb") as dest:
        subprocess.run(cmd, cwd=work, env=env, stdout=dest, stderr=subprocess.STDOUT, check=True)


def check_inputs(work):
    src = work/"source"
    files = {p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()}
    assert files == set(MANIFEST["files"]), "source directory must match the manifest exactly"
    for name, spec in MANIFEST["files"].items():
        get_checked(src/name, spec)
    validate_source(src)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fetch","convert","quantize","verify","smoke"])
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    validate_env()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if work.is_relative_to(TOOLS):
        raise ValueError("choose an external work directory")
    if args.stage == "fetch":
        fetch(work, MANIFEST)
        return
    header = work/"reference.header"
    get_checked(header, MANIFEST["reference"])
    bf = work/INTERMEDIATE
    q3 = work/FINAL
    if args.stage in ("convert","quantize","smoke"):
        archive = "upstream.zip" if args.stage == "convert" else "win.zip"
        get_checked(work/archive, MANIFEST["archives"][archive])
        extract(work/archive, work/Path(archive).stem)
    if args.stage == "convert":
        if bf.exists() or q3.exists():
            raise FileExistsError("choose a work directory without previously generated models")
        if shutil.disk_usage(work).free < 2*MANIFEST["results"][INTERMEDIATE]["bytes"]:
            raise RuntimeError("not enough free space for the temporary and output files")
        check_inputs(work)
        script = work/"upstream/llama.cpp-b13171/convert_hf_to_gguf.py"
        run(work, [sys.executable,"-u",script,"source","--outtype","bf16","--model-name",
                   "Theunixroot Qwen4-9B-A3B v3","--use-temp-file","--no-mtp",
                   "--no-lazy","--outfile",bf.name],"convert.log")
        inspect_gguf(bf, header, 32, MANIFEST["results"][INTERMEDIATE])
    if args.stage == "quantize":
        if q3.exists():
            raise FileExistsError(q3.name)
        if shutil.disk_usage(work).free < MANIFEST["results"][FINAL]["bytes"]:
            raise RuntimeError("not enough space for the output model")
        check_inputs(work)
        tensors, offset = inspect_gguf(bf, header, 32, MANIFEST["results"][INTERMEDIATE])
        check_payloads(work/"source", bf, tensors, offset)
        run(work, [work/"win/llama-quantize.exe",bf.name,q3.name,"Q3_K_M","12"], "quantize.log")
    if args.stage in ("quantize","verify","smoke"):
        inspect_gguf(q3, header, 12, MANIFEST["results"][FINAL])
    if args.stage == "smoke":
        prompt = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                  "<|im_start|>user\nReturn the sum of 2 and 3 as a single digit.<|im_end|>\n"
                  "<|im_start|>assistant\n<think></think>")
        run(work, [work/"win/llama-completion.exe","-m",q3.name,"-p",prompt,
                   "-c","4096","-n","12","-t","8","-ngl","0","--temp","0","--seed","735",
                   "--no-warmup","--no-conversation","--no-display-prompt","--simple-io",
                   "--check-tensors"], "smoke.log")
        print("inspect smoke.log for the generated response")


if __name__ == "__main__":
    main()
