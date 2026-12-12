"""Rebuild Qwen4-9B-Preview-Q3_K_M from Qwen's original BF16 tensors on Windows."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import zipfile

from origin import MANIFEST, REF, SOURCE, match_file, metadata, preview, routing
from verify import compare, fingerprint
from weights import body, embeddings

HERE = Path(__file__).resolve().parent
BF = Path("Qwen4-9B-Preview-BF16.gguf")
FINAL = Path("Qwen4-9B-Preview-Q3_K_M.gguf")


def unpack(archive, label, directory):
    if fingerprint(archive) != MANIFEST["converter"][label]["sha256"]:
        raise ValueError(f"Unexpected {label} archive digest")
    with zipfile.ZipFile(archive) as z:
        if label == "source":
            assert z.comment.decode("ascii") == MANIFEST["converter"]["commit"]
        for item in z.infolist():
            # The archive is pinned. Only unpack the converter and native runtime.
            root = "llama.cpp-b13171/"
            if label == "source" and not item.filename.startswith(
                    (root + "convert_hf_to_gguf.py", root + "conversion/", root + "gguf-py/")):
                continue
            dest = directory / item.filename
            if not dest.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Unexpected member path")
            z.extract(item, directory)


def write_index():
    mapping = {}
    total = 0
    for name in ["body.safetensors", "ple.safetensors"]:
        with (SOURCE / name).open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            desc = json.loads(f.read(size))
            for key in desc:
                assert key not in mapping
                mapping[key] = name
            total += (SOURCE / name).stat().st_size - 8 - size
    assert total == 8999835008 * 2 + 35 * 8 and len(mapping) == 975
    index = {"metadata": {"total_size": total}, "weight_map": mapping}
    (SOURCE / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="ascii")


def build(args):
    work = args.work_dir.resolve()
    runtime = work / "runtime"
    source_archive, runtime_archive = args.source_zip.resolve(), args.runtime_zip.resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    marker = work / ".rebuild-ag"
    if not marker.is_file() and any(work.iterdir()):
        raise ValueError("Choose an empty directory for the first build")
    marker.touch()
    cache = work / "cache"
    cache.mkdir(exist_ok=True)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                      HF_HOME=str(cache), HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TORCH_HOME=str(cache), XDG_CACHE_HOME=str(cache), LLAMA_CACHE=str(cache),
                      TEMP=str(cache), TMP=str(cache), TMPDIR=str(cache), OMP_NUM_THREADS="8",
                      MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    unpack(source_archive, "source", work)
    unpack(runtime_archive, "runtime", runtime)
    print("Free bytes", shutil.disk_usage(work).free, flush=True)
    mm, tt, start = preview(args.workers)
    tensors = metadata(mm, args.workers)
    ids, gates = routing(tensors, tt, start, args.workers)
    body(tensors, ids, gates, args.workers)
    embeddings(tensors, mm, tt, start, runtime, args.workers, args.match_threads)
    write_index()
    if not BF.is_file():
        temp = Path("rebuild-BF16.gguf")
        subprocess.run([sys.executable, "-B", "-u", HERE / "convert.py", SOURCE,
                        "--no-mtp", "--outtype", "bf16", "--model-name",
                        "Qwen4 9B Preview reconstructed from AGofficial routing",
                        "--use-temp-file", "--no-lazy", "--outfile", temp], check=True)
        match_file(temp, "bf16")
        temp.rename(BF)
    match_file(BF, "bf16")
    compare(BF, REF, 32)
    if not FINAL.is_file():
        temp = Path("rebuild-Q3_K_M.gguf")
        subprocess.run([runtime / "llama-quantize.exe", BF, temp, "Q3_K_M", "12"], check=True)
        match_file(temp, "q3")
        temp.rename(FINAL)
    match_file(FINAL, "q3")
    compare(FINAL, REF, 12)
    prompt = ("<|im_start|>user\nReturn only the number obtained by adding 2 and 3.<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    subprocess.run([runtime / "llama-completion.exe", "-m", FINAL, "-p", prompt, "-c", "4096",
                    "-n", "12", "-t", "8", "-ngl", "0", "--temp", "0", "--seed", "735", "--no-warmup",
                    "--no-conversation", "--no-display-prompt", "--simple-io", "--check-tensors"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-zip", required=True, type=Path)
    parser.add_argument("--runtime-zip", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--match-threads", required=True, type=int)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so that data checks remain enabled")
    if os.name != "nt" or args.workers < 1 or args.match_threads < 1:
        parser.error("Requires Windows and positive worker counts")
    build(args)
