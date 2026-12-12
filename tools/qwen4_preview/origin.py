"""Pinned byte ranges used to reconstruct AGofficial's Qwen4 preview."""
import concurrent.futures as cf
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import threading
import time

import numpy as np
import requests

from verify import fingerprint, gg_info

MANIFEST = json.loads(Path(__file__).with_name("sources.json").read_text("utf-8"))
BASE = MANIFEST["base"]
PREVIEW = MANIFEST["preview"]
REF = Path("reference.gguf")
PART = 16 * 1024**2
SOURCE = Path("source")
PREFIX = "model.language_model.layers.1.ple.ple_embedding."
TABLE = PREFIX + "ngram_embedding.shard_"


def match_file(path, key):
    expected = MANIFEST["output"][key]
    if path.stat().st_size != expected["bytes"] or fingerprint(path) != expected["sha256"]:
        raise ValueError(f"Unexpected length or SHA-256 digest for {key}")
    print("VERIFIED", key, expected["bytes"], expected["sha256"], flush=True)


def download(task):
    """No redirect URLs or authorization headers are stored on disk."""
    repo, name, start, size, path = task
    target = repo["files"][name]
    assert start >= 0 and size > 0 and start + size <= target["bytes"]
    if path.is_file() and path.stat().st_size == size:
        return
    url = f"https://huggingface.co/{repo['id']}/resolve/{repo['commit']}/{name}"
    end = start + size - 1
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(8):
        try:
            client = getattr(thread_local, "session", None)
            if client is None:
                client = thread_local.session = requests.Session()
                client.headers.update({"Accept-Encoding": "identity"})
            if "sha256" in target:
                with locks[name]:
                    if name not in delivery or time.monotonic() - delivery[name][0] > 2400:
                        with client.head(url, allow_redirects=False, timeout=(12, 40)) as r:
                            if r.status_code not in (302, 307):
                                raise IOError("No redirect")
                            assert int(r.headers["X-Linked-Size"]) == target["bytes"]
                            assert r.headers["X-Linked-Etag"].strip('"') == target["sha256"]
                            assert r.headers["X-Repo-Commit"] == repo["commit"]
                            delivery[name] = time.monotonic(), r.headers["Location"]
                    link = delivery[name][1]
            else:
                link = url
            with client.get(link, headers={"Range": f"bytes={start}-{end}"},
                            stream=True, timeout=(12, 60)) as r:
                if r.status_code == 403:
                    delivery.pop(name, None)
                full = start == 0 and size == target["bytes"]
                if not (full and r.status_code == 200):
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{target['bytes']}":
                        raise IOError("Invalid byte range")
                data = r.content
                if len(data) != size:
                    raise IOError("Short range")
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(path)
            return
        except (OSError, requests.RequestException) as err:
            print("RETRY", name, start, attempt + 1, type(err).__name__, flush=True)
            if attempt == 7:
                raise RuntimeError(f"Failed to retrieve {name} range at {start}") from None
            time.sleep(min(2 ** attempt, 20))


thread_local = threading.local()
delivery = {}
locks = {name: threading.Lock() for repo in (BASE, PREVIEW) for name in repo["files"]}


def batch(tasks, workers):
    with cf.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(download, t) for t in tasks]
        for i, f in enumerate(cf.as_completed(futures), 1):
            f.result()
            if i % 64 == 0 or i == len(futures):
                print("FILES", i, len(futures), flush=True)


def preview(workers):
    name, info = next(iter(PREVIEW["files"].items()))
    if not REF.is_file():
        tasks = [(PREVIEW, name, a, min(PART, info["bytes"] - a), Path("reference") / str(a))
                 for a in range(0, info["bytes"], PART)]
        batch(tasks, workers)
        tmp = REF.with_suffix(".part")
        with tmp.open("wb") as dst:
            for *_, path in tasks:
                dst.write(path.read_bytes())
        assert fingerprint(tmp) == info["sha256"]
        tmp.rename(REF)
    assert REF.stat().st_size == info["bytes"] and fingerprint(REF) == info["sha256"]
    m, t, offset = gg_info(REF)
    assert m["general.architecture"] == "qwen4exp" and len(t) == 882
    assert m["qwen4exp.expert_count"] == 48 and m["qwen4exp.expert_used_count"] == 8
    return m, t, offset


def metadata(mm, workers):
    tasks = []
    for name, info in BASE["files"].items():
        size = 196608 if name.endswith(".safetensors") else info["bytes"]
        tasks.append((BASE, name, 0, size, Path("metadata") / name))
    batch(tasks, workers)
    tensors = {}
    SOURCE.mkdir(exist_ok=True)
    for _, name, _, _, path in tasks:
        data = path.read_bytes()
        info = BASE["files"][name]
        if name.endswith(".safetensors"):
            n = 8 + struct.unpack_from("<Q", data)[0]
            assert 8 < n <= len(data)
            header = json.loads(data[8:n])
            header.pop("__metadata__", None)
            assert n + max(x["data_offsets"][1] for x in header.values()) == info["bytes"]
            for key, desc in header.items():
                first, last = desc["data_offsets"]
                assert key not in tensors and 0 <= first < last <= info["bytes"] - n
                assert last - first == math.prod(desc["shape"]) * {"BF16": 2, "I64": 8}[desc["dtype"]]
                tensors[key] = (name, first + n, desc["shape"], desc["dtype"])
            continue
        if "sha256" in info:
            assert hashlib.sha256(data).hexdigest() == info["sha256"]
        else:
            assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == info["blob"]
        if name == "config.json":
            config = json.loads(data)
            text = config["text_config"]
            assert text["num_hidden_layers"] == 40 and text["num_experts"] == 256
            text.update(num_experts=48, split_ngram_parts=1, ngram_vocab_size_base=74000, mtp_num_hidden_layers=0)
            text.pop("mtp")
            data = json.dumps(config, indent=2).encode("ascii")
        elif name == "tokenizer-compat/chat_template.jinja":
            data = mm["tokenizer.chat_template"].encode("utf8")
        dest = SOURCE / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
    canonical = json.dumps(tensors, separators=(",", ":"), sort_keys=True).encode("ascii")
    assert hashlib.sha256(canonical).hexdigest() == MANIFEST["tensor_index_sha256"]
    constants = []
    for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        shard, pos, shape, kind = tensors[PREFIX + name]
        assert kind == "I64" and len(shape) == 1
        constants.append((BASE, shard, pos, shape[0] * 8, Path("metadata") / name))
    batch(constants, workers)
    multipliers, offsets, widths = (np.fromfile(t[-1], dtype="<i8").tolist() for t in constants)
    assert multipliers == mm["qwen4exp.ple.layer_multipliers"]
    assert offsets == MANIFEST["original_head_offsets"] == [sum(widths[:i]) for i in range(16)]
    assert sum(widths) == 160003086  # the remaining 498 rows pad the final shard
    return tensors


def routing(tensors, tt, start, workers):
    tasks = []
    for i in range(40):
        name, pos, shape, kind = tensors[f"model.language_model.layers.{i}.mlp.gate.weight"]
        assert shape == [256, 2048] and kind == "BF16"
        tasks.append((BASE, name, pos, 256 * 4096, Path("routers") / str(i)))
    batch(tasks, workers)
    experts, gates = [], []
    with REF.open("rb") as f:
        for i, (*_, path) in enumerate(tasks):
            data = path.read_bytes()
            lookup = {data[j*4096:(j+1)*4096]: j for j in range(256)}
            assert len(lookup) == 256
            shape, kind, offset = tt[f"blk.{i}.ffn_gate_inp.weight"]
            assert shape == [2048, 48] and kind == 0
            f.seek(start + offset)
            raw = np.frombuffer(f.read(48 * 8192), "<u4").reshape(48, 2048)
            assert not (raw & 65535).any()
            selected = [lookup[row.tobytes()] for row in (raw >> 16).astype("<u2")]
            assert len(set(selected)) == 48
            experts.append(selected)
            gates.append(b"".join(data[j*4096:(j+1)*4096] for j in selected))
    assert hashlib.sha256(np.asarray(experts, dtype="u1").tobytes()).hexdigest() == MANIFEST["expert_ids_sha256"]
    Path("experts.json").write_text(json.dumps(experts), encoding="ascii")
    return experts, gates
