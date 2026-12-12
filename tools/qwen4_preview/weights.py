"""Select original expert rows and recover high precision n-gram embeddings."""
import bisect
import concurrent.futures as cf
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from origin import BASE, MANIFEST, PART, PREFIX, REF, SOURCE, TABLE, batch, match_file


def header(desc):
    data = json.dumps(desc, separators=(",", ":")).encode("ascii")
    data += b" " * (-len(data) % 8)
    return struct.pack("<Q", len(data)) + data


def body(tensors, experts, gates, workers):
    out = SOURCE / "body.safetensors"
    if out.exists():
        match_file(out, "body")
        return
    desc, spans, routers = {}, {}, {}
    size = 0
    for key, (name, pos, shape, dtype) in sorted(tensors.items()):
        if not (key.startswith("model.language_model.") or key == "lm_head.weight"):
            continue
        if ".ple_embedding." in key:
            continue
        assert dtype == "BF16"
        shape = shape.copy()
        is_gate = key.endswith(".mlp.gate.weight")
        sparse = ".mlp.experts." in key
        if sparse or is_gate:
            layer = int(key.split(".")[3])
            assert shape[0] == 256
            shape[0] = 48
        start = size
        size += math.prod(shape) * 2
        desc[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, size])
        if is_gate:
            routers[start] = gates[layer]
        elif sparse:
            stride = math.prod(shape[1:]) * 2
            for slot, original in enumerate(experts[layer]):
                spans.setdefault(name, []).append((pos + original * stride, stride, start + slot * stride))
        else:
            spans.setdefault(name, []).append((pos, size - start, start))
    assert len(desc) == 971 and len(routers) == 40 and size == 17696221440
    # Coalesce strictly adjacent source spans, retaining physical destinations in router order.
    jobs = []
    for name, sections in spans.items():
        for pos, length, offset in sorted(sections):
            while length:
                if (not jobs or jobs[-1][0] != name or jobs[-1][1] + jobs[-1][2] != pos
                        or jobs[-1][2] == PART):
                    jobs.append([name, pos, 0, []])
                job = jobs[-1]
                count = min(length, PART - job[2])
                job[3].append((offset, count))
                job[2] += count
                pos += count
                offset += count
                length -= count
    tasks = [(BASE, name, pos, count, Path("spans") / f"{name[:11]}-{pos}-{count}") for name, pos, count, _ in jobs]
    batch(tasks, workers)
    tmp = out.with_suffix(".part")
    head = header(desc)
    with tmp.open("wb") as f:
        f.write(head)
        f.truncate(len(head) + size)
        for pos, value in routers.items():
            f.seek(len(head) + pos)
            f.write(value)
        for (*_, segments), (*_, path) in zip(jobs, tasks, strict=True):
            raw = memoryview(path.read_bytes())
            for pos, length in segments:
                f.seek(len(head) + pos)
                f.write(raw[:length])
                raw = raw[length:]
            assert not raw
    match_file(tmp, "body")
    tmp.rename(out)


def encode_function(runtime):
    fn = c.CDLL(str((runtime / "ggml-base.dll").resolve())).ggml_quantize_chunk
    fn.argtypes = [c.c_int, c.c_void_p, c.c_void_p, c.c_int64, c.c_int64, c.c_int64, c.c_void_p]
    fn.restype = c.c_size_t

    def encode(values):
        raw = values.astype("<u4")
        raw <<= 16
        output = np.empty((len(values), 72), dtype="u1")
        count = fn(20, raw.ctypes.data, output.ctypes.data, 0, len(values), 128, None)
        assert count == output.nbytes
        return output

    return encode


def embeddings(tensors, mm, tt, start, runtime, workers, threads):
    out = SOURCE / "ple.safetensors"
    if out.exists():
        match_file(out, "ple")
        return
    shape, kind, offset = tt["per_layer_token_embd.weight"]
    assert shape == [128, 1185346] and kind == 20
    with REF.open("rb") as f:
        f.seek(start + offset)
        codes = f.read(shape[1] * 72)
    lookup = {}
    for i in range(0, len(codes), 72):
        lookup.setdefault(codes[i:i+72], []).append(i // 72)
    empty = lookup.pop(bytes(72))
    assert len(lookup) == 1180921 and len(empty) == 59
    source_heads = MANIFEST["original_head_offsets"]
    target_heads = mm["qwen4exp.ple.head_offsets"]
    tasks = []
    for shard in range(128):
        name, pos, dims, dtype = tensors[f"{TABLE}{shard}.weight"]
        assert dtype == "BF16" and dims == [1250028, 128]
        for row in range(0, dims[0], PART // 256):
            length = min(PART, (dims[0] - row) * 256)
            path = Path("table") / str(shard * dims[0] + row)
            tasks.append((BASE, name, pos + row * 256, length, path))
    encode = encode_function(runtime)
    encode(np.zeros((1, 128), dtype="<u2"))
    assigned = np.full(1185346, -1, dtype="<i8")
    result = np.zeros((1185346, 128), dtype="<u2")
    digest = hashlib.sha256()

    def match(task):
        path = task[-1]
        values = np.fromfile(path, dtype="<u2").reshape(-1, 128)
        origin = int(path.name)
        # Only the row identifiers are derived from the published quantization.
        # Every nonempty output row receives its original BF16 bits.
        matches = []
        for i, code in enumerate(encode(values)):
            rows = lookup.get(code.tobytes())
            if rows:
                group = bisect.bisect_right(source_heads, origin + i)
                for dest in rows:
                    if group == bisect.bisect_right(target_heads, dest):
                        matches.append((dest, origin + i, values[i].copy()))
        return matches

    with cf.ThreadPoolExecutor(threads) as pool:
        pending = []
        for i in range(0, len(tasks), 128):
            group = tasks[i:i+128]
            batch(group, workers)
            for task in group:
                digest.update(task[-1].read_bytes())
                pending.append(pool.submit(match, task))
            finished = [job for job in pending if job.done()]
            for job in finished:
                pending.remove(job)
                for dest, src, values in job.result():
                    assert assigned[dest] == -1
                    result[dest] = values
                    assigned[dest] = src
            print("PLE rows", int((assigned >= 0).sum()), "of 1185287", flush=True)
        for job in pending:
            for dest, src, values in job.result():
                assert assigned[dest] == -1
                result[dest] = values
                assigned[dest] = src
    assert digest.hexdigest() == MANIFEST["original_table_sha256"]
    assert np.flatnonzero(assigned < 0).tolist() == empty
    assert hashlib.sha256(assigned.tobytes()).hexdigest() == MANIFEST["assignment_sha256"]
    np.save("ple-rows.npy", assigned, allow_pickle=False)
    desc = {}
    buf = bytearray()
    for suffix, key in [("layer_multipliers", "layer_multipliers"), ("ngram_heads_offsets", "head_offsets"),
                        ("ngram_heads_vocab_sizes", "head_vocab_sizes")]:
        value = np.asarray(mm["qwen4exp.ple." + key], dtype="<i8")
        desc[PREFIX + suffix] = dict(dtype="I64", shape=list(value.shape), data_offsets=[len(buf), len(buf) + value.nbytes])
        buf += value.tobytes()
    desc[TABLE + "0.weight"] = dict(dtype="BF16", shape=list(result.shape), data_offsets=[len(buf), len(buf) + result.nbytes])
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        f.write(header(desc))
        f.write(buf)
        f.write(memoryview(result))
    match_file(tmp, "ple")
    tmp.rename(out)
