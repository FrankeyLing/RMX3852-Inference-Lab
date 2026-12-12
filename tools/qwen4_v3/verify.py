"""Read GGUF v3 metadata and tensor descriptors independently of the converter."""
import hashlib
import math
from pathlib import Path
import struct


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gg_info(path):
    if not __debug__:
        raise RuntimeError("do not disable GGUF parser assertions")
    kinds = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
             10: "Q", 11: "q", 12: "d"}
    with Path(path).open("rb") as f:
        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            length = number("Q")
            assert length < 100_000_000
            return f.read(length).decode("utf-8")

        def array():
            element, num = number("I"), number("Q")
            if element == 8:
                start = f.tell()
                for _ in range(num):
                    f.seek(number("Q"), 1)
                length = f.tell() - start
                f.seek(start)
                return num, hashlib.sha256(f.read(length)).hexdigest()
            fmt = "<" + str(num) + kinds[element]
            raw = f.read(struct.calcsize(fmt))
            if num < 5000:
                return list(struct.unpack(fmt, raw))
            return num, hashlib.sha256(raw).hexdigest()

        assert f.read(4) == b"GGUF" and number("I") == 3
        count, pairs = number("Q"), number("Q")
        assert count == 882 and 0 < pairs < 1000
        metadata, tensors = {}, {}
        for _ in range(pairs):
            name, kind = string(), number("I")
            assert name not in metadata
            metadata[name] = string() if kind == 8 else array() if kind == 9 else number(kinds[kind])
        for _ in range(count):
            name, rank = string(), number("I")
            assert name not in tensors and 1 <= rank <= 4
            shape = [number("Q") for _ in range(rank)]
            assert all(shape)
            tensors[name] = shape, number("I"), number("Q")
        assert metadata.get("general.alignment", 32) == 32
        return metadata, tensors, (f.tell() + 31) & ~31



def validate_source(source):
    import json
    from collections import Counter

    index = json.loads((source/"model.safetensors.index.json").read_text("utf8"))
    expected = index["weight_map"]
    shards = sorted(source.glob("*.safetensors"))
    assert len(shards) == 5 and {p.name for p in shards} == set(expected.values())
    seen = {}
    counts = Counter()
    for path in shards:
        with path.open("rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        end = 0
        for key, spec in sorted(header.items(), key=lambda kv:kv[1]["data_offsets"][0]):
            assert key not in seen and expected[key] == path.name
            seen[key] = path.name
            kind = spec["dtype"]
            count = math.prod(spec["shape"])
            start = end
            end += count * {"BF16": 2, "I64": 8}[kind]
            assert spec["data_offsets"] == [start, end]
            counts[kind] += count
        assert 8 + length + end == path.stat().st_size
    assert seen == expected and len(seen) == 975
    assert counts == {"BF16": 8999892096, "I64": 35}
    assert counts["BF16"] * 2 + counts["I64"] * 8 == index["metadata"]["total_size"]
    print("source index verified", len(seen), dict(counts), flush=True)


def inspect_gguf(path, header, file_type, spec):
    from collections import Counter

    meta, tensors, data_start = gg_info(path)
    ref, published, _ = gg_info(header)
    assert meta["general.architecture"] == "qwen4exp"
    assert meta["general.file_type"] == file_type
    for k in ref:
        if k.startswith(("qwen4exp.", "tokenizer.")):
            assert meta[k] == ref[k], k
    assert tensors.keys() == published.keys()
    types = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
             11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
             14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2)}
    counts = Counter()
    params = position = 0
    for name, (shape, kind, offset) in sorted(tensors.items(), key=lambda kv:kv[1][2]):
        target = published[name][0]
        if file_type == 32 and name.endswith(".ffn_gate_inp_shexp.weight"):
            # b13171 retains this singleton row until quantization.
            assert shape == [2048, 1] and kind == 0 and target == [2048]
        else:
            assert shape == target, name
        label, group, size = types[kind]
        assert offset == position and shape[0] % group == 0, name
        n = math.prod(shape)
        position += n//group*size
        position = (position+31) & ~31
        counts[label] += 1
        params += n
    assert data_start + position == path.stat().st_size == spec["bytes"]
    assert params == 8999892096 and counts == spec["counts"]
    if file_type == 12:
        assert tensors["per_layer_token_embd.weight"][:2] == ([128,1185792],2)
    digest = fingerprint(path)
    print("GGUF", file_type, "parameters", params, "tensors", len(tensors),
          "types", dict(counts), "sha256", digest, flush=True)
    assert digest == spec["sha256"], "file digest mismatch"
    return tensors, data_start


def check_payloads(source, intermediate, tensors, data_start):
    import json
    from contextlib import ExitStack

    index = json.loads((source/"model.safetensors.index.json").read_text("utf8"))["weight_map"]
    with ExitStack() as stack:
        refs = {}
        for filename in sorted(set(index.values())):
            f = stack.enter_context((source/filename).open("rb"))
            length, = struct.unpack("<Q", f.read(8))
            refs[filename] = (f, 8+length, json.loads(f.read(length)))
        out = stack.enter_context(intermediate.open("rb"))

        def compare(src, dest, piece=None):
            f, base, descriptors = refs[index[src]]
            spec = descriptors[src]
            shape, kind, offset = tensors[dest]
            assert kind == 30 and spec["dtype"] == "BF16"
            a, b = spec["data_offsets"]
            length = math.prod(shape)*2
            assert b-a == length*(1 if piece is None else 2)
            out.seek(data_start+offset)
            block = 512*2048*2 if piece is not None else 8*1024**2
            for pos in range(0, length, block):
                n = min(block, length-pos)
                # For each expert the source stacks gate followed by up.
                f.seek(base+a+(pos if piece is None else pos*2+piece*block))
                payload = f.read(n)
                assert len(payload) == n and payload == out.read(n), (src,dest,pos)
            return length//2

        total = 0
        for layer in range(40):
            s = f"model.layers.{layer}.mlp.experts."
            d = f"blk.{layer}.ffn_"
            total += compare(s+"down_proj", d+"down_exps.weight")
            total += compare(s+"gate_up_proj", d+"gate_exps.weight", 0)
            total += compare(s+"gate_up_proj", d+"up_exps.weight", 1)
            print("verified expert payloads", layer, flush=True)
        total += compare("lm_head.weight", "output.weight")
        total += compare("model.embed_tokens.weight", "token_embd.weight")
        total += compare("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                         "per_layer_token_embd.weight")
        assert total == 7208697856
        print("identical source BF16 parameters", total, flush=True)
