"""Read GGUF v3 metadata and tensor descriptors independently of the converter."""
import hashlib
import math
from pathlib import Path
import struct


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gg_info(path):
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


def compare(path, ref, file_type):
    meta, tensors, offset = gg_info(path)
    original, published, ref_offset = gg_info(ref)
    assert meta["general.architecture"] == "qwen4exp"
    assert meta["general.file_type"] == file_type
    for key in original:
        if key.startswith(("qwen4exp.", "tokenizer.")):
            assert meta[key] == original[key], key
    assert tensors.keys() == published.keys()
    assert sum(math.prod(s) for s, _, _ in tensors.values()) == 8999835008
    for name, (shape, kind, _) in tensors.items():
        expected = published[name][0]
        if file_type == 32 and name.endswith(".ffn_gate_inp_shexp.weight"):
            # The single row is retained until the quantizer drops the trailing dimension.
            assert shape == [2048, 1] and kind == 0 and expected == [2048]
        else:
            assert shape == expected, name
        if file_type == 32:
            assert kind in (0, 1, 30)
    if file_type == 12:
        assert tensors["per_layer_token_embd.weight"][1] == 2
        assert any(kind == 11 for _, kind, _ in tensors.values())
    with path.open("rb") as output, ref.open("rb") as source:
        for i in range(40):
            key = f"blk.{i}.ffn_gate_inp.weight"
            assert tensors[key][:2] == ([2048, 48], 0)
            output.seek(offset + tensors[key][-1])
            source.seek(ref_offset + published[key][-1])
            assert output.read(48 * 8192) == source.read(48 * 8192), key
    print("VERIFIED", file_type, "882 tensors, 1920 router rows, architecture and tokenizer")
