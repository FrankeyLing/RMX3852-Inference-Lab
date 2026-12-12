"""Audit one local GGUF v3 file without loading weights into memory or running inference."""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import BinaryIO, NamedTuple


class Layout(NamedTuple):
    name: str
    elements: int
    block_bytes: int
    value_bits: int | None


# Type identifiers and block structs in native/attention/ggml/{include/ggml.h,src/ggml-common.h}.
# These are the layouts used by the project's models. Reject unfamiliar ones rather than
# inferring their sizes from the distance between aligned tensor offsets.
LAYOUTS = {
    0: Layout("F32", 1, 4, 32),
    1: Layout("F16", 1, 2, 16),
    2: Layout("Q4_0", 32, 18, 4),
    8: Layout("Q8_0", 32, 34, 8),
    10: Layout("Q2_K", 256, 84, 2),
    11: Layout("Q3_K", 256, 110, 3),
    12: Layout("Q4_K", 256, 144, 4),
    13: Layout("Q5_K", 256, 176, 5),
    14: Layout("Q6_K", 256, 210, 6),
    # IQ formats encode groups of values by index. Their nominal bit count is
    # not a physical field width. Report actual payload without inferring overhead.
    16: Layout("IQ2_XXS", 256, 66, None),
    17: Layout("IQ2_XS", 256, 74, None),
    18: Layout("IQ3_XXS", 256, 98, None),
    19: Layout("IQ1_S", 256, 50, None),
    20: Layout("IQ4_NL", 32, 18, None),
    21: Layout("IQ3_S", 256, 110, None),
    22: Layout("IQ2_S", 256, 82, None),
    23: Layout("IQ4_XS", 256, 136, None),
    27: Layout("I64", 1, 8, 64),
    29: Layout("IQ1_M", 256, 56, None),
    30: Layout("BF16", 1, 2, 16),
}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


class Reader:
    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size

    def read(self, size: int) -> bytes:
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("Truncated GGUF header")
        return data

    def number(self, fmt: str):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def skip(self, size: int) -> None:
        if size > self.size - self.stream.tell():
            raise ValueError("Metadata exceeds file length")
        self.stream.seek(size, os.SEEK_CUR)

    def name(self) -> str:
        size = self.number("Q")
        if not 0 < size <= 65535:
            raise ValueError("Invalid GGUF name length")
        name = self.read(size).decode("utf-8")
        if "\0" in name:
            raise ValueError("Embedded null in GGUF name")
        return name

    def metadata(self) -> dict:
        values = {}
        for _ in range(self.number("Q")):
            key, kind = self.name(), self.number("I")
            if key in values:
                raise ValueError(f"Duplicate metadata key {key}")
            if key in ("general.alignment", "general.file_type") and kind != 4:
                raise ValueError(f"{key} must be uint32")
            if key == "general.architecture":
                if kind != STRING:
                    raise ValueError("Architecture must be a string")
                values[key] = self.name()
            elif kind in SCALARS:
                values[key] = self.number(SCALARS[kind])
            else:
                # Skip tokenizer strings, templates and other arrays without retaining them.
                values[key] = None
                count = 1
                if kind == ARRAY:
                    kind, count = self.number("I"), self.number("Q")
                if kind == STRING:
                    for _ in range(count):
                        self.skip(self.number("Q"))
                elif kind in SCALARS:
                    self.skip(count * struct.calcsize("<" + SCALARS[kind]))
                else:
                    raise ValueError(f"Unsupported metadata type {kind}")
        return values


def qwen_cache(metadata: dict, tensors: dict, context: int) -> dict:
    """Estimate only the app's full-attention key and value payload, excluding recurrent state."""
    if metadata.get("general.architecture") != "qwen35" or context <= 0:
        raise ValueError("Cache estimate requires qwen35 and a positive context")

    def positive(key: str) -> int:
        value = metadata.get("qwen35." + key)
        if type(value) is not int or value < 1:
            raise ValueError(f"Missing or invalid qwen35.{key}")
        return value

    layers = positive("block_count")
    interval = positive("full_attention_interval")
    heads = positive("attention.head_count_kv")
    block = LAYOUTS[8]  # native/session/policy.hpp requires q8_0 for both K and V.
    if interval > layers or layers // interval > len(tensors):
        raise ValueError("Invalid full-attention layer count")
    full = range(interval - 1, layers, interval)
    per_token = 0
    for side, key in (("k", "key_length"), ("v", "value_length")):
        width = heads * positive("attention." + key)
        suffix = f".attn_{side}.weight"
        actual = {name: t["shape"] for name, t in tensors.items() if name.endswith(suffix)}
        expected = {f"blk.{i}{suffix}" for i in full}
        if (actual.keys() != expected or width % block.elements or
                any(len(shape) != 2 or shape[1] != width for shape in actual.values())):
            raise ValueError(f"Inconsistent qwen35 {side} projections or cache width")
        per_token += len(full) * (width // block.elements) * block.block_bytes
    return {"type": block.name, "full_attention_layers": len(full), "kv_heads": heads,
            "bytes_per_token": per_token, "context": context, "payload_bytes": per_token * context}


def inspect(reader: Reader, context: int | None, details: bool) -> dict:
    if reader.read(4) != b"GGUF" or reader.number("I") != 3:
        raise ValueError("Expected a little-endian GGUF v3 file")
    count = reader.number("Q")
    if not count:
        raise ValueError("No tensors in file")
    metadata = reader.metadata()
    alignment = metadata.get("general.alignment", 32)
    if not alignment or alignment & (alignment - 1):
        raise ValueError("Alignment must be a positive power of two")

    def padded(size: int) -> int:
        return size + (-size % alignment)

    tensors, groups = {}, {}
    cursor = 0
    for _ in range(count):
        name, rank = reader.name(), reader.number("I")
        if name in tensors or not 1 <= rank <= 4:
            raise ValueError(f"Duplicate name or invalid rank for tensor {name}")
        shape = [reader.number("Q") for _ in range(rank)]
        kind, offset = reader.number("I"), reader.number("Q")
        if kind not in LAYOUTS:
            raise ValueError(f"Unsupported tensor type {kind} for {name}")
        layout = LAYOUTS[kind]
        if not all(shape) or shape[0] % layout.elements:
            raise ValueError(f"Invalid row width or empty dimension for {name}")
        if offset != cursor:
            raise ValueError(f"Unexpected offset for {name}: {offset}, expected {cursor}")
        n = math.prod(shape)
        size = n // layout.elements * layout.block_bytes
        cursor += padded(size)
        tensors[name] = {"shape": shape, "type": layout.name, "parameters": n, "payload_bytes": size}
        group = groups.setdefault(layout.name, {
            "tensors": 0, "parameters": 0, "payload_bytes": 0, "block_overhead_bytes": 0,
            "elements_per_block": layout.elements, "bytes_per_block": layout.block_bytes,
            "value_bits": layout.value_bits,
            "bits_per_parameter": layout.block_bytes * 8 / layout.elements,
        })
        group["tensors"] += 1
        group["parameters"] += n
        group["payload_bytes"] += size
        if layout.value_bits is None:
            group["block_overhead_bytes"] = None
        else:
            group["block_overhead_bytes"] += size - n * layout.value_bits // 8

    header = reader.stream.tell()
    if padded(header) + cursor != reader.size:
        raise ValueError("File length disagrees with aligned tensor sizes")
    parameters = sum(g["parameters"] for g in groups.values())
    payload = sum(g["payload_bytes"] for g in groups.values())
    result = {
        "architecture": metadata.get("general.architecture"),
        "file_type": metadata.get("general.file_type"),
        "tensors": count, "parameters": parameters, "file_bytes": reader.size,
        "header_bytes": header, "header_padding_bytes": padded(header) - header,
        "tensor_padding_bytes": cursor - payload, "payload_bytes": payload,
        "block_overhead_bytes": (sum(g["block_overhead_bytes"] for g in groups.values())
                                 if all(g["value_bits"] is not None for g in groups.values()) else None),
        "file_bits_per_parameter": reader.size * 8 / parameters,
        "payload_bits_per_parameter": payload * 8 / parameters,
        "by_type": groups,
    }
    if context is not None:
        result["full_attention_kv_estimate"] = qwen_cache(metadata, tensors, context)
    if details:
        result["by_tensor"] = tensors
    return result


def audit(path: Path, *, context: int | None = None, details: bool = False,
          expect_sha256: str | None = None) -> dict:
    if expect_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", expect_sha256):
        raise ValueError("Expected a 64-digit hexadecimal SHA-256 digest")
    with path.open("rb") as stream:
        result = inspect(Reader(stream), context, details)
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expect_sha256 is not None and digest != expect_sha256.lower():
        raise ValueError(f"SHA-256 mismatch, found {digest}")
    result["sha256"] = digest
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--expect-sha256", help="Reject a different file digest")
    parser.add_argument("--tensors", action="store_true", help="Include individual shapes and layouts")
    parser.add_argument("--context", type=int, help="Estimate qwen35 Q8_0 full-attention cache only")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.path, context=args.context, details=args.tensors,
                               expect_sha256=args.expect_sha256), indent=2))
    except (OSError, ValueError) as error:
        sys.exit(f"Could not audit model: {error}")
