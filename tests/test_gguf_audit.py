"""Exercise the offline quantization audit using small, synthetic GGUF files."""
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from tools.gguf_audit import audit


def string(value):
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def model(tensors, size, alignment=32, metadata=()):
    def integer(key, value):
        return string(key) + struct.pack("<II", 4, value)

    entries = [
        integer("general.alignment", alignment),
        string("general.architecture") + struct.pack("<I", 8) + string("qwen35"),
        string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + string("a") + string("二"),
        string("tokenizer.ggml.token_type") + struct.pack("<IIQii", 9, 5, 2, 1, 1),
    ]
    entries.extend(integer("qwen35." + key, value) for key, value in metadata)
    data = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(entries)) + b"".join(entries)
    for name, shape, kind, offset in tensors:
        data += string(name) + struct.pack("<I", len(shape))
        data += b"".join(struct.pack("<Q", n) for n in shape) + struct.pack("<IQ", kind, offset)
    return data + bytes(-len(data) % alignment + size)


class AuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "example.gguf"

    def test_blocks_and_padding(self):
        raw = model([("a", [256], 12, 0), ("b", [256], 13, 192), ("c", [256], 14, 384),
                     ("d", [32], 8, 640), ("e", [2, 3], 0, 704)], 768, alignment=64)
        self.path.write_bytes(raw)
        result = audit(self.path, details=True, expect_sha256=hashlib.sha256(raw).hexdigest())
        self.assertEqual(result["parameters"], 806)
        self.assertEqual(result["payload_bytes"], 588)
        self.assertEqual(result["block_overhead_bytes"], 52)
        self.assertEqual(result["tensor_padding_bytes"], 180)
        self.assertEqual(result["header_bytes"] + result["header_padding_bytes"], len(raw) - 768)
        self.assertEqual(result["payload_bits_per_parameter"], 588 * 8 / 806)
        self.assertEqual(result["file_bits_per_parameter"], len(raw) * 8 / 806)
        self.assertEqual(result["by_tensor"]["e"]["shape"], [2, 3])
        self.assertEqual(result["by_type"]["Q6_K"]["bits_per_parameter"], 6.5625)
        self.assertEqual(result["by_type"]["Q4_K"]["block_overhead_bytes"], 16)
        self.assertNotIn("full_attention_kv_estimate", result)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit(self.path, expect_sha256="0" * 64)

    def test_indexed_and_three_bit_blocks(self):
        for kind,size in [(10,84),(11,110),(16,66),(17,74),(18,98),(19,50),(20,144),
                          (21,110),(22,82),(23,136),(27,2048),(29,56)]:
            with self.subTest(kind=kind):
                self.path.write_bytes(model([("a",[256],kind,0)],size + (-size) % 32))
                result = audit(self.path)
                self.assertEqual(result["payload_bytes"],size)
                self.assertEqual(result["block_overhead_bytes"] is None,kind not in (10,11,27))

    def test_qwen_cache_is_separate(self):
        metadata = [("block_count", 32), ("full_attention_interval", 4), ("attention.head_count_kv", 4),
                    ("attention.key_length", 256), ("attention.value_length", 256)]
        names = [f"blk.{i}.attn_{side}.weight" for i in range(3, 32, 4) for side in "kv"]
        tensors = [(name, [32, 1024], 2, i * 18432) for i, name in enumerate(names)]
        self.path.write_bytes(model(tensors, 16 * 18432, metadata=metadata))
        result = audit(self.path, context=16384)
        self.assertEqual(result["payload_bytes"], 16 * 18432)
        self.assertEqual(result["full_attention_kv_estimate"]["bytes_per_token"], 17408)
        self.assertEqual(result["full_attention_kv_estimate"]["payload_bytes"], 285212672)
        self.path.write_bytes(model(tensors[:-1], 15 * 18432, metadata=metadata))
        with self.assertRaisesRegex(ValueError, "projections"):
            audit(self.path, context=16384)

    def test_reject_inconsistent_data(self):
        valid = model([("a", [8], 0, 0)], 32)
        for reason, raw in [
            ("v3", b"BAD!" + valid[4:]),
            ("Truncated", valid[:13]),
            ("length", valid[:-1]),
            ("length", valid + b"x"),
            ("power of two", model([("a", [8], 0, 0)], 32, alignment=7)),
            ("offset", model([("a", [8], 0, 32)], 32)),
            ("Duplicate", model([("a", [8], 0, 0), ("a", [8], 0, 32)], 64)),
            ("Unsupported", model([("a", [8], 99, 0)], 32)),
            ("row width", model([("a", [128, 2], 12, 0)], 160)),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.path.write_bytes(raw)
                audit(self.path)


if __name__ == "__main__":
    unittest.main()
