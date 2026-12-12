"""Check source-only invariants without a device, compiler, or downloads."""
import re
import subprocess
import unittest
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class SourceTests(unittest.TestCase):
    def test_offline_manifest(self):
        manifest = ElementTree.parse(ROOT / "android/AndroidManifest.xml").getroot()
        android = "{http://schemas.android.com/apk/res/android}"
        permissions = {p.get(android + "name") for p in manifest if p.tag.startswith("uses-permission")}
        self.assertNotIn("android.permission.INTERNET", permissions)
        self.assertEqual(manifest.find("application").get(android + "allowBackup"), "false")

    def test_model_table(self):
        source = (ROOT / "android/src/cn/local/codebook/ModelStore.java").read_text("utf-8")
        names = re.findall(r'"([\w.-]+\.gguf)"', source)
        digests = re.findall(r'"([a-f0-9]{64})"', source)
        sizes = re.findall(r'\b([0-9]{8,})L\b', source)
        page = (ROOT / "docs/models.md").read_text("utf-8")
        rows = [s for s in page.splitlines() if s.startswith("| ") and ".gguf`]" in s]
        local = {"Qwen4-9B-A3B-v3-Q3_K_M.gguf": "../tools/qwen4_v3/README.md",
                 "Qwen4-9B-Preview-Q3_K_M.gguf": "../tools/qwen4_preview/README.md"}
        self.assertEqual(len(set(names)), 16)
        self.assertEqual(len(set(digests)), len(names))
        for name, digest, size, row in zip(names, digests, sizes, rows, strict=True):
            download = "mmproj-F16.gguf" if name.startswith("mmproj-") else name
            self.assertIn(name, page)
            self.assertIn(digest[:12], row)
            self.assertIn(format(int(size), ","), row)
            if name in local:
                self.assertIn(f"[`{name}`]({local[name]})", row)
                self.assertTrue((ROOT / "docs" / local[name]).is_file())
            else:
                subdir = "UD-IQ1_S/" if name.startswith("Qwen4-35B-A3B-UD-IQ1_S-") else ""
                self.assertRegex(row, r"/blob/[a-f0-9]{40}/" + subdir + re.escape(download) + r"\)")

    def test_local_document_links(self):
        for doc in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
            for url in re.findall(r"\]\(([^)]+)\)", doc.read_text("utf-8")):
                if url.startswith("https://"):
                    continue
                path = (doc.parent / url.split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(ROOT) and path.exists(), url)

    @unittest.skipUnless((ROOT / ".git").exists(), "Requires a Git checkout")
    def test_local_outputs_are_ignored(self):
        paths = [".local/test.p12", ".local/test.pass", ".deps/runtime", "build/android/codebook.apk",
                 "model.gguf", "build/native/libsession.so", "test.log", "developer.keystore"]
        found = subprocess.check_output(["git", "check-ignore", "--", *paths], cwd=ROOT, text=True)
        self.assertCountEqual(paths, found.splitlines())


if __name__ == "__main__":
    unittest.main()
