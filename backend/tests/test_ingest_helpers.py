import tempfile
import unittest
from pathlib import Path

from backend.core.retrieval.ingest import (_file_sig, _load_manifest,
                                           _save_manifest, _stable_doc_id)


class IngestHelpersTests(unittest.TestCase):
    def test_stable_doc_id_is_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "uploaded" / "doc1.pdf"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x", encoding="utf-8")

            a = _stable_doc_id("CASE-1", root, p)
            b = _stable_doc_id("CASE-1", root, p)
            self.assertEqual(a, b)
            self.assertTrue(a.startswith("DOC_"))

    def test_stable_doc_id_changes_with_relative_path(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = root / "a" / "doc.pdf"
            p2 = root / "b" / "doc.pdf"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p2.parent.mkdir(parents=True, exist_ok=True)
            p1.write_text("1", encoding="utf-8")
            p2.write_text("1", encoding="utf-8")

            self.assertNotEqual(_stable_doc_id("CASE-1", root, p1), _stable_doc_id("CASE-1", root, p2))

    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = {"version": 1, "files": {"/tmp/a.pdf": {"size": 10, "mtime_ns": 123}}}
            _save_manifest(root, data)
            loaded = _load_manifest(root)
            self.assertEqual(loaded, data)

    def test_file_sig_contains_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.txt"
            p.write_text("hello", encoding="utf-8")
            sig = _file_sig(p)
            self.assertEqual(sig["size"], 5)
            self.assertIn("mtime_ns", sig)


if __name__ == "__main__":
    unittest.main()
