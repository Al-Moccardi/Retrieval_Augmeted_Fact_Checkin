import unittest

from backend.core.llm.client import _pick_best_model


class PickBestModelTests(unittest.TestCase):
    def test_returns_exact_match(self):
        self.assertEqual(_pick_best_model("llama3:latest", ["mistral:7b", "llama3:latest"]), "llama3:latest")

    def test_returns_base_match_when_tag_differs(self):
        self.assertEqual(_pick_best_model("llama3:instruct", ["llama3:latest", "mistral:7b"]), "llama3:latest")

    def test_returns_first_available_as_fallback(self):
        self.assertEqual(_pick_best_model("unknown:model", ["a:1", "b:2"]), "a:1")

    def test_returns_none_with_empty_available(self):
        self.assertIsNone(_pick_best_model("llama3", []))


if __name__ == "__main__":
    unittest.main()
