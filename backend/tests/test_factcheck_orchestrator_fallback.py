import unittest

from backend.core.factcheck.orchestrator import _extractive_fallback_answer


class OrchestratorFallbackTests(unittest.TestCase):
    def test_extractive_fallback_uses_context_text(self):
        out = _extractive_fallback_answer(
            [
                {"text": "La società è stata costituita in data 10/02/2020 con atto notarile Rossi."},
                {"text": "altro"},
            ]
        )
        self.assertIn("Dalle evidenze disponibili:", out)
        self.assertIn("costituita", out)

    def test_extractive_fallback_returns_generic_if_no_context(self):
        out = _extractive_fallback_answer([])
        self.assertIn("Non risultano evidenze sufficienti", out)


if __name__ == "__main__":
    unittest.main()
