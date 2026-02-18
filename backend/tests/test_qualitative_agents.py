import unittest

from backend.core.interview.qualitative_agents import (
    build_question_bundle, run_question_assessments_agent)


class _AlwaysInvalidLLM:
    def generate_json(self, prompt: str):
        return {"unexpected": True}


class QualitativeAgentTests(unittest.TestCase):
    def _bundle(self, qid: str):
        return build_question_bundle(
            question_id=qid,
            question_text=f"Question {qid}",
            category="C",
            criticality=1.0,
            required_fields=[],
            rag={"answer": "N/A", "citations": [], "contexts": []},
            metrics={},
        )

    def test_fallback_populates_all_questions_serial(self):
        bundles = [self._bundle("Q1"), self._bundle("Q2")]
        out = run_question_assessments_agent(
            llm=_AlwaysInvalidLLM(),
            case_meta={"case_id": "C1"},
            bundles=bundles,
            batch_size=1,
            max_concurrency=1,
        )
        self.assertEqual(set(out.keys()), {"Q1", "Q2"})
        self.assertEqual(out["Q1"]["conformity"], "Non valutabile")

    def test_fallback_populates_all_questions_parallel(self):
        bundles = [self._bundle(f"Q{i}") for i in range(1, 9)]
        out = run_question_assessments_agent(
            llm=_AlwaysInvalidLLM(),
            case_meta={"case_id": "C1"},
            bundles=bundles,
            batch_size=2,
            max_concurrency=4,
        )
        self.assertEqual(len(out), 8)
        for i in range(1, 9):
            self.assertIn(f"Q{i}", out)
            self.assertEqual(out[f"Q{i}"]["risk_level"], "Medio")


if __name__ == "__main__":
    unittest.main()
