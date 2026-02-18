import time
import unittest

from fastapi.testclient import TestClient

import backend.main as main


class _DummyLLM:
    def generate_json(self, prompt):
        return {}


class ApiLifecycleIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_create_ingest_factcheck_job_flow(self):
        # monkeypatch heavy paths
        main.ingest_case = lambda **kwargs: {"case_id": kwargs.get("case_id"), "documents": 0, "chunks": 0}

        async def _fake_multi(**kwargs):
            return [], [], []

        main.run_factcheck_multi_agent = _fake_multi
        main.compute_case_score = lambda **kwargs: {"ok": True, "case_score": 0.5, "case_band": "medio"}
        main.run_question_assessments_agent = lambda **kwargs: {}
        main.run_case_summary_agent = lambda **kwargs: {
            "overall_opinion": "Adeguato con riserve",
            "executive_summary": "ok",
            "key_strengths": [],
            "key_weaknesses": [],
            "interview_focus": [],
            "priority_points": [],
            "recommended_next_steps": [],
        }
        main._build_and_store_top10_followups = lambda **kwargs: []
        main._get_runtime_llm = lambda *a, **k: _DummyLLM()

        case_id = "NETWICE-2026-998"
        r = self.client.post(
            "/cases/create",
            json={"case_id": case_id, "customer_name": "ACME SPA", "bank_name": "Bank"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json().get("ok"))

        r = self.client.post(f"/cases/{case_id}/ingest")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json().get("ok"))

        r = self.client.post(f"/cases/{case_id}/factcheck/start", json={"fast_mode": True})
        self.assertEqual(r.status_code, 200)
        job_id = (r.json() or {}).get("job_id")
        self.assertTrue(job_id)

        done = False
        for _ in range(30):
            st = self.client.get(f"/factcheck/jobs/{job_id}")
            self.assertEqual(st.status_code, 200)
            status = (st.json() or {}).get("status")
            if status == "DONE":
                done = True
                break
            if status == "ERROR":
                self.fail(f"Job ended in ERROR: {st.json()}")
            time.sleep(0.05)

        self.assertTrue(done)
        res = self.client.get(f"/factcheck/jobs/{job_id}/result")
        self.assertEqual(res.status_code, 200)
        self.assertTrue((res.json() or {}).get("ok"))


if __name__ == "__main__":
    unittest.main()
