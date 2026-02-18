import unittest
import uuid

from fastapi.testclient import TestClient

import backend.main as main


class ApiSuiteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def _new_case_id(self) -> str:
        return f"NETWICE-2026-{uuid.uuid4().hex[:6].upper()}"

    def test_health_and_metrics_endpoints(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body.get("ok"))
        self.assertIn("llm_provider", body)
        self.assertTrue(r.headers.get("X-Request-ID"))

        rm = self.client.get("/metrics")
        self.assertEqual(rm.status_code, 200)
        mb = rm.json()
        self.assertTrue(mb.get("ok"))
        self.assertIn("factcheck_queue_depth", mb)

    def test_create_get_list_case_roundtrip(self):
        case_id = self._new_case_id()
        create = self.client.post(
            "/cases/create",
            json={"case_id": case_id, "customer_name": "ACME SPA", "bank_name": "Bank X"},
        )
        self.assertEqual(create.status_code, 200)
        self.assertTrue(create.json().get("ok"))

        get_case = self.client.get(f"/cases/{case_id}")
        self.assertEqual(get_case.status_code, 200)
        gc = get_case.json()
        self.assertTrue(gc.get("ok"))
        self.assertEqual((gc.get("case") or {}).get("case_id"), case_id)

        list_cases = self.client.get("/cases")
        self.assertEqual(list_cases.status_code, 200)
        rows = list_cases.json().get("cases") or []
        self.assertTrue(any((row or {}).get("case_id") == case_id for row in rows))

    def test_save_case_updates_status(self):
        case_id = self._new_case_id()
        self.client.post("/cases/create", json={"case_id": case_id, "customer_name": "Beta Srl"})

        save = self.client.post(f"/cases/{case_id}/save", json={"status": "In Lavorazione"})
        self.assertEqual(save.status_code, 200)
        sb = save.json()
        self.assertTrue(sb.get("ok"))
        self.assertEqual(sb.get("status"), "In Lavorazione")

        get_case = self.client.get(f"/cases/{case_id}")
        self.assertEqual(get_case.status_code, 200)
        self.assertEqual((get_case.json().get("case") or {}).get("status"), "In Lavorazione")

    def test_ingest_endpoint_with_stubbed_pipeline(self):
        case_id = self._new_case_id()
        self.client.post("/cases/create", json={"case_id": case_id, "customer_name": "Gamma"})

        old_ingest = main.ingest_case
        try:
            main.ingest_case = lambda **kwargs: {"case_id": kwargs.get("case_id"), "documents": 1, "chunks": 3}
            resp = self.client.post(f"/cases/{case_id}/ingest")
        finally:
            main.ingest_case = old_ingest

        self.assertEqual(resp.status_code, 200)
        b = resp.json()
        self.assertTrue(b.get("ok"))
        self.assertEqual((b.get("report") or {}).get("chunks"), 3)

    def test_factcheck_job_not_found_and_not_done_conflict(self):
        missing = self.client.get("/factcheck/jobs/not-existing")
        self.assertEqual(missing.status_code, 404)

        case_id = self._new_case_id()
        self.client.post("/cases/create", json={"case_id": case_id, "customer_name": "Delta"})
        job_id = main._job_new(case_id)
        main._job_set(job_id, status="RUNNING", progress=10)

        result = self.client.get(f"/factcheck/jobs/{job_id}/result")
        self.assertEqual(result.status_code, 409)

    def test_report_review_upsert_and_fetch(self):
        case_id = self._new_case_id()
        self.client.post("/cases/create", json={"case_id": case_id, "customer_name": "Epsilon"})

        upsert = self.client.post(
            f"/cases/{case_id}/report/review",
            json={"report_kind": "fact_checking", "rating_1_10": 8, "judgement": "Buona", "feedback": "ok"},
        )
        self.assertEqual(upsert.status_code, 200)
        self.assertTrue(upsert.json().get("ok"))

        get_rr = self.client.get(f"/cases/{case_id}/report/review", params={"report_kind": "fact_checking"})
        self.assertEqual(get_rr.status_code, 200)
        review = (get_rr.json() or {}).get("review") or {}
        self.assertEqual(review.get("rating_1_10"), 8)


if __name__ == "__main__":
    unittest.main()
