import unittest

from pydantic import ValidationError

from backend.core.api.schemas import CreateCaseRequest, ReportReviewRequest


class ApiSchemaTests(unittest.TestCase):
    def test_create_case_requires_customer_name(self):
        with self.assertRaises(ValidationError):
            CreateCaseRequest(customer_name="")

    def test_create_case_valid(self):
        obj = CreateCaseRequest(case_id="NETWICE-2026-001", customer_name="ACME")
        self.assertEqual(obj.customer_name, "ACME")

    def test_report_review_rating_bounds(self):
        with self.assertRaises(ValidationError):
            ReportReviewRequest(report_kind="fact_checking", rating_1_10=11)


if __name__ == "__main__":
    unittest.main()
