import inspect
import unittest

from backend.core.report.pdf_report import build_case_pdf_report


class PdfReportRegressionTests(unittest.TestCase):
    def test_no_local_datetime_import_in_build_case_pdf_report(self):
        src = inspect.getsource(build_case_pdf_report)
        self.assertNotIn("from datetime import datetime", src)


if __name__ == "__main__":
    unittest.main()
