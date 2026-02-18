import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend.core.db import seed


class SeedQuestionsTests(unittest.TestCase):
    def test_pick_questionnaire_path_prefers_point_of_alert_file(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p1 = base / "data" / "questionnaire_all_classes_point_of_alert.json"
            p2 = base / "data" / "questionnaire_default.json"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p1.write_text("[]", encoding="utf-8")
            p2.write_text("[]", encoding="utf-8")

            with mock.patch.object(seed, "QUESTIONNAIRE_CANDIDATES", [p1, p2]):
                picked = seed._pick_questionnaire_path()
                self.assertEqual(picked, p1)

    def test_seed_questions_if_empty_loads_selected_file(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            qpath = base / "data" / "questionnaire_all_classes_point_of_alert.json"
            qpath.parent.mkdir(parents=True, exist_ok=True)
            qpath.write_text(
                json.dumps(
                    [
                        {
                            "question_id": "Q-1",
                            "category": "Company",
                            "criticality": 1.0,
                            "question_text": "Domanda 1",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            con = sqlite3.connect(":memory:")
            con.execute(
                """
                CREATE TABLE questions (
                    question_id TEXT PRIMARY KEY,
                    category TEXT,
                    criticality REAL,
                    question_text TEXT,
                    required_fields_json TEXT,
                    expected_docs_json TEXT,
                    sources_json TEXT,
                    radar_meta_json TEXT
                )
                """
            )
            with mock.patch.object(seed, "QUESTIONNAIRE_CANDIDATES", [qpath]):
                seed.seed_questions_if_empty(con)
            row = con.execute("SELECT question_id, question_text FROM questions").fetchone()
            self.assertEqual(row, ("Q-1", "Domanda 1"))


if __name__ == "__main__":
    unittest.main()
