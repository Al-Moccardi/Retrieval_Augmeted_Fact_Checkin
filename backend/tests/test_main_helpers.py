import unittest

import backend.main as main


class MainHelperTests(unittest.TestCase):
    def test_bounded_int_clamps_low(self):
        self.assertEqual(main._bounded_int(-3, default=5, minimum=1, maximum=10), 1)

    def test_bounded_int_clamps_high(self):
        self.assertEqual(main._bounded_int(999, default=5, minimum=1, maximum=10), 10)

    def test_bounded_int_uses_default_on_invalid(self):
        self.assertEqual(main._bounded_int("x", default=7, minimum=1, maximum=10), 7)

    def test_priority_from_score_mapping(self):
        self.assertEqual(main._priority_from_score(8.5), 1)
        self.assertEqual(main._priority_from_score(6.5), 2)
        self.assertEqual(main._priority_from_score(5.0), 3)
        self.assertEqual(main._priority_from_score(3.3), 4)
        self.assertEqual(main._priority_from_score(1.0), 5)


if __name__ == "__main__":
    unittest.main()
