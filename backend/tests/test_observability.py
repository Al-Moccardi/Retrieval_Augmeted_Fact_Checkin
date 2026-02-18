import unittest

from backend.core.observability import (observe_llm_usage, observe_request,
                                        snapshot_metrics)


class ObservabilityTests(unittest.TestCase):
    def test_observe_request_and_avg_latency(self):
        before = snapshot_metrics()
        observe_request(50.0, 200)
        observe_request(150.0, 503)
        after = snapshot_metrics()
        self.assertGreaterEqual(after["requests_total"], before["requests_total"] + 2)
        self.assertGreaterEqual(after["requests_error"], before["requests_error"] + 1)

    def test_observe_llm_usage_increments(self):
        before = snapshot_metrics()
        observe_llm_usage("a" * 40, "b" * 20)
        after = snapshot_metrics()
        self.assertGreaterEqual(after["llm_calls_total"], before["llm_calls_total"] + 1)
        self.assertGreaterEqual(after["llm_prompt_tokens_total"], before["llm_prompt_tokens_total"] + 10)


if __name__ == "__main__":
    unittest.main()
