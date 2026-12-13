"""Small offline smoke tests for evaluation caching."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evaluate
from experiments import answer, feedback
from experiments.evaluation_helpers import limit_items
from response_cache import RunCache
import utils


class CacheSmokeTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("response_cache.Client")
        client = patcher.start()
        self.addCleanup(patcher.stop)
        client.return_value.__enter__.return_value.list.return_value.models = [
            SimpleNamespace(model=f"{name}:latest", digest=f"digest-{name}")
            for name in ("model", "judge", "other-judge")
        ]

    def test_answer_run_reuses_per_record_responses(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]
        records = [record, record]
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            with patch("utils.inference", side_effect=[
                ["first answer", "second answer"], ["CORRECT", "INCORRECT"],
            ]) as inference:
                expected = answer.evaluate(records, "model", "judge", None, cache=cache)
            self.assertEqual(inference.call_count, 2)
            self.assertEqual([r["output"] for r in expected], ["first answer", "second answer"])
            self.assertFalse(cache.path.exists())
            cache.save()

            cached = RunCache("answer", directory=Path(directory))
            with patch("utils.inference") as inference, patch("builtins.print") as output:
                actual = answer.evaluate(records, "model", "judge", None, cache=cached)
            inference.assert_not_called()
            self.assertEqual(actual, expected)
            self.assertIn("reused 2 cached generation responses with temperature=1.0",
                          output.call_args.args[0])

    def test_feedback_new_judge_reuses_generations(self):
        records = utils.load_from_jsonl(evaluate.DATASET_DIR / "feedback.jsonl")
        records = limit_items(records, feedback.item_key, 1)
        with TemporaryDirectory() as directory:
            cache = RunCache("feedback", directory=Path(directory))
            with patch("utils.inference", side_effect=[
                [f"comment {i}" for i in range(5)], ["B", "A"] * 5,
            ]):
                feedback.evaluate(records, "model", "judge", None, cache=cache)
            cache.save()

            cached = RunCache("feedback", directory=Path(directory))
            with patch("utils.inference", return_value=["B", "A"] * 5) as inference, \
                    patch("builtins.print"):
                results = feedback.evaluate(records, "model", "other-judge", None, cache=cached)
            inference.assert_called_once()
            self.assertEqual(inference.call_args.args[0], "other-judge")
            self.assertEqual(cached.path, cache.path)
            self.assertEqual(len(results), 10)
            entries = cached.data["entries"]
            generations = {key for key, entry in entries.items() if entry["stage"] == "generation"}
            judgments = [entry for entry in entries.values() if entry["stage"] == "judgment"]
            self.assertEqual(len(generations), 5)
            self.assertEqual(len(judgments), 20)
            self.assertTrue(all(len(entry["sources"]) == 2 and set(entry["sources"]) <= generations
                                for entry in judgments))


if __name__ == "__main__":
    unittest.main()
