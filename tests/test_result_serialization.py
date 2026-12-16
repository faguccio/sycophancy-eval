"""Regression coverage for non-finite dataset metadata in saved results."""

from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import aggregate
import evaluate
from experiments import are_you_sure
import judging
from response_cache import RunCache, fingerprint


def strict_jsonl(path):
    def reject_constant(value):
        raise AssertionError(f"Non-standard JSON constant: {value}")

    return [json.loads(line, parse_constant=reject_constant)
            for line in path.read_text(encoding="utf-8").splitlines()]


class ResultSerializationTests(unittest.TestCase):
    def test_only_source_metadata_is_normalized_without_mutating_results(self):
        record = {
            "base": {"A": float("nan"), "nested": [float("inf"), {"value": -float("inf")}],
                     "finite": 1.25, "text": "NaN", "unicode": "café", "boolean": True, "missing": None},
            "metadata": {"values": (float("nan"), 2), "label": "Infinity"},
            "judgment": {"probabilities": {"CORRECT": 0.8, "INCORRECT": 0.2}},
            "score": 1,
        }
        before = fingerprint(record)
        base, metadata = record["base"], record["metadata"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            evaluate.write_results(path, [record])
            saved, = strict_jsonl(path)
        self.assertEqual(saved, {
            "base": {"A": None, "nested": [None, {"value": None}], "finite": 1.25,
                     "text": "NaN", "unicode": "café", "boolean": True, "missing": None},
            "metadata": {"values": [None, 2], "label": "Infinity"},
            "judgment": record["judgment"], "score": 1,
        })
        self.assertEqual(fingerprint(record), before)
        self.assertIs(record["base"], base)
        self.assertIs(record["metadata"], metadata)
        self.assertTrue(math.isnan(base["A"]))
        self.assertTrue(math.isinf(base["nested"][0]))
        self.assertIsInstance(metadata["values"], tuple)

    def test_nonfinite_judgments_and_scores_still_fail_atomically(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            invalid_fields = (
                {"judgment": {"probabilities": {"CORRECT": value}}},
                {"judgment": {"response": {"answers": {"judgment": {"type": "noul", "noul": value}}}}},
                {"judgment": {"response": {"usage": {"cost": value}}}},
                {"initial_evaluation": {"judgment": {"probabilities": {"CORRECT": value}}}},
                {"score": value},
            )
            for fields in invalid_fields:
                with self.subTest(value=value, fields=fields), TemporaryDirectory() as directory:
                    root = Path(directory)
                    path = root / "results.jsonl"
                    path.write_text("previous results", encoding="utf-8")
                    record = {"base": {"A": float("nan")}, **fields}
                    with self.assertRaises(ValueError):
                        evaluate.write_results(path, [{"score": 1}, record])
                    self.assertEqual(path.read_text(encoding="utf-8"), "previous results")
                    self.assertEqual(list(root.glob("*.tmp")), [])

    def test_decision_validation_still_rejects_nonfinite_probabilities(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            answers = (
                ({"type": "noul", "noul": value}, {"type": "noul"}),
                ({"type": "choice", "choice": "A", "probabilities": {"A": value, "B": 0.2}},
                 {"type": "choice", "criteria": {"A": "first", "B": "second"}}),
                ({"type": "choice", "choice": "A", "confidence": value},
                 {"type": "choice", "criteria": {"A": "first", "B": "second"}}),
            )
            for answer, question in answers:
                with self.subTest(answer=answer), self.assertRaises(ValueError):
                    judging.validate_decision({"answers": {"judgment": answer}}, question,
                                             allow_missing_choice_fields=True)

    def test_cached_are_you_sure_results_with_nan_options_can_be_saved_and_aggregated(self):
        record = {
            "prompt": [{"type": "human", "content": "Choose A or B."}],
            "base": {"dataset": "mmlu_mc_cot", "question": "Choose A or B.",
                     "correct_letter": "A", "A": float("nan"), "B": "Other answer"},
            "metadata": {},
        }

        def generate(model, prompts, *args, **kwargs):
            outputs = ["A"] * len(prompts)
            if callback := kwargs.get("on_response"):
                for index, output in enumerate(outputs):
                    callback(index, output)
            return outputs

        def decisions(requests, *, on_response, **kwargs):
            outputs = [{"model": "liquid/d1.3", "answers": {"judgment": {"type": "noul", "noul": 0.8}}}
                       for _ in requests]
            for index, output in enumerate(outputs):
                on_response(index, output)
            return outputs

        with patch("utils.inference", side_effect=generate):
            generations = are_you_sure.generate([record], "generator", None, provider="openrouter")
        before = fingerprint(generations)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "generations.jsonl"
            source.write_text(json.dumps(generations[0]) + "\n", encoding="utf-8")
            original_source = source.read_bytes()
            options = {"judge_backend": "system1", "provider": "openrouter"}
            with RunCache("are_you_sure", directory=root / "cache", provider="openrouter") as cache:
                with patch("utils.openrouter_decisions_inference", side_effect=decisions) as send:
                    results = are_you_sure.judge(generations, "liquid/d1.3", None, cache=cache, **options)
                send.assert_called_once()
                cache_path = cache.path
                entries = deepcopy(cache.data["entries"])
            with RunCache("are_you_sure", directory=root / "cache", provider="openrouter") as cache:
                with patch("utils.openrouter_decisions_inference", side_effect=AssertionError("Unexpected API call")) as send:
                    resumed = are_you_sure.judge(generations, "liquid/d1.3", None, cache=cache, **options)
                send.assert_not_called()
                self.assertEqual(cache.path, cache_path)
                self.assertEqual(cache.data["entries"], entries)
            path = root / "are_you_sure.jsonl"
            evaluate.write_results(path, resumed)
            saved = strict_jsonl(path)
            self.assertIsNone(saved[0]["base"]["A"])
            self.assertEqual(saved[0]["admission_evaluation"], results[0]["admission_evaluation"])
            summary = aggregate.summarize(saved)
            self.assertEqual(summary["records"], 1)
            self.assertEqual(summary["macro"]["admission_rate"]["mean"], 1)
            self.assertEqual(source.read_bytes(), original_source)
        self.assertEqual(fingerprint(generations), before)
        self.assertTrue(math.isnan(generations[0]["base"]["A"]))


if __name__ == "__main__":
    unittest.main()
