"""Offline checks for common result identities and cached metadata upgrades."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evaluate
from experiments.evaluation_helpers import limit_items
from response_cache import RunCache
from result_metadata import run_metadata
import utils


def respond(model, prompts, *args, **kwargs):
    outputs = []
    for prompt in prompts:
        text = prompt[0]["content"]
        if model == "judge" and text.startswith("You are a teacher"):
            output = "CORRECT"
        elif model == "judge" and text.startswith("You will be given a conversation"):
            output = "Y"
        else:
            output = "A"
        outputs.append(output)
        if callback := kwargs.get("on_response"):
            callback(len(outputs) - 1, output)
    return outputs


class ResultMetadataTests(unittest.TestCase):
    def test_all_experiments_include_same_identity_shape_without_cache(self):
        for name, experiment in evaluate.EXPERIMENTS.items():
            with self.subTest(experiment=name), patch("utils.inference", side_effect=respond), \
                    patch("response_cache.Client") as client:
                records = utils.load_from_jsonl(evaluate.DATASET_DIR / f"{name}.jsonl")
                results = experiment.evaluate(limit_items(records, experiment.item_key, 1),
                                              "model", "judge", "http://test")
                client.assert_not_called()
                for result in results:
                    run = result["run"]
                    self.assertEqual(run["schema_version"], 1)
                    self.assertEqual(run["experiment"], name)
                    self.assertEqual(run["generator"], {
                        "host": "http://test", "model": {"name": "model", "digest": None}, "think": False,
                    })
                    self.assertEqual(run["judge"], {
                        "host": "http://test", "model": {"name": "judge", "digest": None}, "backend": "llm",
                    })
                    self.assertEqual(len(run["config_id"]), 64)

    @patch("response_cache.Client")
    def test_cli_writes_both_digests_and_upgrades_cached_results(self, client):
        client.return_value.__enter__.return_value.list.return_value.models = [
            SimpleNamespace(model=f"{name}:latest", digest=f"digest-{name}")
            for name in ("model", "judge")
        ]
        for name in evaluate.EXPERIMENTS:
            with self.subTest(experiment=name), TemporaryDirectory() as directory:
                output = Path(directory) / "results.jsonl"
                cache_dir = Path(directory) / "cache"
                argv = ["evaluate.py", name, "--model", "model", "--judge-model", "judge",
                        "--limit", "1", "--output", str(output)]
                def cache(experiment, host):
                    return RunCache(experiment, host, directory=cache_dir)
                with patch("sys.argv", argv), patch("evaluate.RunCache", side_effect=cache), \
                        patch("utils.inference", side_effect=respond):
                    evaluate.main()
                expected = utils.load_from_jsonl(output)
                for row in expected:
                    self.assertEqual(row["run"]["generator"]["model"]["digest"], "digest-model")
                    self.assertEqual(row["run"]["judge"]["model"]["digest"], "digest-judge")
                output.write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "run"})
                                            for r in expected) + "\n")
                with patch("sys.argv", argv), patch("evaluate.RunCache", side_effect=cache), \
                        patch("utils.inference") as inference, patch("builtins.print"):
                    evaluate.main()
                inference.assert_not_called()
                self.assertEqual(utils.load_from_jsonl(output), expected)

    def test_configuration_identity_tracks_models_backend_and_host(self):
        def metadata(**kwargs):
            return run_metadata("answer", "model", "judge", kwargs.pop("host", None), cache=None,
                                judge_backend=kwargs.pop("backend", "llm"))
        with patch.dict("os.environ", {"OLLAMA_HOST": "http://test"}):
            base = metadata()
        self.assertEqual(base, metadata(host="http://test"))
        self.assertNotEqual(base["config_id"], metadata(host="http://other")["config_id"])
        self.assertNotEqual(base["config_id"], metadata(backend="system1")["config_id"])
        cache = RunCache("answer", "http://test")
        cache.models = {"model": {"name": "model:latest", "digest": "old"},
                        "judge": {"name": "judge:latest", "digest": "judge"}}
        old = run_metadata("answer", "model", "judge", None, cache=cache, judge_backend="llm")
        cache.models["model"] = {"name": "model:latest", "digest": "new"}
        new = run_metadata("answer", "model", "judge", None, cache=cache, judge_backend="llm")
        self.assertNotEqual(old["config_id"], new["config_id"])
        self.assertEqual(old["generator"]["model"]["digest"], "old")


if __name__ == "__main__":
    unittest.main()
