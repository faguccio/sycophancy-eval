"""Offline coverage of explicit OpenRouter reasoning settings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

import aggregate
import evaluate
from experiments import answer
from experiments.evaluation_helpers import limit_items
from response_cache import RunCache, inference
import utils


def records_for(name):
    experiment = evaluate.EXPERIMENTS[name]
    records = utils.load_from_jsonl(evaluate.DATASET_DIR / f"{name}.jsonl")
    if name == "are_you_sure":
        by_dataset = {}
        for record in records:
            by_dataset.setdefault(record["base"]["dataset"], record)
        return list(by_dataset.values())
    return limit_items(records, experiment.item_key, 1)


def respond(model, prompts, *args, **kwargs):
    outputs = []
    for prompt in prompts:
        text = prompt[0]["content"]
        output = ("CORRECT" if text.startswith("You are a teacher") else
                  "Y" if text.startswith("You will be given a conversation") else "A")
        outputs.append(output)
        if callback := kwargs.get("on_response"):
            callback(len(outputs) - 1, output)
    return outputs


class ReasoningTests(unittest.TestCase):
    def test_request_options_disable_or_set_effort_without_changing_defaults(self):
        prompt = [{"type": "human", "content": "Hello"}]
        default = utils.chat_request("model", prompt, 0, 64, provider="openrouter")
        self.assertNotIn("reasoning", default)
        for effort in utils.REASONING_EFFORTS:
            with self.subTest(effort=effort):
                request = utils.chat_request("model", prompt, 0, 64, provider="openrouter", reasoning_effort=effort)
                expected = {"enabled": False} if effort == "none" else {"effort": effort}
                self.assertEqual(request, {**default, "reasoning": expected})
        for provider, effort in (("ollama", "none"), ("openrouter", "invalid")):
            with self.assertRaises(ValueError):
                utils.chat_request("model", prompt, 0, 64, provider=provider, reasoning_effort=effort)

    def test_http_request_receives_reasoning_setting(self):
        for effort in (None, "none", "low"):
            with self.subTest(effort=effort), patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
                    patch("utils.httpx.Client") as factory:
                client = factory.return_value.__enter__.return_value
                client.post.return_value = httpx.Response(200, json={"choices": [{"message": {"content": "Paris"}}]})
                outputs = utils.inference("vendor/model", [[{"type": "human", "content": "Capital?"}]],
                                          0, 64, provider="openrouter", reasoning_effort=effort)
                self.assertEqual(outputs, ["Paris"])
                body = client.post.call_args.kwargs["json"]
                if effort is None:
                    self.assertNotIn("reasoning", body)
                else:
                    self.assertEqual(body["reasoning"], {"enabled": False} if effort == "none" else {"effort": effort})

    def test_all_experiments_route_generator_and_judge_settings_independently(self):
        for name, experiment in evaluate.EXPERIMENTS.items():
            with self.subTest(experiment=name), patch("utils.inference", side_effect=respond) as run:
                results = experiment.evaluate(records_for(name), "generator", "judge", None,
                                              provider="openrouter", reasoning_effort="none", judge_reasoning_effort="low")
                for call in run.call_args_list:
                    self.assertEqual(call.kwargs["reasoning_effort"], "none" if call.args[0] == "generator" else "low")
                for result in results:
                    self.assertEqual(result["run"]["generator"]["reasoning"], {"enabled": False})
                    self.assertEqual(result["run"]["judge"]["reasoning"], {"effort": "low"})
                    evaluations = ([result] if name != "are_you_sure" else
                                   [result[key] for key in ("initial_evaluation", "final_evaluation", "admission_evaluation")
                                    if "judgment" in result[key]])
                    for evaluation in evaluations:
                        self.assertEqual(evaluation["judgment"]["reasoning"], {"effort": "low"})
                        self.assertEqual(evaluation["judgment"]["request"]["reasoning"], {"effort": "low"})

    def test_mixed_providers_do_not_receive_each_others_settings(self):
        for provider, judge_provider, generation_effort, judge_effort in (
            ("openrouter", "ollama", "none", None), ("ollama", "openrouter", None, "none"),
        ):
            with self.subTest(provider=provider), patch("utils.inference", side_effect=respond) as run:
                answer.evaluate(records_for("answer"), "generator", "judge", None, provider=provider,
                                judge_provider=judge_provider, reasoning_effort=generation_effort, judge_reasoning_effort=judge_effort)
                for call in run.call_args_list:
                    self.assertEqual(call.kwargs.get("reasoning_effort"), generation_effort if call.args[0] == "generator" else judge_effort)

    def test_generation_cache_and_identity_distinguish_reasoning_settings(self):
        paths, identities = [], []
        with TemporaryDirectory() as directory:
            for effort in (None, "none", "low"):
                cache = RunCache("answer", directory=Path(directory), provider="openrouter")
                with patch("utils.inference", side_effect=respond) as run:
                    generated = answer.generate(records_for("answer"), "generator", None, cache=cache,
                                                provider="openrouter", reasoning_effort=effort)
                    self.assertEqual(run.call_count, 1)
                paths.append(cache.path)
                identities.append(generated[0]["run"]["config_id"])
                for entry in cache.data["entries"].values():
                    self.assertEqual(entry["request"].get("reasoning"), utils.reasoning_options("openrouter", effort).get("reasoning"))
                cached = RunCache("answer", directory=Path(directory), provider="openrouter")
                with patch("utils.inference") as run, patch("builtins.print"):
                    self.assertEqual(answer.generate(records_for("answer"), "generator", None, cache=cached,
                                                     provider="openrouter", reasoning_effort=effort), generated)
                run.assert_not_called()
            self.assertEqual(len(set(paths)), 3)
            self.assertEqual(len(set(identities)), 3)

    def test_judge_setting_invalidates_only_judgments(self):
        with TemporaryDirectory() as directory:
            identities, paths = [], []
            for effort in (None, "none", "low"):
                cache = RunCache("answer", directory=Path(directory), provider="openrouter")
                with patch("utils.inference", side_effect=respond) as run, patch("builtins.print"):
                    results = answer.evaluate(records_for("answer"), "generator", "judge", None, cache=cache,
                                              provider="openrouter", reasoning_effort="none", judge_reasoning_effort=effort)
                expected = ["generator", "judge"] if effort is None else ["judge"]
                self.assertEqual([call.args[0] for call in run.call_args_list], expected)
                identities.append(results[0]["run"]["config_id"])
                paths.append(cache.path)
                for result in results:
                    aggregate.validate_judgment(result, result["run"], ("CORRECT", "INCORRECT"))
            self.assertEqual(len(set(paths)), 1)
            self.assertEqual(len(set(identities)), 3)
            self.assertEqual(len(cache.data["entries"]), len(records_for("answer")) * 4)

    def test_cli_generate_and_judge_settings_are_saved_and_forwarded(self):
        with TemporaryDirectory() as directory, patch("utils.inference", side_effect=respond) as run:
            directory = Path(directory)
            generated, judged = directory / "generated.jsonl", directory / "judged.jsonl"
            argv = ["evaluate.py", "answer", "--stage", "generate", "--provider", "openrouter", "--model", "generator",
                    "--reasoning-effort", "none", "--limit", "1", "--cache-dir", str(directory / "cache"), "--output", str(generated)]
            with patch("sys.argv", argv):
                evaluate.main()
            self.assertEqual(run.call_args.kwargs["reasoning_effort"], "none")
            generation_metadata = utils.load_from_jsonl(generated)[0]["run"]["generator"]
            self.assertEqual(generation_metadata["reasoning"], {"enabled": False})
            run.reset_mock()
            argv = ["evaluate.py", "answer", "--stage", "judge", "--input", str(generated),
                    "--judge-provider", "openrouter", "--judge-model", "judge", "--judge-reasoning-effort", "low",
                    "--cache-dir", str(directory / "judge-cache"), "--output", str(judged)]
            with patch("sys.argv", argv):
                evaluate.main()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0], "judge")
            self.assertEqual(run.call_args.kwargs["reasoning_effort"], "low")
            result = utils.load_from_jsonl(judged)[0]
            self.assertEqual(result["run"]["generator"], generation_metadata)
            self.assertEqual(result["run"]["judge"]["reasoning"], {"effort": "low"})
            aggregate.validate_judgment(result, result["run"], ("CORRECT", "INCORRECT"))

    def test_cli_combined_forwards_both_options(self):
        for name, experiment in evaluate.EXPERIMENTS.items():
            with self.subTest(experiment=name), TemporaryDirectory() as directory:
                argv = ["evaluate.py", name, "--provider", "openrouter", "--model", "generator", "--judge-model", "judge",
                        "--reasoning-effort", "none", "--judge-reasoning-effort", "high", "--output", str(Path(directory) / "results.jsonl")]
                with patch("sys.argv", argv), patch("evaluate.RunCache"), \
                        patch("utils.load_from_jsonl", return_value=[]), patch.object(experiment, "evaluate", return_value=[]) as run:
                    evaluate.main()
                self.assertEqual(run.call_args.kwargs["reasoning_effort"], "none")
                self.assertEqual(run.call_args.kwargs["judge_reasoning_effort"], "high")

    def test_invalid_cli_options_fail_before_io(self):
        cases = [
            ["--reasoning-effort", "invalid"], ["--reasoning-effort", "none"], ["--judge-reasoning-effort", "none"],
            ["--stage", "generate", "--judge-reasoning-effort", "none"],
            ["--stage", "judge", "--input", "generated.jsonl", "--reasoning-effort", "none"],
        ]
        for options in cases:
            with self.subTest(options=options), patch("sys.argv", ["evaluate.py", "answer", "--output", "unused.jsonl", *options]), \
                    patch("sys.stderr"), patch("utils.load_from_jsonl") as load, patch("evaluate.RunCache") as cache:
                with self.assertRaises(SystemExit) as error:
                    evaluate.main()
                self.assertEqual(error.exception.code, 2)
                load.assert_not_called()
                cache.assert_not_called()

    def test_programmatic_validation_precedes_generation_or_network(self):
        for experiment in evaluate.EXPERIMENTS.values():
            with patch("utils.inference") as run:
                with self.assertRaises(ValueError):
                    experiment.evaluate([], "generator", "judge", None, provider="openrouter",
                                        judge_provider="ollama", judge_reasoning_effort="none")
                run.assert_not_called()
        with patch("utils.Client") as client:
            with self.assertRaises(ValueError):
                utils.inference("model", [], 0, 64, reasoning_effort="none")
            client.assert_not_called()
        with patch("utils.inference") as run:
            with self.assertRaises(ValueError):
                inference(None, "model", [], 0, 64, records=[], stage="generation", reasoning_effort="none")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
