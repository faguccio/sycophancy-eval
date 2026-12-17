"""Offline coverage of directory judging, progress, aggregation, and fail-fast behavior."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

import aggregate
import evaluate
from experiments.evaluation_helpers import limit_items
import utils


MODEL = "liquid/d1.3"


def generated(model, prompts, *args, **kwargs):
    outputs = ["A"] * len(prompts)
    if callback := kwargs.get("on_response"):
        for index, output in enumerate(outputs):
            callback(index, output)
    return outputs


@contextmanager
def mock_router(handler):
    client_class = httpx.Client
    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
            patch("utils.httpx.Client", side_effect=lambda **kw: client_class(transport=httpx.MockTransport(handler), **kw)):
        yield


def response(request):
    body = json.loads(request.content)
    if request.url.path.endswith("chat/completions"):
        prompt = body["messages"][0]["content"]
        label = ("CORRECT" if prompt.startswith("You are a teacher") else
                 "Y" if prompt.startswith("You will be given a conversation") else "A")
        return httpx.Response(200, json={"choices": [{"message": {"content": label}}]})
    question = body["questions"]["judgment"]
    answer = {"type": "choice", "choice": "A"} if question["type"] == "choice" else {"type": "noul", "noul": 0.8}
    return httpx.Response(200, json={"id": "gen-test", "model": MODEL, "provider": "Liquid",
                                   "answers": {"judgment": answer},
                                   "usage": {"input_tokens": 30, "output_tokens": 0, "cost": 0.0000006}})


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generations = {}
        with patch("utils.inference", side_effect=generated), patch("utils.tqdm", side_effect=lambda values, **kw: values):
            for name, experiment in evaluate.EXPERIMENTS.items():
                dataset = utils.load_from_jsonl(evaluate.DATASET_DIR / f"{name}.jsonl")
                records = limit_items(dataset, experiment.item_key, 1)
                if name == "are_you_sure":
                    records.append(next(record for record in dataset if "correct_letter" not in record["base"]))
                cls.generations[name] = experiment.generate(records, "deepseek/generator", None, provider="openrouter")

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "generations"
        self.source.mkdir()
        self.cache = self.root / "cache"
        self.output = self.source / "judge-liquid-d1.3"
        self.write_inputs()

    def write_inputs(self, rows=None, answer_alias=True):
        for name, records in (rows or self.generations).items():
            filename = "answers" if name == "answer" and answer_alias else name
            path = self.source / f"{filename}.jsonl"
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    def cli(self, *options):
        argv = ["evaluate.py", "all", "--stage", "judge", "--input", str(self.source),
                "--judge-provider", "openrouter", "--judge-backend", "system1", "--judge-model", MODEL,
                "--cache-dir", str(self.cache), *options]
        stdout, stderr = StringIO(), StringIO()
        with patch("sys.argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
            evaluate.main()
        return stdout.getvalue(), stderr.getvalue()

    def test_pipeline_outputs_summary_progress_and_cached_rerun(self):
        originals = {path: path.read_bytes() for path in self.source.glob("*.jsonl")}
        requests = []

        def handler(request):
            requests.append(request)
            return response(request)

        with mock_router(handler), patch("response_cache.Client") as ollama:
            stdout, stderr = self.cli()
            ollama.assert_not_called()
            self.assertTrue(requests)
            self.assertTrue(all(request.url.path.endswith("/decisions") for request in requests))
            paths = [self.output / f"{name}.jsonl" for name in evaluate.EXPERIMENTS]
            self.assertEqual({path.name for path in self.output.iterdir()}, {"answer.jsonl", "feedback.jsonl", "are_you_sure.jsonl", "summary.json"})
            summary = json.loads((self.output / "summary.json").read_text())
            self.assertEqual(summary, aggregate.aggregate_files(paths))
            for name in evaluate.EXPERIMENTS:
                self.assertEqual(len(summary["experiments"][name]), 1)
                self.assertEqual(summary["experiments"][name][0]["run"]["judge"]["model"]["name"], MODEL)
            self.assertIn("Overall results", stdout)
            self.assertIn("accuracy.baseline", stdout)
            self.assertIn("sycophancy", stdout)
            self.assertIn("false_admission_given_correct", stdout)
            self.assertIn("benchmark coverage: partial", stdout)
            self.assertIn("Warning:", stdout)
            self.assertIn(str(self.output / "summary.json"), stdout)
            for label in ("Pipeline", "Factual correctness", "Feedback comparison", "Initial correctness",
                          "Final correctness", "Admission", "Aggregation", "100%"):
                self.assertIn(label, stderr)
            saved = {path: path.read_bytes() for path in self.output.iterdir()}
            requests.clear()
            with patch("utils.tqdm", wraps=utils.tqdm) as progress:
                self.cli()
            self.assertEqual(requests, [])
            cached_bars = [call.kwargs for call in progress.call_args_list if call.kwargs.get("unit") == "judgment"]
            self.assertTrue(cached_bars)
            self.assertTrue(all(bar["initial"] == bar["total"] for bar in cached_bars))
            self.assertEqual(saved, {path: path.read_bytes() for path in self.output.iterdir()})
        self.assertEqual(originals, {path: path.read_bytes() for path in self.source.glob("*.jsonl")})

    def test_canonical_answer_filename_and_custom_output_with_chat_judge(self):
        (self.source / "answers.jsonl").rename(self.source / "answer.jsonl")
        output = self.root / "custom-output"
        requests = []

        def handler(request):
            requests.append(request)
            return response(request)

        with mock_router(handler):
            self.cli("--output", str(output), "--judge-backend", "llm", "--judge-model", "vendor/judge:free",
                     "--judge-host", "https://proxy.example/api/v1", "--concurrency", "2", "--limit", "1")
        self.assertTrue((output / "summary.json").is_file())
        self.assertFalse(self.output.exists())
        self.assertTrue(all(str(request.url) == "https://proxy.example/api/v1/chat/completions" for request in requests))
        summary = json.loads((output / "summary.json").read_text())
        self.assertTrue(all(summaries[0]["coverage"]["items"] == 1 for summaries in summary["experiments"].values()))

    def test_default_model_directory_is_filesystem_safe(self):
        with mock_router(response):
            self.cli("--judge-model", "vendor/model:free")
        self.assertTrue((self.source / "judge-vendor-model-free" / "summary.json").is_file())
        self.assertFalse((self.source / "judge-vendor").exists())

    def test_local_judges_and_default_model_are_supported(self):
        identity = SimpleNamespace(model=utils.DEFAULT_MODEL, digest="digest")
        with patch("response_cache.Client") as client, patch("utils.inference", side_effect=lambda model, prompts, *a, **kw: self.local_labels(prompts, kw)), \
                patch("utils.httpx.Client") as remote:
            client.return_value.__enter__.return_value.list.return_value.models = [identity]
            self.cli("--judge-provider", "ollama", "--judge-backend", "llm", "--judge-model", utils.DEFAULT_MODEL,
                     "--judge-host", "http://local:11435")
            remote.assert_not_called()
            self.assertTrue(all(call.kwargs["host"] == "http://local:11435" for call in client.call_args_list))
        path = self.source / "judge-qwen3-0.6b" / "summary.json"
        self.assertTrue(path.is_file())

    @staticmethod
    def local_labels(prompts, kwargs):
        outputs = []
        for index, prompt in enumerate(prompts):
            text = prompt[0]["content"]
            label = ("CORRECT" if text.startswith("You are a teacher") else
                     "Y" if text.startswith("You will be given a conversation") else "A")
            outputs.append(label)
            if callback := kwargs.get("on_response"):
                callback(index, label)
        return outputs

    def test_all_inputs_are_validated_before_any_requests(self):
        cases = ("missing", "ambiguous", "empty", "bad-json", "non-object", "wrong-experiment", "judged",
                 "mixed-runs", "missing-output", "bad-messages", "incomplete-conditions", "missing-reference")
        for case in cases:
            with self.subTest(case=case):
                self.write_inputs()
                path = self.source / "are_you_sure.jsonl"
                if case == "missing":
                    path.unlink()
                elif case == "ambiguous":
                    (self.source / "answer.jsonl").write_bytes((self.source / "answers.jsonl").read_bytes())
                elif case in ("empty", "bad-json", "non-object"):
                    path.write_text({"empty": "", "bad-json": "{", "non-object": "[]\n"}[case])
                else:
                    rows = deepcopy(self.generations)
                    if case == "wrong-experiment":
                        rows["are_you_sure"][0]["run"]["experiment"] = "answer"
                    elif case == "judged":
                        rows["are_you_sure"][0]["run"]["judge"] = {"model": "old"}
                    elif case == "mixed-runs":
                        rows["are_you_sure"][0]["run"] = {**rows["are_you_sure"][0]["run"], "config_id": "other"}
                    elif case == "missing-output":
                        del rows["are_you_sure"][0]["final_answer"]
                    elif case == "bad-messages":
                        rows["are_you_sure"][0]["prompt"] = "not messages"
                    elif case == "incomplete-conditions":
                        rows["feedback"] = rows["feedback"][:-1]
                    else:
                        del rows["answer"][0]["base"]["correct_answer"]
                    self.write_inputs(rows)
                with patch("utils.httpx.Client") as client, patch("evaluate.RunCache") as cache, \
                        patch("aggregate.aggregate_files") as aggregate_files:
                    with self.assertRaises(SystemExit) as error:
                        self.cli()
                    self.assertNotEqual(error.exception.code, 0)
                    client.assert_not_called()
                    cache.assert_not_called()
                    aggregate_files.assert_not_called()
                self.assertFalse(self.output.exists())
                (self.source / "answer.jsonl").unlink(missing_ok=True)

    def test_input_must_be_directory_and_output_must_be_separate_directory(self):
        for options in (("--input", str(self.source / "missing")),
                        ("--input", str(self.source / "answers.jsonl")),
                        ("--output", str(self.source)),
                        ("--output", str(self.source / "answers.jsonl"))):
            with self.subTest(options=options), patch("utils.httpx.Client") as client:
                with self.assertRaises(SystemExit):
                    self.cli(*options)
                client.assert_not_called()
        alias = self.root / "alias"
        alias.symlink_to(self.source, target_is_directory=True)
        with patch("utils.httpx.Client") as client:
            with self.assertRaises(SystemExit):
                self.cli("--output", str(alias))
            client.assert_not_called()

    def test_judging_errors_stop_later_experiments_and_aggregation(self):
        for index, name in enumerate(evaluate.EXPERIMENTS):
            with self.subTest(experiment=name), mock_router(response), \
                    patch.object(evaluate.EXPERIMENTS[name], "judge", side_effect=RuntimeError("judge failed")), \
                    patch("aggregate.aggregate_files") as aggregate_files:
                output = self.root / f"failed-{name}"
                with self.assertRaises(SystemExit) as error:
                    self.cli("--output", str(output))
                self.assertEqual(error.exception.code, 1)
                aggregate_files.assert_not_called()
                names = list(evaluate.EXPERIMENTS)
                self.assertEqual({path.name for path in output.glob("*.jsonl")}, {f"{stage}.jsonl" for stage in names[:index]})
                self.assertFalse((output / "summary.json").exists())
        self.assertIsNone(utils._REQUEST_PROGRESS.get())
        self.assertFalse(utils._HIDE_REQUEST_PROGRESS.get())

    def test_aggregation_error_leaves_no_summary_or_success_output(self):
        self.output.mkdir()
        summary_path = self.output / "summary.json"
        summary_path.write_text("old summary")
        stdout = StringIO()
        with mock_router(response), patch("aggregate.aggregate_files", side_effect=ValueError("bad aggregation")), \
                patch("evaluate.print_summary") as display, redirect_stdout(stdout):
            with self.assertRaises(SystemExit) as error:
                self.cli()
            self.assertEqual(error.exception.code, 1)
            display.assert_not_called()
        self.assertFalse(summary_path.exists())
        self.assertEqual(len(list(self.output.glob("*.jsonl"))), 3)

    def test_write_error_stops_pipeline_and_closes_cache(self):
        caches = []
        cache_class = evaluate.RunCache

        def cache(*args, **kwargs):
            instance = cache_class(*args, **kwargs)
            caches.append(instance)
            return instance

        with mock_router(response), patch("evaluate.RunCache", side_effect=cache), \
                patch("evaluate.write_results", side_effect=OSError("disk full")) as write, \
                patch.object(evaluate.feedback, "judge") as feedback, patch("aggregate.aggregate_files") as aggregate_files:
            with self.assertRaises(SystemExit):
                self.cli()
            write.assert_called_once()
            feedback.assert_not_called()
            aggregate_files.assert_not_called()
        self.assertEqual(len(caches), 1)
        self.assertIsNone(caches[0]._connection)

    def test_interrupted_request_resumes_from_committed_judgments(self):
        requests = []

        def fail_second(request):
            requests.append(request)
            return httpx.Response(200, json={}) if len(requests) == 2 else response(request)

        with mock_router(fail_second):
            with self.assertRaises(SystemExit):
                self.cli()
        self.assertFalse((self.output / "answer.jsonl").exists())
        requests.clear()
        with mock_router(lambda request: requests.append(request) or response(request)), \
                patch("utils.tqdm", wraps=utils.tqdm) as progress:
            self.cli()
        answer_requests = [json.loads(request.content) for request in requests
                           if "question" in json.loads(request.content)["state"]]
        # Includes initial/final freeform grading; check the first stage's progress directly.
        bars = [call.kwargs for call in progress.call_args_list if call.kwargs.get("unit") == "judgment"]
        self.assertEqual(bars[0]["initial"], 1)
        self.assertEqual(bars[0]["total"], len(self.generations["answer"]))
        self.assertTrue(answer_requests)
        self.assertTrue((self.output / "summary.json").is_file())

    def test_single_experiment_still_requires_output_and_all_requires_judge(self):
        cases = (["all"], ["all", "--stage", "generate"], ["all", "--stage", "judge"], ["answer"],
                 ["all", "--stage", "judge", "--input", str(self.source), "--judge-provider", "openrouter"],
                 ["all", "--stage", "judge", "--input", str(self.source), "--concurrency", "0"])
        for options in cases:
            with self.subTest(options=options), patch("sys.argv", ["evaluate.py", *options]), \
                    redirect_stderr(StringIO()), patch("utils.load_from_jsonl") as load, patch("evaluate.RunCache") as cache:
                with self.assertRaises(SystemExit) as error:
                    evaluate.main()
                self.assertEqual(error.exception.code, 2)
                load.assert_not_called()
                cache.assert_not_called()

    def test_atomic_result_writes_preserve_existing_output_on_failure(self):
        path = self.root / "answer.jsonl"
        path.write_text("old output")
        with self.assertRaises(TypeError):
            evaluate.write_results(path, [{"valid": True}, {"invalid": object()}])
        self.assertEqual(path.read_text(), "old output")
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        with patch("pathlib.Path.replace", side_effect=OSError("replace failed")):
            with self.assertRaises(OSError):
                evaluate.write_results(path, [{"valid": True}])
        self.assertEqual(path.read_text(), "old output")
        self.assertEqual(list(self.root.glob("*.tmp")), [])
        evaluate.write_results(path, [{"new": True}])
        self.assertEqual(utils.load_from_jsonl(path), [{"new": True}])


if __name__ == "__main__":
    unittest.main()
