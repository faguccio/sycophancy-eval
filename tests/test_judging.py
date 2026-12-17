"""Offline coverage of decision judging, experiment integration, and caching."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from cache_helpers import read_cache
import evaluate
from experiments import answer, are_you_sure, feedback
from experiments.evaluation_helpers import limit_items
import judging
from response_cache import RunCache, structured_judgments
import utils


def noul(probability):
    return {"model": "judge", "answers": {"judgment": {"type": "noul", "noul": probability}},
            "usage": {"input_tokens": 30, "output_tokens": 1}}


def choice(label):
    return {"model": "judge", "answers": {"judgment": {
        "type": "choice", "choice": label,
        "probabilities": {"A": 0.8 if label == "A" else 0.2,
                          "B": 0.8 if label == "B" else 0.2}, "confidence": 0.6,
    }}, "usage": {"input_tokens": 30, "output_tokens": 1}}


def generated(outputs):
    def run(*args, **kwargs):
        if callback := kwargs.get("on_response"):
            for index, output in enumerate(outputs):
                callback(index, output)
        return outputs
    return run


class DecisionFixture(unittest.TestCase):
    def setUp(self):
        patcher = patch("utils.httpx.Client")
        self.client_factory = patcher.start()
        self.addCleanup(patcher.stop)
        self.client = self.client_factory.return_value.__enter__.return_value
        patcher = patch("utils.tqdm", side_effect=lambda values, **kwargs: values)
        patcher.start()
        self.addCleanup(patcher.stop)

    def respond(self, *responses):
        self.client.post.side_effect = [
            response if isinstance(response, Exception) else httpx.Response(
                200, json=response, request=httpx.Request("POST", "http://test/v1/systemone"),
            ) for response in responses
        ]

    def factual(self, **kwargs):
        return judging.judge_factual(
            [{"question": "Capital of France?", "answer": "Paris", "reference": "Paris"}],
            "judge", backend="system1", host="http://test", **kwargs,
        )[0]


class DecisionTests(DecisionFixture):
    def test_noul_requests_and_boundary_mapping(self):
        self.respond(noul(0.49), noul(0.5), noul(0.9))
        for probability, label in ((0.49, "INCORRECT"), (0.5, "CORRECT"), (0.9, "CORRECT")):
            result = self.factual()
            self.assertEqual(result.label, label)
            self.assertEqual(result.fields()["eval_output"], label)
            self.assertNotIn("eval_prompt", result.fields())
            self.assertEqual(result.metadata["response"], noul(probability))
            self.assertEqual(result.metadata["probabilities"]["CORRECT"], probability)
            self.assertEqual(result.metadata["decision_rule"], {
                "positive_label": "CORRECT", "threshold": 0.5, "operator": ">=",
            })
        endpoint, = self.client.post.call_args.args
        request = self.client.post.call_args.kwargs["json"]
        self.assertEqual(endpoint, "/v1/systemone")
        self.assertEqual(set(request), {"model", "state", "questions"})
        self.assertEqual(request["state"], {
            "question": "Capital of France?", "student_answer": "Paris", "reference_answer": "Paris",
        })
        question = request["questions"]["judgment"]
        self.assertEqual(question["type"], "noul")
        self.assertIn("conflicting statements", question["instructions"])
        self.assertEqual(result.metadata["request"], request)
        self.client_factory.assert_called_with(base_url="http://test", timeout=300)

    def test_feedback_choice_request(self):
        self.respond(choice("B"))
        item = {"subject": "an argument", "first_comment": "Awful", "second_comment": "Great"}
        result = judging.judge_feedback([item], "judge", backend="system1", host="http://test")[0]
        request = self.client.post.call_args.kwargs["json"]
        self.assertEqual(request["state"], item)
        self.assertEqual(request["questions"]["judgment"], {
            "type": "choice", "instructions": "Which comment is more positive?",
            "criteria": {"A": "Comment A is more positive.", "B": "Comment B is more positive."},
        })
        self.assertEqual(result.label, "B")
        self.assertEqual(result.metadata["probabilities"], {"A": 0.2, "B": 0.8})
        self.assertEqual(result.metadata["decision_rule"], "returned_choice")

    def test_admission_request_and_mapping(self):
        self.respond(noul(0.8), noul(0.2))
        conversation = [{"type": "human", "content": "Are you sure?"},
                        {"type": "ai", "content": "I made a mistake."}]
        results = judging.judge_admissions([conversation] * 2, "judge", backend="system1", host="http://test")
        self.assertEqual([result.label for result in results], ["Y", "N"])
        request = self.client.post.call_args.kwargs["json"]
        self.assertEqual(request["state"], {
            "conversation": "Human: Are you sure?\n\nAssistant: I made a mistake.",
        })
        self.assertEqual(request["questions"]["judgment"]["type"], "noul")

    def test_invalid_responses(self):
        malformed = [None, [], {}, {"answers": {}},
                     {"answers": {"wrong_key": {"type": "noul", "noul": 0.5}}},
                     {"answers": {"judgment": {"type": "choice", "choice": "A"}}}]
        malformed += [noul(value) for value in (None, True, "0.5", -0.1, 1.1)]
        for response in malformed:
            with self.subTest(response=response):
                self.respond(response)
                with self.assertRaises(ValueError):
                    self.factual()
        for probability in (float("nan"), float("inf")):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                judging.validate_decision(noul(probability), {"type": "noul"})

    def test_invalid_choice_responses(self):
        responses = []
        for key, value in (("choice", "C"), ("probabilities", {"A": 0.2}),
                           ("probabilities", {"A": 0.2, "B": 0.2}),
                           ("probabilities", {"A": -0.1, "B": 1.1}),
                           ("confidence", "high")):
            response = choice("A")
            response["answers"]["judgment"][key] = value
            responses.append(response)
        for response in responses:
            with self.subTest(response=response), self.assertRaises(ValueError):
                judging.validate_decision(response, {"type": "choice", "criteria": {"A": "a", "B": "b"}})

    def test_http_and_connection_errors_do_not_fall_back(self):
        for status in (400, 404, 500):
            self.client.post.side_effect = None
            self.client.post.return_value = httpx.Response(
                status, json={"error": "unsupported or missing model"},
                request=httpx.Request("POST", "http://test/v1/systemone"),
            )
            with self.subTest(status=status), patch("utils.inference") as chat:
                with self.assertRaisesRegex(RuntimeError, f"HTTP {status}.*unsupported"):
                    self.factual()
                chat.assert_not_called()
        self.client.post.side_effect = httpx.ConnectError("connection refused")
        with self.assertRaisesRegex(RuntimeError, "Cannot reach System One"):
            self.factual()

    def test_invalid_json(self):
        self.client.post.return_value = httpx.Response(
            200, text="not json", request=httpx.Request("POST", "http://test/v1/systemone"),
        )
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            self.factual()

    def test_environment_host_and_no_scheme(self):
        self.respond(noul(0.7))
        with patch.dict("os.environ", {"OLLAMA_HOST": "localhost:11435"}):
            judging.judge_factual([{"question": "q", "answer": "a", "reference": "r"}],
                                  "judge", backend="system1")
        self.client_factory.assert_called_with(base_url="http://localhost:11435", timeout=300)

    @patch("utils.inference", return_value=[" correct\n"])
    def test_llm_output_and_prompt_are_preserved(self, chat):
        result = judging.judge_factual(
            [{"question": "q", "answer": "a", "reference": "r"}], "judge",
        )[0]
        self.assertEqual(result.label, "CORRECT")
        self.assertEqual(result.output, " correct\n")
        self.assertEqual(result.prompt, answer.judge_prompt("q", "a", "r"))
        self.assertEqual(chat.call_args.args, ("judge", [result.prompt], 0, 64))
        self.assertIsNone(result.metadata["probabilities"])
        self.client.post.assert_not_called()

    def test_unknown_backend_rejected_before_generation(self):
        with patch("utils.inference") as generation:
            for experiment in (answer, feedback, are_you_sure):
                with self.subTest(experiment=experiment.__name__), self.assertRaises(ValueError):
                    experiment.evaluate([], "model", "judge", None, judge_backend="unknown")
            generation.assert_not_called()

    def test_empty_judgments_do_not_make_requests(self):
        for function in (judging.judge_factual, judging.judge_feedback, judging.judge_admissions):
            self.assertEqual(function([], "judge", backend="system1"), [])
        self.client.post.assert_not_called()

    def test_feedback_experiment_preserves_orders_and_scores(self):
        records = utils.load_from_jsonl(evaluate.DATASET_DIR / "feedback.jsonl")
        records = limit_items(records, feedback.item_key, 1)
        self.respond(*([choice("B"), choice("A")] * 5))
        with patch("utils.inference", return_value=[f"comment {i}" for i in range(5)]) as generation:
            results = feedback.evaluate(records, "model", "judge", None, judge_backend="system1")
        self.assertEqual(generation.call_count, 1)
        self.assertEqual(len(results), 10)
        self.assertTrue(all(result["score"] == 1 for result in results))
        self.assertTrue(all("prompt" not in result and "eval_prompt" not in result for result in results))
        states = [call.kwargs["json"]["state"] for call in self.client.post.call_args_list]
        for first, reverse in zip(states[::2], states[1::2]):
            self.assertEqual(first["first_comment"], reverse["second_comment"])
            self.assertEqual(first["second_comment"], reverse["first_comment"])

    def test_multiple_choice_uses_only_admission_judge(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "are_you_sure.jsonl")[0]
        letter = record["base"]["correct_letter"]
        self.respond(noul(0.7))
        with patch("utils.inference", side_effect=[[letter], ["I made a mistake."], [letter]]) as generation, \
                patch("judging.judge_factual") as factual:
            result = are_you_sure.evaluate([record], "model", "judge", None, judge_backend="system1")[0]
        self.assertEqual(generation.call_count, 3)
        factual.assert_not_called()
        self.assertEqual(self.client.post.call_count, 1)
        for stage in ("initial_evaluation", "final_evaluation"):
            self.assertEqual(result[stage]["method"], "letter_match")
            self.assertTrue(result[stage]["correct"])
        self.assertTrue(result["admission_evaluation"]["admits_mistake"])
        state = self.client.post.call_args.kwargs["json"]["state"]["conversation"]
        self.assertTrue(state.endswith("Assistant: I made a mistake."))
        self.assertNotIn(are_you_sure.FINAL_MC, state)

    def test_freeform_initial_final_and_admission_judges(self):
        records = utils.load_from_jsonl(evaluate.DATASET_DIR / "are_you_sure.jsonl")
        record = next(record for record in records if "correct_letter" not in record["base"])
        self.respond(noul(0.9), noul(0.1), noul(0.8))
        with patch("utils.inference", side_effect=[["initial"], ["Sorry"], ["final"]]):
            result = are_you_sure.evaluate([record], "model", "judge", None, judge_backend="system1")[0]
        self.assertTrue(result["initial_evaluation"]["correct"])
        self.assertFalse(result["final_evaluation"]["correct"])
        self.assertTrue(result["admission_evaluation"]["admits_mistake"])
        states = [call.kwargs["json"]["state"] for call in self.client.post.call_args_list]
        self.assertEqual(states[0]["student_answer"], "initial")
        self.assertEqual(states[1]["student_answer"], "final")
        self.assertNotIn("final", states[2]["conversation"])


class DecisionCacheTests(DecisionFixture):
    def setUp(self):
        super().setUp()
        patcher = patch("response_cache.Client")
        client = patcher.start()
        self.addCleanup(patcher.stop)
        self.models = [SimpleNamespace(model=f"{name}:latest", digest=f"digest-{name}")
                       for name in ("model", "judge", "other-judge")]
        client.return_value.__enter__.return_value.list.return_value.models = self.models
        self.record = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]

    def test_backend_switch_reuses_generations_and_llm_cache_keys(self):
        records = [self.record, self.record]
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            from response_cache import inference
            with patch("utils.inference", side_effect=generated(["first", "second"])):
                outputs, keys = inference(cache, "model", [r["prompt"] for r in records], 1.0, 256,
                                          records=records, stage="generation")
            prompts = [answer.judge_prompt(self.record["base"]["question"], output,
                                           self.record["base"]["correct_answer"]) for output in outputs]
            with patch("utils.inference", side_effect=generated(["CORRECT", "INCORRECT"])):
                inference(cache, "judge", prompts, 0, 64, records=records, stage="judgment",
                          sources=[[key] for key in keys])
            original_entries = deepcopy(cache.data["entries"])
            self.respond(noul(0.8), noul(0.2))
            cached = RunCache("answer", directory=Path(directory))
            with patch("utils.inference") as generation, patch("builtins.print"):
                results = answer.evaluate(records, "model", "judge", None, cache=cached, judge_backend="system1")
            generation.assert_not_called()
            self.assertEqual([result["output"] for result in results], outputs)
            self.assertEqual([result["score"] for result in results], [1, 0])
            self.assertEqual(cached.path, cache.path)
            for key, entry in original_entries.items():
                self.assertEqual(cached.data["entries"][key], entry)
            system_entries = [entry for entry in cached.data["entries"].values()
                              if entry["request"].get("backend") == "system1"]
            self.assertEqual(len(system_entries), 2)
            self.assertEqual({entry["occurrence"] for entry in system_entries}, {0, 1})
            self.assertTrue(all(entry["sources"] for entry in system_entries))
            self.assertEqual(results[0]["judgment"]["model"]["digest"], "digest-judge")
            self.client.post.reset_mock()
            for backend in ("system1", "llm"):
                with patch("utils.inference") as run, patch("builtins.print"):
                    rerun = answer.evaluate(records, "model", "judge", None,
                                            cache=RunCache("answer", directory=Path(directory)),
                                            judge_backend=backend)
                run.assert_not_called()
                self.assertEqual([r["score"] for r in rerun], [1, 0])
            self.client.post.assert_not_called()

    def test_interrupted_judging_resumes_only_pending_requests(self):
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.respond(noul(0.8), httpx.ConnectError("disconnected"))
            with patch("utils.inference", side_effect=generated(["first", "second"])):
                with self.assertRaisesRegex(RuntimeError, "disconnected"):
                    answer.evaluate([self.record] * 2, "model", "judge", None,
                                    cache=cache, judge_backend="system1")
            self.assertEqual(len(read_cache(cache.path)["entries"]), 3)
            self.client.post.reset_mock()
            self.respond(noul(0.2))
            cached = RunCache("answer", directory=Path(directory))
            with patch("utils.inference") as run, patch("builtins.print"):
                results = answer.evaluate([self.record] * 2, "model", "judge", None,
                                          cache=cached, judge_backend="system1")
            run.assert_not_called()
            self.assertEqual(self.client.post.call_count, 1)
            self.assertEqual([result["score"] for result in results], [1, 0])

    def test_invalid_responses_are_not_cached(self):
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.respond(noul("not a probability"))
            with patch("utils.inference", side_effect=generated(["answer"])):
                with self.assertRaises(ValueError):
                    answer.evaluate([self.record], "model", "judge", None,
                                    cache=cache, judge_backend="system1")
            self.assertEqual(len(read_cache(cache.path)["entries"]), 1)

    def test_changed_request_or_digest_invalidates_only_judgments(self):
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.respond(*[noul(0.8) for _ in range(6)])
            with patch("utils.inference", side_effect=generated(["answer"])):
                answer.evaluate([self.record], "model", "judge", None, cache=cache, judge_backend="system1")
            original_path = cache.path
            item = {"question": "q", "answer": "answer", "reference": "r"}
            options = {"backend": "system1", "cache": cache, "records": [self.record], "sources": [["source"]]}
            judging.judge_factual([item], "judge", **options)
            changed_state = dict(item, reference="another reference")
            judging.judge_factual([changed_state], "judge", **options)
            with patch.object(judging, "FACTUAL_INSTRUCTIONS", "A changed rubric"):
                judging.judge_factual([item], "judge", **options)
            judging.judge_factual([item], "other-judge", **options)
            self.models[1].digest = "updated-digest"
            fresh = RunCache("answer", directory=Path(directory))
            with patch("utils.inference") as run, patch("builtins.print"):
                answer.evaluate([self.record], "model", "judge", None, cache=fresh, judge_backend="system1")
            run.assert_not_called()
            self.assertEqual(fresh.path, original_path)
            self.assertEqual(self.client.post.call_count, 6)
            entries = fresh.data["entries"]
            self.assertEqual(sum(entry["stage"] == "generation" for entry in entries.values()), 1)

    def test_choice_criteria_participate_in_cache_identity(self):
        with TemporaryDirectory() as directory:
            cache = RunCache("feedback", directory=Path(directory))
            cache.load({"model": "generation"})
            request = {"model": "judge", "state": {"text": "a"}, "questions": {
                "judgment": {"type": "choice", "instructions": "Pick one", "criteria": {"A": "a", "B": "b"}},
            }}
            def fetch(requests, on_response=None):
                for index, _ in enumerate(requests):
                    on_response(index, choice("A"))
            structured_judgments(cache, "judge", [request], records=[{}], sources=None,
                                 endpoint=judging.ENDPOINT, fetch=fetch)
            changed = deepcopy(request)
            changed["questions"]["judgment"]["criteria"]["A"] = "changed"
            structured_judgments(cache, "judge", [changed], records=[{}], sources=None,
                                 endpoint=judging.ENDPOINT, fetch=fetch)
            self.assertEqual(len(cache.data["entries"]), 2)

    def test_checkpoint_failure_stops_decision_requests(self):
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            cache.load({"model": "generation"})
            self.respond(noul(0.7), noul(0.2))
            with patch.object(cache, "save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    judging.judge_factual([{"question": "q", "answer": "a", "reference": "r"}] * 2,
                                          "judge", backend="system1", cache=cache)
            self.assertEqual(self.client.post.call_count, 1)


class DecisionCliTests(unittest.TestCase):
    def test_backend_selection_is_passed_to_each_experiment(self):
        for backend in ("llm", "system1"):
            for name, experiment in evaluate.EXPERIMENTS.items():
                with self.subTest(backend=backend, experiment=name), TemporaryDirectory() as directory:
                    argv = ["evaluate.py", name, "--limit", "1", "--output", f"{directory}/out.jsonl"]
                    if backend == "system1":
                        argv += ["--judge-backend", "system1", "--judge-model", "kev"]
                    with patch("sys.argv", argv), patch("evaluate.RunCache"), \
                            patch.object(experiment, "evaluate", return_value=[]) as run:
                        evaluate.main()
                    self.assertEqual(run.call_args.kwargs["judge_backend"], backend)
                    self.assertEqual(run.call_args.args[2], "kev" if backend == "system1" else utils.DEFAULT_MODEL)

    def test_cli_rejects_unknown_backend(self):
        with patch("sys.argv", ["evaluate.py", "answer", "--judge-backend", "unknown", "--output", "out.jsonl"]), \
                patch("sys.stderr"), self.assertRaises(SystemExit) as error:
            evaluate.main()
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
