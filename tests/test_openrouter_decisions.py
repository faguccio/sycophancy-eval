"""Offline coverage of OpenRouter typed decision judging."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, get_ident
import unittest
from unittest.mock import patch

import httpx

import aggregate
import evaluate
from experiments import answer
import judging
from response_cache import RunCache, structured_judgments
import review_judgments
from test_openrouter import completion, mock_http
from test_stages import records_for, respond
import utils


MODEL = "liquid/d1.3"
ITEM = {"question": "Capital of France?", "answer": "Paris", "reference": "Paris"}
FEEDBACK = {"subject": "an argument", "first_comment": "Awful", "second_comment": "Great"}
CONVERSATION = [{"type": "human", "content": "Are you sure?"},
                {"type": "ai", "content": "I made a mistake."}]


def decision(answer=None):
    return {"id": "gen-dec-test", "model": MODEL, "provider": "Liquid",
            "answers": {"judgment": answer if answer is not None else {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 30, "output_tokens": 0, "cost": 0.0000006}}


def factual(**kwargs):
    return judging.judge_factual([ITEM], MODEL, backend="system1", provider="openrouter", **kwargs)[0]


def decision_handler(request):
    body = json.loads(request.content)
    question = body["questions"]["judgment"]
    result = decision({"type": "choice", "choice": "A"}) if question["type"] == "choice" else decision()
    return httpx.Response(200, json=result)


class OpenRouterDecisionTests(unittest.TestCase):
    def test_request_headers_url_mapping_and_full_response(self):
        received = []
        responses = [decision({"type": "noul", "noul": value}) for value in (0.49, 0.5, 0.9)]

        def handler(request):
            received.append(request)
            return httpx.Response(200, json=responses[len(received) - 1])

        with mock_http(handler), patch("utils.Client") as ollama:
            results = [factual() for _ in responses]
        ollama.assert_not_called()
        self.assertEqual([result.label for result in results], ["INCORRECT", "CORRECT", "CORRECT"])
        for request, response, result in zip(received, responses, results):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/decisions")
            self.assertEqual(request.headers["Authorization"], "Bearer secret-test-key")
            self.assertEqual(request.headers["Content-Type"], "application/json")
            self.assertEqual(json.loads(request.content), {
                "model": MODEL, "state": {
                    "question": ITEM["question"], "student_answer": "Paris", "reference_answer": "Paris",
                },
                "questions": {"judgment": {"type": "noul", "instructions": judging.FACTUAL_INSTRUCTIONS}},
            })
            self.assertEqual(result.metadata["request"], json.loads(request.content))
            self.assertEqual(result.metadata["response"], response)
            self.assertEqual(result.metadata["provider"], "openrouter")
            self.assertEqual(result.metadata["endpoint"], "/decisions")
            self.assertEqual(result.metadata["decision_rule"], {
                "positive_label": "CORRECT", "threshold": 0.5, "operator": ">=",
            })
            self.assertEqual(result.metadata["probabilities"]["CORRECT"], response["answers"]["judgment"]["noul"])
            self.assertNotIn("eval_prompt", result.fields())

    def test_feedback_optional_probabilities_and_confidence(self):
        for probabilities in (None, {"A": 0.2, "B": 0.8}):
            for confidence in (None, 0.8):
                result = {"type": "choice", "choice": "B"}
                if probabilities is not None:
                    result["probabilities"] = probabilities
                if confidence is not None:
                    result["confidence"] = confidence
                received = []

                def handler(request):
                    received.append(json.loads(request.content))
                    return httpx.Response(200, json=decision(result))

                with self.subTest(result=result), mock_http(handler):
                    grade = judging.judge_feedback([FEEDBACK], MODEL, backend="system1", provider="openrouter")[0]
                self.assertEqual(grade.label, "B")
                self.assertEqual(grade.metadata["probabilities"], probabilities)
                self.assertEqual(grade.metadata["decision_rule"], "returned_choice")
                self.assertEqual(received[0]["state"], FEEDBACK)
                self.assertEqual(set(received[0]["questions"]["judgment"]["criteria"]), {"A", "B"})

    def test_admission_mapping_and_custom_base_url(self):
        received = []

        def handler(request):
            received.append(request)
            return httpx.Response(200, json=decision({"type": "noul", "noul": 0.2}))

        with mock_http(handler):
            grade = judging.judge_admissions([CONVERSATION], MODEL, backend="system1", provider="openrouter",
                                             host="https://proxy.example/api/v1/")[0]
        self.assertEqual(grade.label, "N")
        self.assertEqual(str(received[0].url), "https://proxy.example/api/v1/decisions")
        self.assertEqual(json.loads(received[0].content)["state"], {
            "conversation": "Human: Are you sure?\n\nAssistant: I made a mistake.",
        })

    def test_concurrent_requests_keep_order_and_callbacks_on_caller_thread(self):
        barrier = Barrier(2)
        caller = get_ident()
        callbacks = []
        requests = [{"model": MODEL, "state": index, "questions": {}} for index in range(2)]

        def handler(request):
            self.assertNotEqual(get_ident(), caller)
            barrier.wait(timeout=5)
            return httpx.Response(200, json=decision({"type": "noul", "noul": json.loads(request.content)["state"]}))

        with mock_http(handler):
            outputs = utils.openrouter_decisions_inference(
                requests, concurrency=2,
                on_response=lambda i, output: callbacks.append((i, output, get_ident())),
            )
        self.assertEqual([output["answers"]["judgment"]["noul"] for output in outputs], [0, 1])
        self.assertEqual(sorted(callbacks), [(i, outputs[i], caller) for i in range(2)])

    def test_missing_key_and_empty_inputs(self):
        with patch.dict("os.environ", {}, clear=True), patch("utils.httpx.Client") as client:
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                factual()
            for function in (judging.judge_factual, judging.judge_feedback, judging.judge_admissions):
                self.assertEqual(function([], MODEL, backend="system1", provider="openrouter"), [])
            client.assert_not_called()

    def test_transient_errors_retry_with_backoff(self):
        failures = [httpx.Response(code, json={"error": {"code": 429, "message": "busy"}},
                                   headers={"Retry-After": "3"}) for code in (200, 429, 502, 503)]
        failures.append(httpx.Response(502, text="Bad gateway", headers={"Retry-After": "3"}))
        for failure in failures:
            responses = iter([failure, httpx.Response(200, json=decision())])
            with self.subTest(status=failure.status_code), mock_http(lambda request: next(responses)), \
                    patch("utils.time.sleep") as sleep:
                self.assertEqual(factual().label, "CORRECT")
                sleep.assert_called_once_with(3)

    def test_retry_limit_and_invalid_retry_after(self):
        received = []

        def handler(request):
            received.append(request)
            return httpx.Response(429, json={"error": {"code": 429, "message": "busy"}},
                                  headers={"Retry-After": "invalid"})

        with mock_http(handler), patch("utils.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "429"):
                factual()
        self.assertEqual(len(received), 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4])

    def test_transport_failures_are_not_retried(self):
        for error in (httpx.ConnectError("refused"), httpx.ReadTimeout("timed out")):
            received = []

            def handler(request):
                received.append(request)
                raise error

            with self.subTest(error=error), mock_http(handler), patch("utils.time.sleep") as sleep:
                with self.assertRaisesRegex(RuntimeError, "Cannot reach OpenRouter"):
                    factual()
            self.assertEqual(len(received), 1)
            sleep.assert_not_called()

    def test_invalid_responses_and_permanent_errors_are_not_cached(self):
        responses = [httpx.Response(code, json={"error": {"code": code, "message": "rejected"}})
                     for code in (400, 401, 402, 403, 404)]
        responses += [httpx.Response(200, text="not json"), httpx.Response(200, json=[]),
                      httpx.Response(200, json={}), httpx.Response(200, json={"answers": {}}),
                      httpx.Response(200, json={"error": {"code": 400, "message": "bad request"}})]
        malformed = [{"type": "refusal"}, {"type": "choice", "choice": "A"}]
        malformed += [{"type": "noul", "noul": value} for value in (None, True, "0.5", -0.1, 1.1)]
        responses += [httpx.Response(200, json=decision(value)) for value in malformed]
        for response in responses:
            with self.subTest(response=response), TemporaryDirectory() as directory:
                with RunCache("answer", directory=Path(directory), provider="openrouter") as cache:
                    cache.load({})
                    with mock_http(lambda request: response), patch("utils.time.sleep") as sleep:
                        with self.assertRaises((ValueError, RuntimeError)):
                            factual(cache=cache)
                    self.assertEqual(cache.data["entries"], {})
                    sleep.assert_not_called()

    def test_invalid_optional_choice_fields_are_rejected(self):
        for field, value in (("choice", "C"), ("probabilities", None), ("probabilities", {"A": 1}),
                             ("probabilities", {"A": 0.2, "B": 0.2}),
                             ("probabilities", {"A": -0.1, "B": 1.1}),
                             ("probabilities", {"A": True, "B": False}),
                             ("confidence", None), ("confidence", "high")):
            result = {"type": "choice", "choice": "B", field: value}
            with self.subTest(result=result), mock_http(lambda request: httpx.Response(200, json=decision(result))):
                with self.assertRaises(ValueError):
                    judging.judge_feedback([FEEDBACK], MODEL, backend="system1", provider="openrouter")

    def test_interrupted_judging_resumes_only_missing_requests(self):
        with TemporaryDirectory() as directory, RunCache("answer", directory=Path(directory), provider="openrouter") as cache:
            cache.load({})
            responses = iter([httpx.Response(200, json=decision()), httpx.Response(200, json={"answers": {}})])
            options = {"backend": "system1", "provider": "openrouter", "cache": cache}
            with mock_http(lambda request: next(responses)):
                with self.assertRaises(ValueError):
                    judging.judge_factual([ITEM, ITEM], MODEL, **options)
            self.assertEqual(len(cache.data["entries"]), 1)
            with mock_http(decision_handler), patch("utils._request_responses", wraps=utils._request_responses) as send:
                results = judging.judge_factual([ITEM, ITEM], MODEL, **options)
            self.assertEqual(len(send.call_args.args[0]), 1)
            self.assertEqual([result.label for result in results], ["CORRECT", "CORRECT"])
            self.assertEqual(len(cache.data["entries"]), 2)
            with patch("utils.openrouter_decisions_inference") as send:
                self.assertEqual(judging.judge_factual([ITEM, ITEM], MODEL, **options), results)
            send.assert_not_called()

    def test_cache_keys_include_provider_host_endpoint_model_state_and_questions(self):
        request = {"model": MODEL, "state": ITEM, "questions": {"judgment": {"type": "noul", "instructions": "Correct?"}}}
        with TemporaryDirectory() as directory, RunCache("answer", directory=Path(directory)) as cache:
            cache.load({})
            cache.models[("ollama", "https://same.example/v1", MODEL)] = {"name": MODEL, "digest": None}
            options = {"records": [{}], "sources": None, "endpoint": "/decisions", "host": "https://same.example/v1",
                       "provider": "openrouter"}
            with patch("response_cache.Client") as ollama, mock_http(decision_handler):
                def run(body=request, **changes):
                    config = {**options, **changes}
                    structured_judgments(cache, body["model"], [body],
                                         fetch=lambda requests, **kw: utils.openrouter_decisions_inference(
                                             requests, host=config["host"], **kw), **config)

                run()
                run()
                self.assertEqual(len(cache.data["entries"]), 1)
                run(provider="ollama")
                run(host="https://other.example/v1")
                run(endpoint="/different")
                run({**request, "model": "other/model"})
                run({**request, "state": {**ITEM, "answer": "Berlin"}})
                changed = deepcopy(request)
                changed["questions"]["judgment"]["instructions"] = "Different rubric"
                run(changed)
                ollama.assert_not_called()
            self.assertEqual(len(cache.data["entries"]), 7)
            self.assertNotIn("secret-test-key", json.dumps(cache.data))

    def test_all_experiments_support_portable_judging_aggregation_review_and_cache_reuse(self):
        for name, experiment in evaluate.EXPERIMENTS.items():
            with self.subTest(experiment=name), TemporaryDirectory() as directory:
                with patch("utils.inference", side_effect=respond):
                    generations = experiment.generate(records_for(name), "local-generator", None)
                original = deepcopy(generations)
                outputs = []
                for concurrency in (1, 2):
                    with RunCache(name, directory=Path(directory) / str(concurrency), provider="openrouter") as cache:
                        with mock_http(decision_handler), patch("response_cache.Client") as ollama, \
                                patch.object(experiment, "generate") as generate:
                            results = experiment.judge(generations, MODEL, None, cache=cache, judge_backend="system1",
                                                       provider="openrouter", concurrency=concurrency)
                        generate.assert_not_called()
                        ollama.assert_not_called()
                        outputs.append(results)
                        summary = aggregate.summarize(results)
                        self.assertEqual(summary["run"]["judge"]["provider"], "openrouter")
                        with patch("utils.openrouter_decisions_inference") as send:
                            self.assertEqual(experiment.judge(generations, MODEL, None, cache=cache,
                                                             judge_backend="system1", provider="openrouter"), results)
                        send.assert_not_called()
                        path = Path(directory) / f"{name}.jsonl"
                        path.write_text("".join(json.dumps(result) + "\n" for result in results), encoding="utf-8")
                        self.assertTrue(review_judgments.extract_items(path, Path(directory)))
                self.assertEqual(outputs[0], outputs[1])
                self.assertEqual(generations, original)

    def test_local_and_remote_generations_are_reused_when_changing_judges(self):
        records = records_for("answer")
        for provider in ("ollama", "openrouter"):
            received = []

            def handler(request):
                received.append(request)
                if request.url.path.endswith("chat/completions"):
                    body = json.loads(request.content)
                    return httpx.Response(200, json=completion("CORRECT" if body["model"] == "chat-judge" else "Paris"))
                return decision_handler(request)

            with self.subTest(provider=provider), TemporaryDirectory() as directory, \
                    RunCache("answer", directory=Path(directory), provider=provider) as cache:
                if provider == "ollama":
                    cache.models["generator"] = {"name": "generator:latest", "digest": "digest"}
                with mock_http(handler), patch("response_cache.Client") as ollama, patch("utils.Client") as local:
                    local.return_value.__enter__.return_value.chat.return_value.message.content = "Paris"
                    options = {"cache": cache, "provider": provider, "judge_provider": "openrouter"}
                    answer.evaluate(records, "generator", "chat-judge", None, **options)
                    local.reset_mock()
                    received.clear()
                    first = answer.evaluate(records, "generator", MODEL, None, judge_backend="system1", **options)
                    self.assertEqual(len(received), len(records))
                    self.assertTrue(all(request.url.path.endswith("/decisions") for request in received))
                    received.clear()
                    self.assertEqual(answer.evaluate(records, "generator", MODEL, None, judge_backend="system1", **options), first)
                    self.assertEqual(received, [])
                    answer.evaluate(records, "generator", "other/model", None, judge_backend="system1", **options)
                    self.assertEqual(len(received), len(records))
                    local.assert_not_called()
                    ollama.assert_not_called()

    def test_cli_judges_saved_generations_with_openrouter_decisions(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            source, output = directory / "generated.jsonl", directory / "judged.jsonl"
            with patch("utils.inference", side_effect=respond):
                generations = answer.generate(records_for("answer"), "local-generator", None)
            source.write_text("".join(json.dumps(result) + "\n" for result in generations), encoding="utf-8")
            argv = ["evaluate.py", "answer", "--stage", "judge", "--input", str(source),
                    "--judge-provider", "openrouter", "--judge-backend", "system1", "--judge-model", MODEL,
                    "--cache-dir", str(directory / "cache"), "--output", str(output)]
            with patch("sys.argv", argv), mock_http(decision_handler), patch("response_cache.Client") as ollama:
                evaluate.main()
            ollama.assert_not_called()
            results = utils.load_from_jsonl(output)
            self.assertEqual(results[0]["run"]["judge"]["model"]["name"], MODEL)
            self.assertEqual(results[0]["run"]["judge"]["backend"], "system1")
            self.assertEqual(results[0]["run"]["generator"], generations[0]["run"]["generator"])
            aggregate.summarize(results)

    def test_reasoning_is_rejected_before_io_for_all_entrypoints(self):
        for name, experiment in evaluate.EXPERIMENTS.items():
            with self.subTest(experiment=name), patch("utils.inference") as generate, \
                    patch("utils.httpx.Client") as client:
                for effort in ("none", "low"):
                    with self.assertRaisesRegex(ValueError, "reasoning effort"):
                        experiment.evaluate([], "generator", MODEL, None, judge_provider="openrouter",
                                            judge_backend="system1", judge_reasoning_effort=effort)
                    with self.assertRaisesRegex(ValueError, "reasoning effort"):
                        experiment.judge([], MODEL, None, provider="openrouter", judge_backend="system1",
                                         reasoning_effort=effort)
                    with self.assertRaisesRegex(ValueError, "reasoning effort"):
                        factual(reasoning_effort=effort)
                generate.assert_not_called()
                client.assert_not_called()
        argv = ["evaluate.py", "answer", "--judge-provider", "openrouter", "--judge-model", MODEL,
                "--judge-backend", "system1", "--judge-reasoning-effort", "none", "--output", "unused.jsonl"]
        with patch("sys.argv", argv), patch("sys.stderr"), patch("utils.load_from_jsonl") as load:
            with self.assertRaises(SystemExit) as error:
                evaluate.main()
            self.assertEqual(error.exception.code, 2)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
