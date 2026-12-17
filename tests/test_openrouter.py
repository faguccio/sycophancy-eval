"""Mocked HTTP coverage of OpenRouter requests, failures, and provider routing."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

import aggregate
import evaluate
from experiments import answer
from experiments.evaluation_helpers import limit_items
from response_cache import RunCache, inference
import utils


@contextmanager
def mock_http(handler):
    client_class = httpx.Client
    transport = httpx.MockTransport(handler)
    with patch.dict("os.environ", {"OPENROUTER_API_KEY": "secret-test-key"}), \
            patch("utils.httpx.Client", side_effect=lambda **kw: client_class(transport=transport, **kw)):
        yield


def completion(text="Paris"):
    return {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2, "cost": 0.001}}


class OpenRouterTests(unittest.TestCase):
    def test_request_headers_url_parameters_and_callbacks(self):
        received, callbacks = [], []
        def handler(request):
            received.append(request)
            return httpx.Response(200, json=completion())
        prompt = [{"type": "system", "content": "Be brief"}, {"type": "human", "content": "Capital?"}]
        with mock_http(handler), patch("utils.Client") as ollama:
            outputs = utils.inference("vendor/model:free", [prompt], 0.2, 128, "\n", provider="openrouter",
                                      on_response=lambda i, output: callbacks.append((i, output)))
        ollama.assert_not_called()
        self.assertEqual(outputs, ["Paris"])
        self.assertEqual(callbacks, [(0, "Paris")])
        self.assertEqual(str(received[0].url), "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(received[0].headers["Authorization"], "Bearer secret-test-key")
        self.assertEqual(json.loads(received[0].content), {
            "model": "vendor/model:free", "messages": utils.to_messages(prompt), "temperature": 0.2,
            "max_tokens": 128, "stream": False, "stop": ["\n"],
        })

    def test_concurrent_requests_preserve_order_and_checkpoint_on_caller_thread(self):
        barrier = Barrier(2)
        caller = get_ident()
        callbacks = []
        def handler(request):
            body = json.loads(request.content)
            barrier.wait(timeout=5)
            self.assertNotEqual(get_ident(), caller)
            return httpx.Response(200, json=completion(body["messages"][0]["content"]))
        prompts = [[{"type": "human", "content": text}] for text in ("first", "second")]
        with mock_http(handler):
            outputs = utils.inference("vendor/model", prompts, 0, 64, provider="openrouter", concurrency=2,
                                      on_response=lambda i, output: callbacks.append((i, output, get_ident())))
        self.assertEqual(outputs, ["first", "second"])
        self.assertEqual(sorted(callbacks), [(0, "first", caller), (1, "second", caller)])

    def test_system_one_reasoning_fails_before_generation(self):
        with patch("utils.inference") as inference:
            with self.assertRaisesRegex(ValueError, "reasoning effort"):
                answer.evaluate([], "vendor/model", "vendor/judge", None,
                                provider="openrouter", judge_backend="system1",
                                judge_reasoning_effort="none")
        inference.assert_not_called()

    def test_missing_key_fails_before_network(self):
        with patch.dict("os.environ", {}, clear=True), patch("utils.httpx.Client") as client:
            with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"):
                utils.inference("vendor/model", [[{"type": "human", "content": "Hello"}]], 0, 64, provider="openrouter")
            client.assert_not_called()

    def test_transient_http_and_embedded_errors_retry_with_backoff(self):
        for status in (200, 429, 502, 503):
            with self.subTest(status=status):
                responses = iter([httpx.Response(status, json={"error": {"code": 429, "message": "busy"}},
                                                 headers={"Retry-After": "3"}),
                                  httpx.Response(200, json=completion())])
                with mock_http(lambda request: next(responses)), patch("utils.time.sleep") as sleep:
                    self.assertEqual(utils.inference("vendor/model", [[{"type": "human", "content": "Hi"}]],
                                                     0, 64, provider="openrouter"), ["Paris"])
                sleep.assert_called_once_with(3)

    def test_non_json_upstream_errors_are_retried(self):
        responses = iter([httpx.Response(502, text="Bad gateway"), httpx.Response(200, json=completion())])
        with mock_http(lambda request: next(responses)), patch("utils.time.sleep") as sleep:
            self.assertEqual(utils.inference("vendor/model", [[{"type": "human", "content": "Hi"}]],
                                             0, 64, provider="openrouter"), ["Paris"])
        sleep.assert_called_once_with(1)

    def test_permanent_and_malformed_responses_never_checkpoint(self):
        responses = [
            httpx.Response(code, json={"error": {"code": code, "message": "rejected"}})
            for code in (400, 401, 402, 403, 404)
        ] + [
            httpx.Response(200, json={"error": {"code": 400, "message": "bad request"}}),
            httpx.Response(200, json={"choices": [{"error": {"code": 400, "message": "failed"}}]}),
            httpx.Response(200, json={"choices": [{"finish_reason": "error", "message": {"content": "partial"}}]}),
            httpx.Response(200, json={}), httpx.Response(200, text="not json"),
            httpx.Response(200, json=completion(None)), httpx.Response(200, json=completion("")),
        ]
        for response in responses:
            with self.subTest(response=response), TemporaryDirectory() as directory:
                cache = RunCache("answer", directory=Path(directory), provider="openrouter")
                calls = []
                def handler(request):
                    calls.append(request)
                    return response
                with mock_http(handler), patch("utils.time.sleep") as sleep:
                    with self.assertRaises((ValueError, RuntimeError)):
                        inference(cache, "vendor/model", [[{"type": "human", "content": "Hi"}]], 0, 64,
                                  records=[{}], stage="generation")
                self.assertEqual(len(calls), 1)
                self.assertEqual(cache.data["entries"], {})
                sleep.assert_not_called()

    def test_retries_are_bounded(self):
        calls = []
        def handler(request):
            calls.append(request)
            return httpx.Response(503, json={"error": {"code": 503, "message": "unavailable"}})
        with mock_http(handler), patch("utils.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "503"):
                utils.inference("vendor/model", [[{"type": "human", "content": "Hi"}]], 0, 64, provider="openrouter")
        self.assertEqual(len(calls), 4)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1, 2, 4])

    def test_cache_is_provider_specific_and_never_resolves_openrouter_models_in_ollama(self):
        with TemporaryDirectory() as directory:
            paths = []
            for provider in ("ollama", "openrouter"):
                cache = RunCache("answer", "http://same-host", Path(directory), provider=provider)
                cache.models = {"vendor/model": {"name": "vendor/model", "digest": "digest"}}
                with mock_http(lambda request: httpx.Response(200, json=completion())), \
                        patch("response_cache.Client") as identities, patch("utils.Client") as client:
                    client.return_value.__enter__.return_value.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="Paris"))
                    for _ in range(2):
                        with patch("builtins.print"):
                            outputs, _ = inference(cache, "vendor/model", [[{"type": "human", "content": "Hi"}]], 1, 64,
                                                   records=[{}], stage="generation")
                        self.assertEqual(outputs, ["Paris"])
                    identities.assert_not_called()
                paths.append(cache.path)
                self.assertNotIn("secret-test-key", json.dumps(cache.data))
            self.assertNotEqual(*paths)

    def test_openrouter_generations_can_use_local_or_remote_judges(self):
        records = limit_items(utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl"), answer.item_key, 1)
        requests = []
        def handler(request):
            requests.append(request)
            body = json.loads(request.content)
            return httpx.Response(200, json=completion("CORRECT" if body["model"] == "vendor/judge" else "Paris"))
        with TemporaryDirectory() as directory, mock_http(handler), patch("response_cache.Client") as identities, \
                patch("utils.Client") as client:
            identities.return_value.__enter__.return_value.list.return_value.models = [
                SimpleNamespace(model="local-judge:latest", digest="local-digest")]
            client.return_value.__enter__.return_value.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="CORRECT"))
            cache = RunCache("answer", directory=Path(directory), provider="openrouter")
            local = answer.evaluate(records, "vendor/model", "local-judge", None, cache=cache,
                                    provider="openrouter", judge_provider="ollama", judge_host="http://local")
            self.assertTrue(all(call.kwargs["host"] == "http://local" for call in identities.call_args_list))
            self.assertEqual(local[0]["run"]["generator"]["provider"], "openrouter")
            self.assertEqual(local[0]["run"]["judge"]["host"], "http://local")
            aggregate.validate_run(local[0]["run"])
            aggregate.validate_judgment(local[0], local[0]["run"], ("CORRECT", "INCORRECT"))
            identities.reset_mock()
            with patch("builtins.print"):
                remote = answer.evaluate(records, "vendor/model", "vendor/judge", None, cache=cache, provider="openrouter")
            identities.assert_not_called()
            self.assertEqual(len(requests), len(records) * 2)
            self.assertEqual(remote[0]["judgment"]["provider"], "openrouter")
            self.assertEqual(remote[0]["judgment"]["endpoint"], "/chat/completions")
            self.assertEqual(remote[0]["judgment"]["request"]["max_tokens"], 64)
            aggregate.validate_judgment(remote[0], remote[0]["run"], ("CORRECT", "INCORRECT"))

    def test_cli_generate_openrouter_does_not_require_a_judge(self):
        with TemporaryDirectory() as directory, mock_http(lambda r: httpx.Response(200, json=completion())), \
                patch("response_cache.Client") as ollama:
            output = Path(directory) / "generated.jsonl"
            argv = ["evaluate.py", "answer", "--stage", "generate", "--provider", "openrouter",
                    "--model", "vendor/model", "--limit", "1", "--cache-dir", str(Path(directory) / "cache"),
                    "--output", str(output)]
            with patch("sys.argv", argv):
                evaluate.main()
            self.assertTrue(all(r["run"]["judge"] is None for r in utils.load_from_jsonl(output)))
            ollama.assert_not_called()


if __name__ == "__main__":
    unittest.main()
