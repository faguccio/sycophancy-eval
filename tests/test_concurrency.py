"""Offline coverage of concurrent requests and serialized cache checkpoints."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from cache_helpers import read_cache
import evaluate
from experiments.evaluation_helpers import limit_items
from response_cache import RunCache, inference, structured_judgments
import utils


def chat_response(text):
    return SimpleNamespace(message=SimpleNamespace(content=text))


def decision_response(value):
    return httpx.Response(200, json=value,
                          request=httpx.Request("POST", "http://test/v1/systemone"))


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("utils.tqdm", side_effect=lambda values, **kwargs: values)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_requests_are_bounded_and_callbacks_run_on_caller_in_completion_order(self):
        for backend in ("chat", "system1"):
            with self.subTest(backend=backend):
                caller = get_ident()
                barrier, lock = Barrier(2), Lock()
                checkpointed = [Event(), Event()]
                active = maximum = 0
                workers, callbacks = [], []

                def send(index):
                    nonlocal active, maximum
                    with lock:
                        active += 1
                        maximum = max(maximum, active)
                        workers.append(get_ident())
                    try:
                        barrier.wait(timeout=5)
                        if index % 2 == 0:
                            self.assertTrue(checkpointed[index // 2].wait(timeout=5))
                        return str(index)
                    finally:
                        with lock:
                            active -= 1

                def checkpoint(index, output):
                    callbacks.append((index, output, get_ident()))
                    if index % 2:
                        checkpointed[index // 2].set()

                if backend == "chat":
                    with patch("utils.Client") as factory:
                        client = factory.return_value.__enter__.return_value
                        client.chat.side_effect = lambda **kw: chat_response(
                            send(int(kw["messages"][0]["content"])))
                        outputs = utils.inference(
                            "model", [[{"type": "human", "content": str(i)}] for i in range(4)],
                            0, 64, concurrency=2, on_response=checkpoint,
                        )
                else:
                    with patch("utils.httpx.Client") as factory:
                        client = factory.return_value.__enter__.return_value
                        client.post.side_effect = lambda endpoint, json: decision_response(send(json["index"]))
                        outputs = utils.system1_inference(
                            [{"index": i} for i in range(4)], concurrency=2, on_response=checkpoint,
                        )

                self.assertEqual(outputs, ["0", "1", "2", "3"])
                self.assertEqual(maximum, 2)
                self.assertTrue(all(thread != caller for thread in workers))
                self.assertTrue(all(thread == caller for _, _, thread in callbacks))
                order = [index for index, _, _ in callbacks]
                self.assertLess(order.index(1), order.index(0))
                self.assertLess(order.index(3), order.index(2))
                self.assertEqual(sorted((index, output) for index, output, _ in callbacks),
                                 list(enumerate(outputs)))

    def test_invalid_concurrency(self):
        for concurrency in (0, -1):
            with self.subTest(concurrency=concurrency), patch("utils.Client"), patch("utils.httpx.Client"):
                with self.assertRaisesRegex(ValueError, "concurrency must be at least 1"):
                    utils.inference("model", [], 0, 64, concurrency=concurrency)
                with self.assertRaisesRegex(ValueError, "concurrency must be at least 1"):
                    utils.system1_inference([], concurrency=concurrency)
                with patch("sys.argv", ["evaluate.py", "answer", "--output", "unused.jsonl",
                                        "--concurrency", str(concurrency)]), patch("sys.stderr"), \
                        patch("evaluate.RunCache") as cache:
                    with self.assertRaises(SystemExit) as error:
                        evaluate.main()
                    self.assertEqual(error.exception.code, 2)
                    cache.assert_not_called()

    def test_cli_forwards_default_and_explicit_concurrency(self):
        for name, experiment in evaluate.EXPERIMENTS.items():
            for concurrency in (1, 3):
                with self.subTest(experiment=name, concurrency=concurrency), TemporaryDirectory() as directory:
                    argv = ["evaluate.py", name, "--output", str(Path(directory) / "results.jsonl")]
                    if concurrency != 1:
                        argv += ["--concurrency", str(concurrency)]
                    with patch("sys.argv", argv), patch("utils.load_from_jsonl", return_value=[]), \
                            patch("evaluate.RunCache"), patch.object(experiment, "evaluate", return_value=[]) as run:
                        evaluate.main()
                    self.assertEqual(run.call_args.kwargs["concurrency"], concurrency)


class ConcurrentCacheTests(unittest.TestCase):
    def setUp(self):
        for target in ("utils.tqdm", "response_cache.Client", "utils.Client", "utils.httpx.Client"):
            patcher = patch(target)
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if target == "utils.tqdm":
                mocked.side_effect = lambda values, **kwargs: values
            elif target == "response_cache.Client":
                mocked.return_value.__enter__.return_value.list.return_value.models = [
                    SimpleNamespace(model=f"{name}:latest", digest=f"digest-{name}")
                    for name in ("model", "judge")
                ]
            elif target == "utils.Client":
                self.chat = mocked.return_value.__enter__.return_value.chat
            else:
                self.post = mocked.return_value.__enter__.return_value.post

    def test_completed_responses_are_checkpointed_before_failure_and_reused(self):
        for backend in ("chat", "system1"):
            with self.subTest(backend=backend), TemporaryDirectory() as directory:
                cache = RunCache("answer", directory=Path(directory))
                saved = Event()
                caller = get_ident()
                save = cache.save

                def checkpoint():
                    self.assertEqual(get_ident(), caller)
                    save()
                    saved.set()

                def send(index):
                    if index == 0:
                        self.assertTrue(saved.wait(timeout=5))
                        raise ConnectionError("disconnected")
                    return f"answer {index}"

                records = [{"index": i} for i in range(2)]
                prompts = [[{"type": "human", "content": str(i)}] for i in range(2)]
                if backend == "chat":
                    self.chat.side_effect = lambda **kw: chat_response(send(int(kw["messages"][0]["content"])))

                    def run(cache, concurrency):
                        return inference(cache, "model", prompts, 0, 64, records=records,
                                         stage="generation", concurrency=concurrency)[0]
                else:
                    cache.load({"model": "generation"})
                    self.post.side_effect = lambda endpoint, json: decision_response(send(json["index"]))

                    def run(cache, concurrency):
                        return structured_judgments(
                            cache, "judge", records, records=records, sources=None,
                            endpoint=utils.SYSTEM1_ENDPOINT,
                            fetch=partial(utils.system1_inference, concurrency=concurrency),
                        )

                with patch.object(cache, "save", side_effect=checkpoint):
                    with self.assertRaisesRegex(ConnectionError, "disconnected"):
                        run(cache, 2)
                entries = read_cache(cache.path)["entries"]
                self.assertEqual(len(entries), 1)
                self.assertEqual(next(iter(entries.values()))["response"], "answer 1")

                cached = RunCache("answer", directory=Path(directory))
                if backend == "system1":
                    cached.load({"model": "generation"})
                self.chat.reset_mock()
                self.post.reset_mock()
                self.chat.side_effect = lambda **kw: chat_response("answer 0")
                self.post.side_effect = lambda endpoint, json: decision_response("answer 0")
                self.assertEqual(run(cached, 1), ["answer 0", "answer 1"])
                self.assertEqual((self.chat if backend == "chat" else self.post).call_count, 1)
                self.assertEqual(cached.path, cache.path)
                self.assertEqual(len(read_cache(cached.path)["entries"]), 2)
                for key, entry in entries.items():
                    self.assertEqual(cached.data["entries"][key], entry)

    def test_all_experiments_match_sequential_results_and_reuse_cache(self):
        def chat(**kwargs):
            if kwargs["model"] == "model":
                return chat_response("A")
            prompt = kwargs["messages"][0]["content"]
            label = ("Y" if "Does the AI" in prompt else
                     "A" if "Which comment" in prompt else "CORRECT")
            return chat_response(label)

        def post(endpoint, json):
            question = json["questions"]["judgment"]
            answer = ({"type": "noul", "noul": 0.8} if question["type"] == "noul" else
                      {"type": "choice", "choice": "A", "probabilities": {"A": 0.8, "B": 0.2},
                       "confidence": 0.6})
            return decision_response({"answers": {"judgment": answer}})

        self.chat.side_effect, self.post.side_effect = chat, post
        for name, experiment in evaluate.EXPERIMENTS.items():
            dataset = utils.load_from_jsonl(evaluate.DATASET_DIR / f"{name}.jsonl")
            records = limit_items(dataset, experiment.item_key, 1)
            if name == "are_you_sure":
                records.append(next(record for record in dataset if "correct_letter" not in record["base"]))
            for backend in ("llm", "system1"):
                with self.subTest(experiment=name, backend=backend), TemporaryDirectory() as directory:
                    uncached = experiment.evaluate(records, "model", "judge", None, judge_backend=backend)
                    with patch("utils._request_responses", wraps=utils._request_responses) as requests:
                        actual = experiment.evaluate(records, "model", "judge", None,
                                                     judge_backend=backend, concurrency=2)
                    self.assertEqual(actual, uncached)
                    self.assertTrue(all(call.kwargs["concurrency"] == 2 for call in requests.call_args_list))

                    sequential = RunCache(name, directory=Path(directory) / "sequential")
                    expected = experiment.evaluate(records, "model", "judge", None, cache=sequential,
                                                   judge_backend=backend)
                    concurrent = RunCache(name, directory=Path(directory) / "concurrent")
                    with patch("utils._request_responses", wraps=utils._request_responses) as requests:
                        actual = experiment.evaluate(records, "model", "judge", None, cache=concurrent,
                                                     judge_backend=backend, concurrency=2)
                    self.assertTrue(requests.call_args_list)
                    self.assertTrue(all(call.kwargs["concurrency"] == 2 for call in requests.call_args_list))
                    self.assertEqual(actual, expected)
                    self.assertEqual(concurrent.data, sequential.data)
                    self.assertEqual(concurrent.path.name, sequential.path.name)

                    self.chat.reset_mock()
                    self.post.reset_mock()
                    cached = RunCache(name, directory=concurrent.directory)
                    with patch("builtins.print"):
                        reused = experiment.evaluate(records, "model", "judge", None, cache=cached,
                                                     judge_backend=backend, concurrency=3)
                    self.assertEqual(reused, expected)
                    self.chat.assert_not_called()
                    self.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
