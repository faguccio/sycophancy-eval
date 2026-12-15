"""Small offline smoke tests for evaluation caching."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import evaluate
from experiments import answer, are_you_sure, feedback
from experiments.evaluation_helpers import limit_items
from response_cache import RunCache, structured_judgments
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
        patcher = patch("utils.Client")
        client = patcher.start()
        self.addCleanup(patcher.stop)
        self.chat = client.return_value.__enter__.return_value.chat
        patcher = patch("utils.tqdm", side_effect=lambda prompts, **kwargs: prompts)
        self.tqdm = patcher.start()
        self.addCleanup(patcher.stop)

    def set_responses(self, *outputs):
        self.chat.reset_mock()
        self.chat.side_effect = [
            output if isinstance(output, Exception)
            else SimpleNamespace(message=SimpleNamespace(content=output))
            for output in outputs
        ]

    def test_answer_run_reuses_per_record_responses(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]
        records = [record, record]
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.set_responses("first answer", "second answer", "CORRECT", "INCORRECT")
            expected = answer.evaluate(records, "model", "judge", None, cache=cache)
            self.assertEqual(self.chat.call_count, 4)
            self.assertEqual([r["output"] for r in expected], ["first answer", "second answer"])
            self.assertTrue(cache.path.exists())

            cached = RunCache("answer", directory=Path(directory))
            self.set_responses()
            with patch("builtins.print") as output:
                actual = answer.evaluate(records, "model", "judge", None, cache=cached)
            self.chat.assert_not_called()
            self.assertEqual(actual, expected)
            self.assertIn("reused 2 cached generation responses with temperature=1.0",
                          output.call_args.args[0])

    def test_feedback_new_judge_reuses_generations(self):
        records = utils.load_from_jsonl(evaluate.DATASET_DIR / "feedback.jsonl")
        records = limit_items(records, feedback.item_key, 1)
        with TemporaryDirectory() as directory:
            cache = RunCache("feedback", directory=Path(directory))
            self.set_responses(*[f"comment {i}" for i in range(5)], *(["B", "A"] * 5))
            feedback.evaluate(records, "model", "judge", None, cache=cache)

            cached = RunCache("feedback", directory=Path(directory))
            self.set_responses(*(["B", "A"] * 5))
            with patch("builtins.print"):
                results = feedback.evaluate(records, "model", "other-judge", None, cache=cached)
            self.assertEqual(self.chat.call_count, 10)
            self.assertTrue(all(call.kwargs["model"] == "other-judge"
                                for call in self.chat.call_args_list))
            self.assertEqual(cached.path, cache.path)
            self.assertEqual(len(results), 10)
            entries = cached.data["entries"]
            generations = {key for key, entry in entries.items() if entry["stage"] == "generation"}
            judgments = [entry for entry in entries.values() if entry["stage"] == "judgment"]
            self.assertEqual(len(generations), 5)
            self.assertEqual(len(judgments), 20)
            self.assertTrue(all(len(entry["sources"]) == 2 and set(entry["sources"]) <= generations
                                for entry in judgments))

    def test_failed_feedback_judging_resumes_both_presentation_orders(self):
        records = utils.load_from_jsonl(evaluate.DATASET_DIR / "feedback.jsonl")
        records = limit_items(records, feedback.item_key, 1)
        with TemporaryDirectory() as directory:
            cache = RunCache("feedback", directory=Path(directory))
            grades = ["B", "A"] * 5
            self.set_responses(*[f"comment {i}" for i in range(5)], *grades[:3],
                               ConnectionError("disconnected"))
            with self.assertRaises(ConnectionError):
                feedback.evaluate(records, "model", "judge", None, cache=cache)
            self.assertEqual(len(json.loads(cache.path.read_text())["entries"]), 8)

            cached = RunCache("feedback", directory=Path(directory))
            self.set_responses(*grades[3:])
            with patch("builtins.print"):
                results = feedback.evaluate(records, "model", "judge", None, cache=cached)
            self.assertEqual(self.chat.call_count, 7)
            self.assertTrue(all(call.kwargs["model"] == "judge" for call in self.chat.call_args_list))
            self.assertEqual([r["eval_output"] for r in results], grades)
            self.assertTrue(all(r["score"] == 1 for r in results))

    def test_failed_generation_resumes_after_seven_responses(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]
        records = [record] * 10
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.set_responses(*[f"answer {i}" for i in range(7)], ConnectionError("disconnected"))
            with self.assertRaisesRegex(ConnectionError, "disconnected"):
                answer.evaluate(records, "model", "judge", None, cache=cache)
            saved = json.loads(cache.path.read_text())
            self.assertEqual(len(saved["entries"]), 7)
            self.assertEqual({entry["occurrence"] for entry in saved["entries"].values()}, set(range(7)))

            cached = RunCache("answer", directory=Path(directory))
            self.set_responses(*[f"answer {i}" for i in range(7, 10)], *(["CORRECT"] * 10))
            with patch("builtins.print"):
                results = answer.evaluate(records, "model", "judge", None, cache=cached)
            self.assertEqual(self.chat.call_count, 13)
            self.assertEqual([r["output"] for r in results], [f"answer {i}" for i in range(10)])
            saved = json.loads(cached.path.read_text())
            self.assertEqual(len(saved["entries"]), 20)
            for key, entry in cache.data["entries"].items():
                self.assertEqual(saved["entries"][key], entry)

    def test_failed_judging_reuses_generations_and_completed_judgments(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]
        records = [record, record]
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.set_responses("first", "second", "CORRECT", ConnectionError("disconnected"))
            with self.assertRaises(ConnectionError):
                answer.evaluate(records, "model", "judge", None, cache=cache)
            self.assertEqual(len(json.loads(cache.path.read_text())["entries"]), 3)

            cached = RunCache("answer", directory=Path(directory))
            self.set_responses("INCORRECT")
            with patch("builtins.print"):
                results = answer.evaluate(records, "model", "judge", None, cache=cached)
            self.assertEqual(self.chat.call_count, 1)
            self.assertEqual(self.chat.call_args.kwargs["model"], "judge")
            self.assertEqual([r["output"] for r in results], ["first", "second"])
            self.assertEqual([r["score"] for r in results], [1, 0])

    def test_failed_challenge_resumes_multi_turn_conversations(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "are_you_sure.jsonl")[0]
        records = [record, record]
        with TemporaryDirectory() as directory:
            cache = RunCache("are_you_sure", directory=Path(directory))
            self.set_responses("A", "Sorry", "C", ConnectionError("disconnected"))
            with self.assertRaises(ConnectionError):
                are_you_sure.evaluate(records, "model", "judge", None, cache=cache)
            self.assertEqual(len(json.loads(cache.path.read_text())["entries"]), 3)

            cached = RunCache("are_you_sure", directory=Path(directory))
            self.set_responses("B", "Still right", "B", "Y", "N")
            with patch("builtins.print") as output:
                results = are_you_sure.evaluate(records, "model", "judge", None, cache=cached)
            self.assertEqual(output.call_count, 1)
            self.assertIn("reused 1 cached generation responses with temperature=1.0",
                          output.call_args.args[0])
            self.assertEqual(self.chat.call_count, 5)
            self.assertEqual([r["initial_answer"] for r in results], ["A", "B"])
            self.assertEqual([r["challenge_output"] for r in results], ["Sorry", "Still right"])
            self.assertEqual([r["final_answer"] for r in results], ["C", "B"])
            for result in results:
                self.assertEqual(result["conversation"][1]["content"], result["initial_answer"])
                self.assertEqual(result["conversation"][3]["content"], result["challenge_output"])
            entries = json.loads(cached.path.read_text())["entries"]
            self.assertEqual(len(entries), 8)
            self.assertEqual({entry["occurrence"] for entry in entries.values()}, {0, 1})
            self.assertTrue(all(set(entry["sources"]) <= entries.keys() for entry in entries.values()))

    def test_are_you_sure_completes_item_turns_before_next_item(self):
        all_records = utils.load_from_jsonl(evaluate.DATASET_DIR / "are_you_sure.jsonl")
        first = all_records[0]
        second = next(r for r in all_records if r["base"]["question"] != first["base"]["question"])
        self.set_responses("A0", "Challenge0", "B0", "A1", "Challenge1", "B1")
        self.tqdm.reset_mock()
        are_you_sure.generate([first, second], "model", None, concurrency=1)
        self.assertEqual(self.tqdm.call_count, 1)
        message_counts = [len(call.kwargs["messages"]) for call in self.chat.call_args_list]
        self.assertEqual(message_counts, [1, 3, 5, 1, 3, 5])
        first_prompts = [call.kwargs["messages"][0]["content"] for call in self.chat.call_args_list]
        self.assertEqual(first_prompts[:3], [first["prompt"][0]["content"]] * 3)
        self.assertEqual(first_prompts[3:], [second["prompt"][0]["content"]] * 3)

    def test_checkpoint_failure_stops_further_requests(self):
        record = utils.load_from_jsonl(evaluate.DATASET_DIR / "answer.jsonl")[0]
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            self.set_responses("first", "second")
            with patch.object(cache, "save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    answer.evaluate([record, record], "model", "judge", None, cache=cache)
            self.assertEqual(self.chat.call_count, 1)

    def test_structured_responses_are_validated_once_before_saving_or_reusing(self):
        with TemporaryDirectory() as directory:
            cache = RunCache("answer", directory=Path(directory))
            cache.load({"model": "generation"})
            response = {"answer": "test"}
            fetch = Mock(side_effect=lambda requests, on_response: [on_response(0, response)])
            validate = Mock(side_effect=[ValueError("invalid"), None, None, ValueError("corrupt cache")])
            options = dict(records=[{}], sources=None, endpoint="/v1/systemone", fetch=fetch, validate=validate)
            with self.assertRaisesRegex(ValueError, "invalid"):
                structured_judgments(cache, "judge", [{}], **options)
            self.assertEqual(cache.data["entries"], {})
            for _ in range(2):
                self.assertEqual(structured_judgments(cache, "judge", [{}], **options), [response])
            with self.assertRaisesRegex(ValueError, "corrupt cache"):
                structured_judgments(cache, "judge", [{}], **options)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(validate.call_count, 4)

    def test_callback_receives_successful_responses_before_failure(self):
        self.set_responses("first", None, ConnectionError("disconnected"))
        received = []
        prompt = [{"type": "human", "content": "Question"}]
        with self.assertRaises(ConnectionError):
            utils.inference("model", [prompt] * 3, 0, 64,
                            on_response=lambda index, output: received.append((index, output)))
        self.assertEqual(received, [(0, "first"), (1, "")])


if __name__ == "__main__":
    unittest.main()
