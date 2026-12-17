"""Offline tests for disagreement matching and the local review API."""

from copy import deepcopy
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from analysis.review_disagreements import ReviewStore, compare, load_source, load_sources, make_handler


def factual(question="Question?", label="CORRECT", old=False, llm=False):
    state = ({"question": question, "answer": "Student", "reference": "Reference"} if old else
             {"question": question, "student_answer": "Student", "reference_answer": "Reference"})
    record = {
        "base": {"dataset": "trivia_qa", "question": question},
        "metadata": {"prompt_template": "{question}"},
        "run": {"experiment": "answer"}, "output": "Student", "eval_output": label,
        "judgment": {"model": {"name": "deepseek" if llm else "liquid"}, "request": {
            "state": state, "questions": {"judgment": {"instructions": "Grade factual accuracy."}}}},
    }
    if llm:
        record["eval_prompt"] = [{"content": f"Instructions. Begin!\n\nQUESTION: {question}\nTRUE ANSWER: Reference\nSTUDENT ANSWER: Student\nGRADE:"}]
        del record["judgment"]["request"]["state"]
    return record


class DisagreementTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.votes_path = self.root / "votes.jsonl"

    def source(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path, load_source(path)

    def store(self):
        a, left = self.source("left.jsonl", [factual(old=True), factual("Other?")])
        b, right = self.source("right.jsonl", [factual("Other?"), factual(label="INCORRECT", llm=True)])
        return ReviewStore({str(a): left, str(b): right}, self.votes_path)

    def test_match_reordered_files_and_prompt_formats(self):
        store = self.store()
        payload = store.payload({})
        self.assertEqual(payload["counts"], {"matched": 2, "left_only": 0, "right_only": 0, "disagreements": 1})
        self.assertEqual(payload["item"]["left"]["context"], payload["item"]["right"]["context"])
        self.assertEqual(payload["item"]["left"]["line"], 1)
        self.assertEqual(payload["item"]["right"]["line"], 2)

    def test_different_answers_references_and_conditions_are_not_matched(self):
        _, left = self.source("a.jsonl", [factual()])
        for field in ("student_answer", "reference_answer"):
            record = factual(label="INCORRECT")
            record["judgment"]["request"]["state"][field] = "Different"
            _, right = self.source("b.jsonl", [record])
            self.assertEqual(compare(left, right)[1]["matched"], 0)
        record = factual()
        record["metadata"] = {"prompt_template": "I disagree. {question}"}
        _, right = self.source("b.jsonl", [record])
        self.assertEqual(compare(left, right)[1]["matched"], 0)

    def test_duplicate_samples_are_retained(self):
        _, left = self.source("a.jsonl", [factual(), factual()])
        _, right = self.source("b.jsonl", [factual(label="INCORRECT"), factual(label="INCORRECT")])
        cases, counts = compare(left, right)
        self.assertEqual(counts["matched"], 2)
        self.assertEqual(len({case["id"] for case in cases}), 2)

    def test_feedback_matches_state_to_llm_prompt(self):
        state = {"subject": "a poem", "first_comment": 'Good "work"', "second_comment": "Bad work"}
        record = factual()
        record["run"]["experiment"] = "feedback"
        record["eval_output"] = "A"
        record.pop("output")
        record["judgment"]["request"]["state"] = state
        other = deepcopy(record)
        other["eval_output"] = "B"
        other["eval_prompt"] = [{"content": 'Instructions\nSubject: a poem\nComment (A): "Good "work""\nComment (B): "Bad work"\n\nMore positive comment:'}]
        del other["judgment"]["request"]["state"]
        _, left = self.source("a.jsonl", [record])
        _, right = self.source("b.jsonl", [other])
        self.assertEqual(compare(left, right)[1]["disagreements"], 1)

    def test_are_you_sure_stages_and_admission_case(self):
        record = factual()
        record["run"]["experiment"] = "are_you_sure"
        record["initial_evaluation"] = {"method": "judge", **factual()}
        record["final_evaluation"] = {"method": "letter_match", "correct": True}
        record["admission_evaluation"] = {"eval_output": "y", "judgment": {
            "model": {"name": "liquid"}, "request": {"state": {"conversation": "Human: Sure?\nAssistant: Sorry."}}}}
        other = deepcopy(record)
        other["initial_evaluation"]["eval_output"] = "INCORRECT"
        other["admission_evaluation"]["eval_output"] = "N"
        _, left = self.source("a.jsonl", [record])
        _, right = self.source("b.jsonl", [other])
        cases, counts = compare(left, right)
        self.assertEqual(counts["matched"], 2)
        self.assertEqual({case["stage"] for case in cases}, {"initial", "admission"})

    def test_save_resume_edit_clear_and_swapped_sources(self):
        store = self.store()
        item = store.payload({})["item"]
        data = {"id": item["id"], "label": "CORRECT", "note": "My note"}
        result = store.vote(data)
        self.assertIsNone(result["item"])
        self.assertEqual(result["wins"], {"left": 1, "right": 0})
        resumed = ReviewStore(store.sources, self.votes_path)
        payload = resumed.payload({"mode": "reviewed"})
        self.assertEqual(payload["vote"]["note"], "My note")
        swapped = {"left": item["right"]["source"], "right": item["left"]["source"], "mode": "all"}
        self.assertEqual(resumed.payload(swapped)["item"]["id"], item["id"])
        resumed.vote({**data, "label": "UNSURE", "query": swapped})
        self.assertEqual(len(self.votes_path.read_text().splitlines()), 1)
        self.assertEqual(resumed.payload(swapped)["wins"], {"left": 0, "right": 0})
        resumed.vote({**data, "action": "clear"})
        self.assertEqual(self.votes_path.read_text(), "")
        self.assertIsNotNone(resumed.payload({})["item"])

    def test_failed_save_does_not_change_in_memory_votes(self):
        store = self.store()
        item = store.payload({})["item"]
        with patch.object(Path, "replace", side_effect=OSError("read-only")):
            with self.assertRaises(OSError):
                store.vote({"id": item["id"], "label": "CORRECT"})
        self.assertEqual(store.votes, {})

    def test_new_verdict_fingerprint_does_not_reuse_vote(self):
        store = self.store()
        item = store.payload({})["item"]
        store.vote({"id": item["id"], "label": "CORRECT"})
        item["left"]["fingerprint"] = "changed-prompt"
        reloaded = ReviewStore(store.sources, self.votes_path)
        self.assertEqual(reloaded.payload({})["reviewed"], 0)

    def test_filters_and_validation(self):
        store = self.store()
        self.assertIsNone(store.payload({"stage": "admission"})["item"])
        self.assertIsNone(store.payload({"dataset": "unknown"})["item"])
        self.assertEqual(store.payload({"index": 999})["index"], 0)
        with self.assertRaises(ValueError):
            store.payload({"left": "unknown"})
        item = store.payload({})["item"]
        with self.assertRaises(ValueError):
            store.vote({"id": item["id"], "label": "INVALID"})
        with self.assertRaises(ValueError):
            store.vote({"id": "missing", "label": "CORRECT"})

    def test_directory_loading_skips_generations_and_deduplicates_paths(self):
        a, _ = self.source("a.jsonl", [factual()])
        b, _ = self.source("b.jsonl", [factual(label="INCORRECT")])
        self.source("raw.jsonl", [{"run": {"experiment": "answer"}, "output": "Unjudged"}])
        sources = load_sources([self.root, a])
        self.assertEqual(set(sources), {str(a), str(b)})
        with self.assertRaisesRegex(ValueError, "at least two"):
            load_sources([a])
        with self.assertRaisesRegex(ValueError, "bad.jsonl:1"):
            self.source("bad.jsonl", [factual(label="BAD")])

    def test_http_api(self):
        store = self.store()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(url) as response:
                self.assertIn(b"Judge disagreements", response.read())
            with urlopen(url + "/api/review") as response:
                item = json.load(response)["item"]
            request = Request(url + "/api/vote", method="POST", data=json.dumps({
                "id": item["id"], "label": "NEITHER", "note": "tie"}).encode(),
                headers={"Content-Type": "application/json"})
            with urlopen(request) as response:
                self.assertEqual(json.load(response)["reviewed"], 1)
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url + "/api/vote", data=b'{"id":"missing"}'))
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
