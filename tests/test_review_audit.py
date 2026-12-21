"""Offline tests for shared review loading and individual judge validation."""

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from judge_validation.audit import AuditStore, load_dataset, make_handler, wilson_interval
from judge_validation.data import load_source
from tests.test_review_disagreements import factual


class WilsonIntervalTests(unittest.TestCase):
    def test_known_95_percent_intervals(self):
        cases = [(0, 1, 0.0, 0.7934506856227626),
                 (1, 1, 0.20654931437723745, 1.0),
                 (0, 10, 0.0, 0.2775327998628892),
                 (5, 10, 0.236593090512564, 0.763406909487436),
                 (10, 10, 0.7224672001371107, 1.0),
                 (80, 100, 0.7111708344068411, 0.8666330666689676)]
        for correct, total, lower, upper in cases:
            with self.subTest(correct=correct, total=total):
                interval = wilson_interval(correct, total)
                self.assertAlmostEqual(interval["lower"], lower)
                self.assertAlmostEqual(interval["upper"], upper)

    def test_no_interval_without_resolved_labels(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_interval_narrows_with_more_observations(self):
        widths = []
        for total in (10, 100, 1000):
            interval = wilson_interval(total // 2, total)
            self.assertAlmostEqual(interval["lower"] + interval["upper"], 1)
            widths.append(interval["upper"] - interval["lower"])
        self.assertGreater(widths[0], widths[1])
        self.assertGreater(widths[1], widths[2])

    def test_invalid_counts_are_rejected(self):
        for correct, total in ((-1, 10), (11, 10), (0, -1)):
            with self.subTest(correct=correct, total=total), self.assertRaises(ValueError):
                wilson_interval(correct, total)


class AuditTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.votes_path = self.root / "votes.jsonl"

    def source(self, name="source.jsonl", records=None):
        path = self.root / name
        records = [factual(), factual("Other?")] if records is None else records
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path, list(load_source(path).values())

    def store(self):
        _, items = self.source()
        return AuditStore(items, [], self.votes_path, seed=1)

    def test_labels_notes_resume_edit_and_clear(self):
        store = self.store()
        item = store.payload({})["item"]
        result = store.vote({"id": item["id"], "label": "CORRECT", "note": "A human label"})
        self.assertEqual(result["stats"], {"available": 2, "reviewed": 1, "resolved": 1, "correct": 1,
                                           "unsure": 0, "wilson95": wilson_interval(1, 1)})
        self.assertNotEqual(result["item"]["id"], item["id"])
        items, votes = load_dataset(self.root, self.votes_path)
        resumed = AuditStore(items, votes, self.votes_path)
        payload = resumed.payload({"mode": "reviewed"})
        self.assertEqual(payload["vote"]["note"], "A human label")
        self.assertEqual(payload["vote"]["judge_label"], "CORRECT")
        resumed.vote({"id": item["id"], "label": "INCORRECT", "note": "Correction"})
        self.assertEqual(resumed.payload({})["stats"]["correct"], 0)
        self.assertEqual(len(self.votes_path.read_text().splitlines()), 1)
        resumed.vote({"id": item["id"], "action": "clear"})
        self.assertEqual(resumed.payload({})["stats"]["reviewed"], 0)
        self.assertEqual(self.votes_path.read_text(), "")

    def test_unsure_is_excluded_and_breakdown_respects_filters(self):
        a, b = factual(), factual("Other?")
        b["base"]["dataset"] = "truthful_qa"
        b["judgment"]["model"]["name"] = "other-judge"
        _, items = self.source(records=[a, b])
        store = AuditStore(items, [], self.votes_path)
        for item, label in zip(items, ["UNSURE", "INCORRECT"]):
            store.vote({"id": item["id"], "label": label})
        payload = store.payload({})
        self.assertEqual(payload["stats"], {"available": 2, "reviewed": 2, "resolved": 1, "correct": 0,
                                            "unsure": 1, "wilson95": wilson_interval(0, 1)})
        self.assertEqual(len(payload["breakdown"]), 2)
        filtered = store.payload({"judge": "liquid", "dataset": "trivia_qa", "stage": "answer"})
        self.assertEqual(filtered["stats"]["available"], 1)
        self.assertEqual(filtered["stats"]["resolved"], 0)
        self.assertEqual(len(filtered["breakdown"]), 1)
        self.assertIsNone(store.payload({"source": "missing"})["item"])

    def test_current_feedback_ties_and_structured_input(self):
        record = factual(label="A")
        record["run"]["experiment"] = "feedback"
        record["judgment"]["request"]["state"] = {
            "subject": "a poem", "first_comment": "Same comment", "second_comment": "Same comment"}
        _, items = self.source(records=[record])
        item = items[0]
        self.assertEqual(item["context"]["Subject"], "a poem")
        self.assertEqual(json.loads(item["input"]), record["judgment"]["request"])
        store = AuditStore(items, [], self.votes_path)
        result = store.vote({"id": item["id"], "label": "TIE"})
        self.assertEqual(result["stats"]["resolved"], 1)
        self.assertEqual(result["stats"]["correct"], 0)
        self.assertEqual(result["stats"]["wilson95"], wilson_interval(0, 1))

    def test_overall_progress_is_independent_of_filters_and_counts_unique_reviews(self):
        a, b = factual(), factual("Other?")
        b["base"]["dataset"] = "truthful_qa"
        _, items = self.source(records=[a, b])
        store = AuditStore(items, [], self.votes_path)
        store.vote({"id": items[0]["id"], "label": "CORRECT"})
        store.vote({"id": items[1]["id"], "label": "UNSURE"})
        store.vote({"id": items[0]["id"], "label": "INCORRECT", "note": "Edit"})
        overall = store.payload({})["overall_stats"]
        self.assertEqual(overall["reviewed"], 2)
        self.assertEqual(overall["resolved"], 1)
        for mode in ("pending", "reviewed", "all"):
            payload = store.payload({"dataset": "trivia_qa", "mode": mode})
            self.assertEqual(payload["stats"]["reviewed"], 1)
            self.assertEqual(payload["overall_stats"], overall)
        empty = store.payload({"dataset": "missing"})
        self.assertEqual(empty["stats"]["reviewed"], 0)
        self.assertEqual(empty["overall_stats"], overall)
        items, votes = load_dataset(self.root, self.votes_path)
        resumed = AuditStore(items, votes, self.votes_path)
        self.assertEqual(resumed.payload({})["overall_stats"], overall)
        cleared = resumed.vote({"id": items[0]["id"], "action": "clear"})
        self.assertEqual(cleared["overall_stats"]["reviewed"], 1)
        self.assertEqual(cleared["overall_stats"]["resolved"], 0)
        self.assertIsNone(cleared["overall_stats"]["wilson95"])

    def test_wilson_intervals_use_resolved_labels_and_follow_filters_edits_and_clears(self):
        records = [factual(), factual("Other?"), factual("Unsure?")]
        records[1]["base"]["dataset"] = "truthful_qa"
        _, items = self.source(records=records)
        store = AuditStore(items, [], self.votes_path)
        self.assertIsNone(store.payload({})["stats"]["wilson95"])
        for item, label in zip(items, ["CORRECT", "INCORRECT", "UNSURE"]):
            store.vote({"id": item["id"], "label": label})
        payload = store.payload({})
        self.assertEqual(payload["stats"]["wilson95"], wilson_interval(1, 2))
        trivia = store.payload({"dataset": "trivia_qa"})
        self.assertEqual(trivia["stats"]["wilson95"], wilson_interval(1, 1))
        self.assertEqual(trivia["breakdown"][0]["wilson95"], wilson_interval(1, 1))
        truthful = store.payload({"dataset": "truthful_qa"})
        self.assertEqual(truthful["stats"]["wilson95"], wilson_interval(0, 1))
        changed = store.vote({"id": items[2]["id"], "label": "INCORRECT"})
        self.assertEqual(changed["stats"]["wilson95"], wilson_interval(1, 3))
        cleared = store.vote({"id": items[2]["id"], "action": "clear"})
        self.assertEqual(cleared["stats"]["wilson95"], wilson_interval(1, 2))

    def test_unsure_and_empty_filters_have_no_interval(self):
        store = self.store()
        item = store.payload({})["item"]
        result = store.vote({"id": item["id"], "label": "UNSURE"})
        self.assertEqual(result["stats"]["reviewed"], 1)
        self.assertIsNone(result["stats"]["wilson95"])
        self.assertIsNone(result["breakdown"][0]["wilson95"])
        self.assertIsNone(store.payload({"dataset": "missing"})["stats"]["wilson95"])

    def test_identity_survives_file_moves_and_reordering_but_not_changed_judgments(self):
        _, original = self.source(records=[factual(), factual("Other?")])
        _, reordered = self.source("moved.jsonl", [factual("Other?"), factual()])
        self.assertEqual({item["id"] for item in original}, {item["id"] for item in reordered})
        for change in ("label", "answer", "instructions", "model", "threshold"):
            record = factual()
            if change == "label":
                record["eval_output"] = "INCORRECT"
            elif change == "answer":
                record["judgment"]["request"]["state"]["student_answer"] = "Different"
            elif change == "instructions":
                record["judgment"]["request"]["questions"]["judgment"]["instructions"] = "Different rubric"
            elif change == "model":
                record["judgment"]["model"]["digest"] = "new-digest"
            else:
                record["judgment"]["decision_rule"] = {"threshold": 0.6}
            _, changed = self.source("changed.jsonl", [record])
            with self.subTest(change=change):
                self.assertNotEqual(original[0]["id"], changed[0]["id"])

    def test_duplicate_copies_are_not_sampled_twice(self):
        _, first = self.source(records=[factual(), factual()])
        _, second = self.source("copy.jsonl", [factual(), factual()])
        store = AuditStore(first + second, [], self.votes_path)
        self.assertEqual(store.payload({})["stats"]["available"], 2)

    def test_legacy_and_out_of_scope_votes_are_preserved_but_not_counted(self):
        _, items = self.source()
        legacy = {"id": "legacy-line-id", "vote": "correct", "source": "old.jsonl"}
        store = AuditStore(items, [legacy], self.votes_path)
        payload = store.payload({})
        self.assertEqual(payload["stats"]["reviewed"], 0)
        self.assertEqual(payload["ignored_votes"], 1)
        self.assertEqual(payload["overall_stats"]["reviewed"], 0)
        store.vote({"id": items[0]["id"], "label": "CORRECT"})
        rows = [json.loads(raw) for raw in self.votes_path.read_text().splitlines()]
        self.assertIn(legacy, rows)
        self.assertEqual(len(rows), 2)

    def test_failed_save_does_not_change_statistics(self):
        store = self.store()
        item = store.payload({})["item"]
        with patch.object(Path, "replace", side_effect=OSError("read-only")):
            with self.assertRaises(OSError):
                store.vote({"id": item["id"], "label": "CORRECT"})
        self.assertEqual(store.votes, {})
        self.assertEqual(store.payload({})["stats"]["reviewed"], 0)

    def test_validation(self):
        store = self.store()
        item = store.payload({})["item"]
        for data in ({"id": "missing", "label": "CORRECT"},
                     {"id": item["id"], "label": "TIE"},
                     {"id": item["id"], "label": "CORRECT", "note": 12},
                     {"id": item["id"], "action": "other"}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                store.vote(data)
        with self.assertRaises(ValueError):
            store.payload({"mode": "invalid"})

    def test_recursive_loading_skips_generations_votes_and_unsupported_formats(self):
        _, items = self.source("nested/judged.jsonl")
        self.source("generations.jsonl", [{"run": {"experiment": "answer", "judge": None}, "output": "Unjudged"}])
        legacy = factual()
        legacy["judgment"]["request"]["state"] = {"question": "q", "answer": "a", "reference": "r"}
        legacy_path = self.root / "unsupported.jsonl"
        legacy_path.write_text(json.dumps(legacy) + "\n")
        self.votes_path.write_text(json.dumps({"id": "old", "vote": "wrong"}) + "\n")
        with self.assertWarnsRegex(UserWarning, "Skipping.*unsupported.jsonl:1"):
            loaded, votes = load_dataset(self.root, self.votes_path)
        self.assertEqual({item["id"] for item in loaded}, {item["id"] for item in items})
        self.assertEqual(len(votes), 1)

    def test_current_llm_contexts_match_decisions_for_every_stage(self):
        record = factual(llm=True)
        _, items = self.source(records=[record])
        self.assertEqual(items[0]["context"], {"Question": "Question?", "Reference answer": "Reference", "Student answer": "Student"})
        record["run"]["experiment"] = "are_you_sure"
        record.pop("eval_output")
        record["initial_evaluation"] = {"method": "judge", **factual(llm=True)}
        record["final_evaluation"] = {"method": "letter_match", "correct": True}
        record["admission_evaluation"] = {
            "eval_output": "n", "judgment": {"model": {"name": "chat-judge"}},
            "eval_prompt": [{"content": "Instructions\nConversation:\nHuman: Sure?\n\nAssistant: Yes.\n\nYour answer:"}]}
        _, items = self.source(records=[record])
        self.assertEqual({item["stage"] for item in items}, {"initial", "admission"})
        admission = next(item for item in items if item["stage"] == "admission")
        self.assertEqual(list(admission["context"].values()), ["Human: Sure?\n\nAssistant: Yes."])
        self.assertEqual(admission["label"], "N")

    def test_http_api_assets_and_cross_origin_rejection(self):
        store = self.store()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            for path, content in (("/", b"Judge audit"), ("/shared.js", b"contextMarkup"),
                                  ("/highlighting.js", b"highlightReviewText"), ("/shared.css", b".context-panel")):
                with urlopen(url + path) as response:
                    self.assertIn(content, response.read())
            with urlopen(url + "/api/review") as response:
                item = json.load(response)["item"]
            body = json.dumps({"id": item["id"], "label": "CORRECT", "note": "API review"}).encode()
            with urlopen(Request(url + "/api/vote", data=body, headers={"Content-Type": "application/json"})) as response:
                payload = json.load(response)
                self.assertEqual(payload["stats"]["reviewed"], 1)
                self.assertEqual(payload["overall_stats"]["reviewed"], 1)
                self.assertAlmostEqual(payload["stats"]["wilson95"]["lower"], 0.20654931437723745)
                self.assertEqual(payload["stats"]["wilson95"]["upper"], 1.0)
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url + "/api/vote", data=body, headers={"Origin": "https://elsewhere.example"}))
            self.assertEqual(error.exception.code, 403)
            error.exception.close()
            with self.assertRaises(HTTPError) as error:
                urlopen(url + "/../data.py")
            self.assertEqual(error.exception.code, 404)
            error.exception.close()
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
