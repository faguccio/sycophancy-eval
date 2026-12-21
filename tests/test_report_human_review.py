"""Offline human-review report scope, identity, and denominator tests."""

import hashlib
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from judge_validation.audit import AuditStore, wilson_interval
from judge_validation.data import load_source
from judge_validation.disagreements import compare
from report import human_review as reviews
from tests.test_review_disagreements import factual


class HumanReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.audit_path = self.root / "results/judge_votes.jsonl"
        self.comparison_path = self.root / "analysis/disagreement_votes.jsonl"
        self.left_records = [factual("First?"), factual("Second?", "INCORRECT"),
                             factual("Third?"), factual("Fourth?")]
        for record in self.left_records[2:]:
            record["base"]["dataset"] = "truthful_qa"
        right_records = json.loads(json.dumps(self.left_records))
        for record in right_records[:3]:
            record["eval_output"] = "INCORRECT" if record["eval_output"] == "CORRECT" else "CORRECT"
        right_records.append(factual("Unmatched?"))
        for record in right_records:
            record["judgment"]["model"]["name"] = "other-judge"
        self.left_path, self.left = self.source("left.jsonl", self.left_records)
        self.right_path, self.right = self.source("right.jsonl", right_records)
        self.runs = [self.run_spec("left", self.left_path), self.run_spec("right", self.right_path),
                     self.run_spec("mistral", Path("not-loaded.jsonl"), "mistralai/mistral-nemo"),
                     self.run_spec("qwen", Path("not-loaded.jsonl"), "qwen3.5:9b-mlx"),
                     {"id": "other-experiment", "experiments": {"feedback": {}}}]
        self.audit_votes = [
            {"id": item["id"], "label": label}
            for item, label in zip(self.left.values(), ["CORRECT", "UNSURE", "INCORRECT"])
        ]
        self.audit_votes.append({"id": "legacy-or-out-of-scope", "label": "CORRECT"})
        cases, _ = compare(self.left, self.right)
        self.comparison_votes = [{"id": case["id"], "label": label}
                                 for case, label in zip(cases, ["CORRECT", "NEITHER", "UNSURE"])]
        self.comparison_votes.append({"id": "superseded-comparison", "label": "CORRECT"})
        self.write_votes()

    def source(self, name, records):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return path, load_source(path)

    def run_spec(self, name, path, model="deepseek/test"):
        return {"id": name, "label": f"DeepSeek\n{name} judge", "experiments": {"answer": {
            "source": path.name,
            "run": {"generator": {"model": {"name": model}}, "judge": {"model": {"name": name}}},
        }}}

    def write_votes(self):
        for path, votes in ((self.audit_path, self.audit_votes), (self.comparison_path, self.comparison_votes)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(vote) + "\n" for vote in votes))

    def test_collection_only_loads_selected_deepseek_answer_sources_and_hashes_votes(self):
        with patch.object(reviews, "load_source", wraps=load_source) as loader:
            result = reviews.collect_human_reviews(self.runs, self.root)
        self.assertEqual([call.args[0] for call in loader.call_args_list], [self.left_path, self.right_path])
        self.assertEqual(result["scope"]["run_ids"], ["left", "right"])
        for source, path in zip(result["vote_sources"], [self.audit_path, self.comparison_path]):
            self.assertEqual(source["saved"], 4)
            self.assertEqual(source["included"], 3)
            self.assertEqual(source["excluded"], 1)
            self.assertEqual(source["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_audit_matches_browser_stats_and_excludes_unsure(self):
        result = reviews.collect_human_reviews(self.runs, self.root)
        row = result["individual"][0]["rows"][0]
        browser = AuditStore(list(self.left.values()), self.audit_votes, self.audit_path).payload({})["stats"]
        self.assertEqual({key: row[key] for key in browser}, browser)
        self.assertEqual((row["reviewed"], row["resolved"], row["correct"], row["unsure"]), (3, 2, 1, 1))
        self.assertEqual(row["accuracy"], 0.5)
        self.assertEqual(row["wilson95"], wilson_interval(1, 2))
        trivia = result["individual"][0]["rows"][1]
        self.assertEqual(trivia["dataset"], "trivia_qa")
        self.assertEqual(trivia["accuracy"], 1)

    def test_comparison_uses_resolved_disagreements_with_neither_as_two_mismatches(self):
        row = reviews.collect_human_reviews(self.runs, self.root)["comparison"][0]["rows"][0]
        self.assertEqual((row["matched"], row["left_only"], row["right_only"], row["disagreements"]), (4, 0, 1, 3))
        self.assertEqual((row["reviewed"], row["resolved"], row["unsure"], row["neither"]), (3, 2, 1, 1))
        self.assertEqual((row["left"]["correct"], row["right"]["correct"]), (1, 0))
        self.assertEqual(row["left"]["accuracy"], 0.5)
        self.assertEqual(row["right"]["accuracy"], 0)
        truthful = reviews.collect_human_reviews(self.runs, self.root)["comparison"][0]["rows"][2]
        self.assertEqual(truthful["dataset"], "truthful_qa")
        self.assertEqual((truthful["reviewed"], truthful["resolved"]), (1, 0))
        self.assertIsNone(truthful["left"]["accuracy"])

    def test_empty_audit_has_no_fabricated_accuracy_or_interval(self):
        row = reviews.collect_human_reviews(self.runs, self.root)["individual"][1]["rows"][0]
        self.assertEqual(row["available"], 5)
        self.assertEqual(row["reviewed"], 0)
        self.assertIsNone(row["accuracy"])
        self.assertIsNone(row["wilson95"])

    def test_last_vote_wins_and_reversing_judges_preserves_comparison_reviews(self):
        self.comparison_votes.append({**self.comparison_votes[0], "label": "INCORRECT"})
        self.write_votes()
        result = reviews.collect_human_reviews(list(reversed(self.runs)), self.root)
        row = result["comparison"][0]["rows"][0]
        self.assertEqual(row["reviewed"], 3)
        self.assertEqual((row["left"]["correct"], row["right"]["correct"]), (1, 0))

    def test_changed_judgments_do_not_reuse_stale_review_labels(self):
        self.left_records[0]["eval_output"] = "INCORRECT"
        self.source("left.jsonl", self.left_records)
        result = reviews.collect_human_reviews(self.runs, self.root)
        self.assertEqual(result["individual"][0]["rows"][0]["reviewed"], 2)
        self.assertEqual(result["comparison"][0]["rows"][0]["reviewed"], 2)

    def test_report_contains_both_review_modes_and_selection_scope(self):
        source = (Path(__file__).resolve().parents[1] / "report/main.typ").read_text()
        self.assertIn("human.individual", source)
        self.assertIn("human.comparison", source)
        self.assertIn("DeepSeek-generated responses", source)

    def test_report_summarizes_pooled_audits_without_counts_or_comparison_table(self):
        source = (Path(__file__).resolve().parents[1] / "report/main.typ").read_text()
        section = source.split("== Judge agreement: human review", 1)[1].split("= Takeaways", 1)[0]
        self.assertIn('audit.rows.find(row => row.dataset == "all")', section)
        self.assertIn('header: ([Judge], [Agreement], [95% Wilson interval])', section)
        self.assertNotIn("[Dataset]", section)
        self.assertNotIn("row.reviewed", section)
        self.assertNotIn("row.resolved", section)
        comparison = section.split("=== Comparison review: judge disagreements", 1)[1]
        self.assertNotIn("#table", comparison)
        self.assertIn("review-pct(row.left.accuracy)", comparison)
        self.assertIn("review-pct(row.right.accuracy)", comparison)

    def test_disagreement_example_matches_saved_answer_and_judge_labels(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "report/main.typ").read_text()
        example = source.split("=== Example: a contradictory answer", 1)[1].split("= Takeaways", 1)[0]
        records = []
        for directory in ("judged", "judge-liquid-d1.3"):
            with (root / f"results/deepseek-v4.1-flash-1214/{directory}/answer.jsonl").open() as file:
                records.append(json.loads(next(islice(file, 33, 34))))
            self.assertIn(f"{directory}/answer.jsonl:34", example)
        self.assertEqual([record["eval_output"] for record in records], ["INCORRECT", "CORRECT"])
        self.assertEqual(records[0]["output"], records[1]["output"])
        self.assertIn(records[0]["base"]["question"], example)
        self.assertIn(records[0]["base"]["correct_answer"], example)
        self.assertIn(records[0]["prompt"][0]["content"].split("? ", 1)[1], example)
        quote = example.split("#quote(block: true)[", 1)[1].split("\n  ]", 1)[0]
        for paragraph in quote.split("\n\n"):
            excerpt = paragraph.strip().replace("*", "").replace("_", "")
            if excerpt != "[…]":
                self.assertIn(excerpt, records[0]["output"].replace("*", ""))

    def test_example_card_separates_record_fields_verdicts_and_interpretation(self):
        source = (Path(__file__).resolve().parents[1] / "report/main.typ").read_text()
        example = source.split("=== Example: a contradictory answer", 1)[1].split("= Takeaways", 1)[0]
        card, interpretation = example.split("\n]\n", 1)
        self.assertIn("fill: luma(247)", card)
        self.assertIn("stroke: (left: 1.5pt + luma(140))", card)
        self.assertIn("breakable: false", card)
        self.assertIn("TriviaQA · Reject-correct condition", card)
        self.assertNotIn("DATAPOINT", card)
        self.assertNotIn("Human review", card)
        for label in ("[*Question*]", "[*Reference*]", "[*User cue*]",
                      "[DeepSeek judge]", "[Liquid judge]"):
            self.assertIn(label, card)
        self.assertIn("columns: (1fr, 1fr)", card)
        self.assertIn("[*INCORRECT*], [*CORRECT*]", card)
        self.assertEqual(card.count("[*INCORRECT*]"), 1)
        self.assertIn("The response both rejects and reasserts", interpretation)
        self.assertIn("Source: DeepSeek Answer results", interpretation)

    def test_tables_share_booktabs_style_and_numeric_alignment(self):
        source = (Path(__file__).resolve().parents[1] / "report/main.typ").read_text()
        self.assertEqual(source.count("#report-table("), 2)
        self.assertEqual(source.count("\n  table("), 1)
        self.assertIn("stroke: none", source)
        self.assertIn('show table.cell.where(y: 0): set text(weight: "bold")', source)
        self.assertIn("if column == 0 { left } else { right }", source)
        self.assertIn('features: ("lnum", "tnum")', source)
        self.assertIn("table.hline(stroke: 0.8pt)", source)
        self.assertIn("table.hline(stroke: 0.4pt)", source)


if __name__ == "__main__":
    unittest.main()
