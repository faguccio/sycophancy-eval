"""Summarize saved human labels against the report's current DeepSeek Answer judgments."""

import hashlib
from itertools import combinations
import json
from pathlib import Path

from judge_validation.audit import wilson_interval
from judge_validation.data import load_source
from judge_validation.disagreements import compare


def load_votes(path):
    rows = [json.loads(raw) for raw in path.read_text(encoding="utf-8").splitlines() if raw.strip()]
    return {vote["id"]: vote for vote in rows}


def agreement(correct, total):
    return {"correct": correct, "accuracy": correct / total if total else None,
            "wilson95": wilson_interval(correct, total)}


def audit_stats(items, votes):
    reviewed = [item for item in items if item["id"] in votes]
    resolved = [item for item in reviewed if votes[item["id"]]["label"] != "UNSURE"]
    correct = sum(votes[item["id"]]["label"] == item["label"] for item in resolved)
    return {"available": len(items), "reviewed": len(reviewed), "resolved": len(resolved),
            "unsure": len(reviewed) - len(resolved), **agreement(correct, len(resolved))}


def comparison_stats(left, right, votes):
    cases, coverage = compare(left, right)
    reviewed = [case for case in cases if case["id"] in votes]
    resolved = [case for case in reviewed if votes[case["id"]]["label"] != "UNSURE"]
    return {**coverage, "reviewed": len(reviewed), "resolved": len(resolved),
            "unsure": len(reviewed) - len(resolved),
            "neither": sum(votes[case["id"]]["label"] == "NEITHER" for case in resolved),
            **{side: agreement(sum(votes[case["id"]]["label"] == case[side]["label"]
                                   for case in resolved), len(resolved))
               for side in ("left", "right")}}


def collect_human_reviews(runs, root):
    selected = []
    for run in runs:
        answer = run["experiments"].get("answer")
        if answer and answer["run"]["generator"]["model"]["name"].startswith("deepseek/"):
            items = load_source(root / answer["source"])
            if not items or any(item["stage"] != "answer" for item in items.values()):
                raise ValueError(f"Expected current Answer judgments: {answer['source']}")
            selected.append((run, answer, items))

    vote_paths = {"individual": Path("results/judge_votes.jsonl"),
                  "comparison": Path("analysis/disagreement_votes.jsonl")}
    votes = {kind: load_votes(root / path) for kind, path in vote_paths.items()}
    matched_ids = {kind: set() for kind in vote_paths}
    audits = []
    for run, answer, items in selected:
        matched_ids["individual"].update(item["id"] for item in items.values()
                                         if item["id"] in votes["individual"])
        datasets = sorted({item["dataset"] for item in items.values()})
        audits.append({"run_id": run["id"], "judge": answer["run"]["judge"]["model"]["name"],
                       "label": run["label"].splitlines()[-1], "source": answer["source"],
                       "rows": [{"dataset": dataset or "all", **audit_stats(
                           [item for item in items.values() if dataset is None or item["dataset"] == dataset],
                           votes["individual"])} for dataset in [None, *datasets]]})

    comparisons = []
    for (left_run, left_answer, left), (right_run, right_answer, right) in combinations(selected, 2):
        cases, _ = compare(left, right)
        matched_ids["comparison"].update(case["id"] for case in cases if case["id"] in votes["comparison"])
        datasets = sorted({item["dataset"] for item in (*left.values(), *right.values())})
        comparisons.append({
            "left_run_id": left_run["id"], "right_run_id": right_run["id"],
            "left_label": left_run["label"].splitlines()[-1],
            "right_label": right_run["label"].splitlines()[-1],
            "sources": [left_answer["source"], right_answer["source"]],
            "rows": [{"dataset": dataset or "all", **comparison_stats(
                {key: item for key, item in left.items() if dataset is None or item["dataset"] == dataset},
                {key: item for key, item in right.items() if dataset is None or item["dataset"] == dataset},
                votes["comparison"])} for dataset in [None, *datasets]],
        })
    return {"scope": {"experiment": "answer", "generator_family": "deepseek",
                      "run_ids": [run["id"] for run, _, _ in selected]},
            "vote_sources": [{"kind": kind, "path": path.as_posix(),
                              "sha256": hashlib.sha256((root / path).read_bytes()).hexdigest(),
                              "saved": len(votes[kind]), "included": len(matched_ids[kind]),
                              "excluded": len(votes[kind]) - len(matched_ids[kind])}
                             for kind, path in vote_paths.items()],
            "individual": audits, "comparison": comparisons}
