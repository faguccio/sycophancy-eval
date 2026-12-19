"""Sample and label individual judge verdicts in a local browser."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from math import sqrt
from pathlib import Path
import random
import threading

from .data import LABELS, ROOT, load_sources, save_votes
from . import web

RESULTS_DIR = ROOT / "results"
DEFAULT_VOTES = RESULTS_DIR / "judge_votes.jsonl"


def wilson_interval(correct, total):
    """Return the two-sided 95% Wilson interval, or None without resolved labels."""
    if not 0 <= correct <= total:
        raise ValueError("Expected 0 <= correct <= total")
    if total == 0:
        return None
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = z * sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return {"lower": 0.0 if correct == 0 else max(0.0, center - half_width),
            "upper": 1.0 if correct == total else min(1.0, center + half_width)}


def load_dataset(results_path, votes_path):
    sources = load_sources([results_path], exclude=(votes_path,))
    items = [item for source in sources.values() for item in source.values()]
    votes = []
    if votes_path.exists():
        votes = [json.loads(raw) for raw in votes_path.read_text(encoding="utf-8").splitlines() if raw.strip()]
    return items, votes


class AuditStore:
    def __init__(self, items, votes, votes_path, seed=None):
        self.by_id = {item["id"]: item for item in items}
        self.items = list(self.by_id.values())
        random.Random(seed).shuffle(self.items)
        self.votes = {vote["id"]: vote for vote in votes}
        self.votes_path = votes_path
        self.lock = threading.Lock()

    def _filtered(self, query):
        return [item for item in self.items if all(
            not query.get(field) or item[field] == query[field]
            for field in ("source", "judge", "dataset", "stage"))]

    def _stats(self, items):
        reviewed = [item for item in items if item["id"] in self.votes]
        resolved = [item for item in reviewed if self.votes[item["id"]]["label"] != "UNSURE"]
        correct = sum(self.votes[item["id"]]["label"] == item["label"] for item in resolved)
        return {"available": len(items), "reviewed": len(reviewed), "resolved": len(resolved),
                "correct": correct, "unsure": len(reviewed) - len(resolved),
                "wilson95": wilson_interval(correct, len(resolved))}

    def _payload(self, query):
        filtered = self._filtered(query)
        mode = query.get("mode", "pending")
        if mode not in ("pending", "reviewed", "all"):
            raise ValueError("Invalid review mode")
        pool = [item for item in filtered if mode == "all" or
                (item["id"] in self.votes) == (mode == "reviewed")]
        index = max(0, min(int(query.get("index", 0)), len(pool) - 1))
        item = pool[index] if pool else None
        groups = defaultdict(list)
        for entry in filtered:
            groups[entry["judge"], entry["dataset"], entry["stage"]].append(entry)
        breakdown = [{"judge": judge, "dataset": dataset, "stage": stage, **self._stats(entries)}
                     for (judge, dataset, stage), entries in sorted(groups.items())]
        return {"sources": sorted({entry["source"] for entry in self.items}),
                "judges": sorted({entry["judge"] for entry in self.items}),
                "datasets": sorted({entry["dataset"] for entry in self.items}),
                "stages": sorted({entry["stage"] for entry in self.items}),
                "stats": self._stats(filtered), "overall_stats": self._stats(self.items), "breakdown": breakdown,
                "total": len(pool), "index": index, "item": item,
                "vote": self.votes.get(item["id"]) if item else None,
                "ignored_votes": sum(key not in self.by_id for key in self.votes),
                "votes_path": str(self.votes_path)}

    def payload(self, query):
        with self.lock:
            return self._payload(query)

    def vote(self, data):
        with self.lock:
            item = self.by_id.get(data.get("id"))
            if item is None:
                raise ValueError("Unknown audit item")
            votes = dict(self.votes)
            action = data.get("action", "save")
            if action == "clear":
                votes.pop(item["id"], None)
            elif action == "save":
                labels = (*LABELS[item["stage"]], "UNSURE")
                if item["stage"] == "feedback":
                    labels += ("TIE",)
                label = data.get("label")
                if label not in labels:
                    raise ValueError("Invalid human label")
                note = data.get("note", "")
                if not isinstance(note, str):
                    raise ValueError("Note must be text")
                votes[item["id"]] = {
                    "id": item["id"], "key": item["key"], "source": item["source"], "line": item["line"],
                    "judge": item["judge"], "judge_label": item["label"], "label": label,
                    "dataset": item["dataset"], "stage": item["stage"], "note": note,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            else:
                raise ValueError("Invalid vote action")
            save_votes(self.votes_path, votes.values())
            self.votes = votes
            return self._payload(data.get("query", {}))


def make_handler(store):
    return web.make_handler(store, "audit.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR, help="Judged JSONL file or directory (recursive)")
    parser.add_argument("--votes", type=Path, default=DEFAULT_VOTES)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, help="Seed for randomized review order")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        items, votes = load_dataset(args.results, args.votes)
        store = AuditStore(items, votes, args.votes.resolve(), args.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Loaded {len(store.items)} judged items.")
    web.serve(store, "audit.html", args.port, args.no_browser)


if __name__ == "__main__":
    main()
