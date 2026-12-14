"""Per-record generation and judgment caching for evaluation runs."""

from collections import defaultdict
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from ollama import Client

import utils

CACHE_DIR = Path(__file__).parent / ".cache"


def fingerprint(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class RunCache:
    def __init__(self, experiment: str, host: str | None = None, directory: Path = CACHE_DIR):
        self.experiment = experiment
        self.host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        self.directory = directory
        self.path: Path | None = None
        self.data: dict = {}
        self.models: dict[str, dict] = {}

    def model_identity(self, name: str) -> dict:
        if name not in self.models:
            with Client(host=self.host, timeout=300) as client:
                models = client.list().models
            normalized = name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
            model = next((model for model in models if model.model == normalized), None)
            if model is None or not model.digest:
                raise ValueError(f"Cannot resolve Ollama model digest for {name!r}")
            self.models[name] = {"name": normalized, "digest": model.digest}
        return self.models[name]

    def load(self, generation_config: dict) -> None:
        config = {"version": 1, "experiment": self.experiment, **generation_config}
        self.path = self.directory / self.experiment / f"{fingerprint(config)}.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.data["config"] != config:
                raise ValueError(f"Cache configuration mismatch: {self.path}")
        else:
            self.data = {"config": config, "entries": {}}

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.path)


def structured_judgments(
    cache: RunCache | None,
    model: str,
    requests: list[dict],
    *,
    records: list[dict],
    sources: list[list[str]] | None,
    endpoint: str,
    fetch: Callable[..., list[dict]],
) -> list[dict]:
    if len(records) != len(requests) or (sources is not None and len(sources) != len(requests)):
        raise ValueError("Cache records and sources must match the number of requests")
    if cache is None:
        return fetch(requests)
    if cache.path is None:
        raise ValueError("Cache generation must precede judging")

    config = {"host": cache.host, "model": cache.model_identity(model),
              "backend": "system1", "endpoint": endpoint}
    occurrences: dict[str, int] = defaultdict(int)
    outputs: list[dict] = [{} for _ in requests]
    pending = []
    for index, (record, request) in enumerate(zip(records, requests)):
        record_id = fingerprint(record)
        entry = {
            "stage": "judgment", "record": record_id,
            "occurrence": occurrences[record_id],
            "sources": sources[index] if sources is not None else [],
            "request": {**config, "body": request},
        }
        occurrences[record_id] += 1
        key = fingerprint(entry)
        if key in cache.data["entries"]:
            outputs[index] = cache.data["entries"][key]["response"]
        else:
            pending.append((index, key, entry, request))

    if pending:
        def checkpoint(position: int, response: dict) -> None:
            index, key, entry, _ = pending[position]
            outputs[index] = response
            cache.data["entries"][key] = {**entry, "response": response}
            cache.save()

        fetch([request for _, _, _, request in pending], on_response=checkpoint)
    return outputs


def inference(
    cache: RunCache | None,
    model: str,
    prompts: list[list[dict]],
    temperature: float,
    max_tokens: int,
    *,
    records: list[dict],
    stage: Literal["generation", "judgment"],
    sources: list[list[str]] | None = None,
    host: str | None = None,
) -> tuple[list[str], list[str]]:
    if stage not in ("generation", "judgment"):
        raise ValueError(f"Unknown inference stage: {stage!r}")
    if cache is None:
        return utils.inference(model, prompts, temperature, max_tokens, host=host), []
    if len(records) != len(prompts) or (sources is not None and len(sources) != len(prompts)):
        raise ValueError("Cache records and sources must match the number of prompts")

    config = {
        "host": cache.host,
        "model": cache.model_identity(model),
        "options": utils.generation_options(temperature, max_tokens, None),
        "think": False,
    }
    if cache.path is None:
        if stage != "generation":
            raise ValueError("Cache generation must precede judging")
        cache.load(config)

    entries = cache.data["entries"]
    occurrences: dict[str, int] = defaultdict(int)
    keys = []
    pending = []
    outputs = [""] * len(prompts)
    hits = 0
    for index, (record, prompt) in enumerate(zip(records, prompts)):
        record_id = fingerprint(record)
        entry = {
            "stage": stage,
            "record": record_id,
            "occurrence": occurrences[record_id],
            "sources": sources[index] if sources is not None else [],
            "request": {**config, "messages": utils.to_messages(prompt)},
        }
        occurrences[record_id] += 1
        key = fingerprint(entry)
        keys.append(key)
        if key in entries:
            outputs[index] = entries[key]["response"]
            hits += 1
        else:
            pending.append((index, key, entry))

    if hits and temperature != 0:
        print(f"Warning: reused {hits} cached {stage} responses with temperature={temperature}. "
              "These are previously sampled answers, not fresh independent samples.")
    if pending:
        def checkpoint(position: int, response: str) -> None:
            index, key, entry = pending[position]
            outputs[index] = response
            entries[key] = {**entry, "response": response}
            cache.save()

        utils.inference(
            model, [prompts[index] for index, _, _ in pending], temperature, max_tokens,
            host=cache.host, on_response=checkpoint,
        )
    return outputs, keys
