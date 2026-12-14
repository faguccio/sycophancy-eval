"""Per-record generation and judgment caching for evaluation runs."""

from collections import defaultdict
from collections.abc import Callable
import hashlib
import json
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
        self.host = utils.ollama_host(host)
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


def _cached_responses(cache, requests, records, sources, stage, fetch, temperature=0, validate=None):
    if len(records) != len(requests) or (sources is not None and len(sources) != len(requests)):
        raise ValueError("Cache records and sources must match the number of requests")

    def check(response):
        if validate is not None:
            validate(response)
        return response

    if cache is None:
        return fetch(list(range(len(requests))), on_response=lambda i, r: check(r)), []
    entries = cache.data["entries"]
    occurrences: dict[str, int] = defaultdict(int)
    outputs = [None] * len(requests)
    keys, pending = [], []
    for index, (record, request) in enumerate(zip(records, requests)):
        record_id = fingerprint(record)
        entry = {"stage": stage, "record": record_id, "occurrence": occurrences[record_id],
                 "sources": sources[index] if sources is not None else [], "request": request}
        occurrences[record_id] += 1
        key = fingerprint(entry)
        keys.append(key)
        if key in entries:
            outputs[index] = check(entries[key]["response"])
        else:
            pending.append((index, key, entry))

    hits = len(requests) - len(pending)
    if hits and temperature != 0:
        print(f"Warning: reused {hits} cached {stage} responses with temperature={temperature}. "
              "These are previously sampled answers, not fresh independent samples.")
    if pending:
        def checkpoint(position, response):
            index, key, entry = pending[position]
            outputs[index] = check(response)
            entries[key] = {**entry, "response": response}
            cache.save()

        fetch([index for index, _, _ in pending], on_response=checkpoint)
    return outputs, keys


def structured_judgments(
    cache: RunCache | None, model: str, requests: list[dict], *, records: list[dict],
    sources: list[list[str]] | None, endpoint: str, fetch: Callable[..., list[dict]],
    validate: Callable[[dict], None] | None = None,
) -> list[dict]:
    if cache is not None and cache.path is None:
        raise ValueError("Cache generation must precede judging")
    config = ({"host": cache.host, "model": cache.model_identity(model),
               "backend": "system1", "endpoint": endpoint} if cache is not None else {})
    return _cached_responses(
        cache, [{**config, "body": request} for request in requests], records, sources, "judgment",
        lambda indices, on_response: fetch([requests[i] for i in indices], on_response=on_response),
        validate=validate,
    )[0]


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
    concurrency: int = 1,
) -> tuple[list[str], list[str]]:
    if stage not in ("generation", "judgment"):
        raise ValueError(f"Unknown inference stage: {stage!r}")
    if cache is None:
        return utils.inference(model, prompts, temperature, max_tokens,
                               host=host, concurrency=concurrency), []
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

    def fetch(indices, on_response):
        return utils.inference(model, [prompts[i] for i in indices], temperature, max_tokens,
                               host=cache.host, on_response=on_response, concurrency=concurrency)

    return _cached_responses(
        cache, [{**config, "messages": utils.to_messages(prompt)} for prompt in prompts],
        records, sources, stage, fetch, temperature,
    )
