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
    def __init__(self, experiment: str, host: str | None = None, directory: Path = CACHE_DIR,
                 *, provider: str = "ollama"):
        self.experiment = experiment
        self.provider = provider
        self.host = utils.provider_host(provider, host)
        self.directory = directory
        self.path: Path | None = None
        self.data: dict = {}
        self.models: dict[str | tuple[str, str, str], dict] = {}

    def model_identity(self, name: str, *, provider: str | None = None,
                       host: str | None = None) -> dict:
        provider = provider or self.provider
        host = utils.provider_host(provider, host or (self.host if provider == self.provider else None))
        if provider == "openrouter":
            return {"name": name, "digest": None}
        key = name if (provider, host) == (self.provider, self.host) else (provider, host, name)
        if key not in self.models:
            with Client(host=host, timeout=300) as client:
                models = client.list().models
            normalized = name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"
            model = next((model for model in models if model.model == normalized), None)
            if model is None or not model.digest:
                raise ValueError(f"Cannot resolve Ollama model digest for {name!r}")
            self.models[key] = {"name": normalized, "digest": model.digest}
        return self.models[key]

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


def _cached_responses(cache, requests, records, sources, stage, fetch,
                      temperature=0, validate=None, occurrences=None, reused_hits=None):
    if (len(records) != len(requests)
            or (sources is not None and len(sources) != len(requests))
            or (occurrences is not None and len(occurrences) != len(requests))):
        raise ValueError("Cache records, sources, and occurrences must match the number of requests")

    def check(response):
        if validate is not None:
            validate(response)
        return response

    if cache is None:
        return fetch(list(range(len(requests))), on_response=lambda i, r: check(r)), []
    entries = cache.data["entries"]
    seen: dict[str, int] = defaultdict(int)
    outputs = [None] * len(requests)
    keys, pending = [], []
    for index, (record, request) in enumerate(zip(records, requests)):
        record_id = fingerprint(record)
        occurrence = seen[record_id] if occurrences is None else occurrences[index]
        seen[record_id] += 1
        entry = {"stage": stage, "record": record_id, "occurrence": occurrence,
                 "sources": sources[index] if sources is not None else [], "request": request}
        key = fingerprint(entry)
        keys.append(key)
        if key in entries:
            outputs[index] = check(entries[key]["response"])
        else:
            pending.append((index, key, entry))

    hits = len(requests) - len(pending)
    if hits and temperature != 0:
        if reused_hits is not None:
            reused_hits[temperature] = reused_hits.get(temperature, 0) + hits
        else:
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
    validate: Callable[[dict], None] | None = None, host: str | None = None,
) -> list[dict]:
    if cache is not None and cache.path is None:
        raise ValueError("Cache generation must precede judging")
    actual_host = host or (cache.host if cache is not None and cache.provider == "ollama" else utils.ollama_host())
    config = ({"host": actual_host,
               "model": cache.model_identity(model, provider="ollama", host=actual_host),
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
    provider: str | None = None,
    reasoning_effort: str | None = None,
    occurrences: list[int] | None = None,
    progress: bool = True,
    reused_hits: dict[float, int] | None = None,
) -> tuple[list[str], list[str]]:
    if stage not in ("generation", "judgment"):
        raise ValueError(f"Unknown inference stage: {stage!r}")
    provider = provider or (cache.provider if cache is not None else "ollama")
    actual_host = utils.provider_host(provider, host or (
        cache.host if cache is not None and provider == cache.provider else None))
    reasoning = utils.reasoning_options(provider, reasoning_effort)
    provider_options = {"provider": provider} if provider != "ollama" else {}
    if reasoning_effort is not None:
        provider_options["reasoning_effort"] = reasoning_effort
    if not progress:
        provider_options["progress"] = False
    if cache is None:
        return utils.inference(model, prompts, temperature, max_tokens,
                               host=host, concurrency=concurrency, **provider_options), []
    config = {
        "host": actual_host,
        "model": cache.model_identity(model, provider=provider, host=actual_host),
        "options": utils.generation_options(temperature, max_tokens, None),
        "think": False,
    }
    if provider != "ollama":
        config = {"provider": provider, "host": actual_host,
                  "model": cache.model_identity(model, provider=provider, host=actual_host),
                  "temperature": temperature, "max_tokens": max_tokens, **reasoning}
    if cache.path is None:
        if stage != "generation":
            raise ValueError("Cache generation must precede judging")
        cache.load(config)

    def fetch(indices, on_response):
        return utils.inference(model, [prompts[i] for i in indices], temperature, max_tokens,
                               host=actual_host, on_response=on_response, concurrency=concurrency,
                               **provider_options)

    return _cached_responses(
        cache, [{**config, "messages": utils.to_messages(prompt)} for prompt in prompts],
        records, sources, stage, fetch, temperature, occurrences=occurrences, reused_hits=reused_hits,
    )
