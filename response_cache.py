"""Per-record generation and judgment caching for evaluation runs."""

from collections import defaultdict
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Literal
import weakref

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
        self._connection: sqlite3.Connection | None = None
        self._finalizer: weakref.finalize | None = None
        self._config: dict = {}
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

    @property
    def data(self) -> dict:
        """Return a snapshot for inspection; inference uses indexed entry lookups."""
        if self._connection is None:
            return {}
        return {
            "config": dict(self._config),
            "entries": {key: json.loads(entry) for key, entry in
                        self._connection.execute("SELECT key, entry FROM entries")},
        }

    def load(self, generation_config: dict) -> None:
        config = {"version": 1, "experiment": self.experiment, **generation_config}
        path = self.directory / self.experiment / f"{fingerprint(config)}.sqlite3"
        path.parent.mkdir(parents=True, exist_ok=True)
        # Garbage collection can finalize the connection on a request worker.
        connection = sqlite3.connect(path, timeout=30, check_same_thread=False)
        try:
            # Changing journal mode can return SQLITE_BUSY without honoring the busy timeout.
            deadline = time.monotonic() + 30
            while True:
                try:
                    connection.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError as error:
                    if error.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            connection.execute("PRAGMA synchronous=FULL")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("CREATE TABLE IF NOT EXISTS configuration "
                                   "(id INTEGER PRIMARY KEY CHECK (id = 1), config TEXT NOT NULL)")
                connection.execute("CREATE TABLE IF NOT EXISTS entries "
                                   "(key TEXT PRIMARY KEY, entry TEXT NOT NULL)")
                row = connection.execute("SELECT config FROM configuration WHERE id = 1").fetchone()
                if row is not None:
                    if json.loads(row[0]) != config:
                        raise ValueError(f"Cache configuration mismatch: {path}")
                else:
                    legacy_path = path.with_suffix(".json")
                    if legacy_path.exists():
                        legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
                        if legacy["config"] != config:
                            raise ValueError(f"Cache configuration mismatch: {legacy_path}")
                        connection.executemany(
                            "INSERT INTO entries (key, entry) VALUES (?, ?)",
                            ((key, json.dumps(entry, ensure_ascii=False))
                             for key, entry in legacy["entries"].items()),
                        )
                    connection.execute("INSERT INTO configuration (id, config) VALUES (1, ?)",
                                       (json.dumps(config, ensure_ascii=False),))
        except BaseException:
            connection.close()
            raise
        self.close()
        self.path = path
        self._connection = connection
        self._finalizer = weakref.finalize(self, connection.close)
        self._config = config

    def get_entry(self, key: str) -> dict | None:
        if self._connection is None:
            raise ValueError("Cache must be loaded before accessing entries")
        row = self._connection.execute("SELECT entry FROM entries WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row is not None else None

    def put_entry(self, key: str, entry: dict) -> dict:
        if self._connection is None:
            raise ValueError("Cache must be loaded before accessing entries")
        with self._connection:
            # Keep the first committed sample when concurrent runs request the same key.
            self._connection.execute("INSERT OR IGNORE INTO entries (key, entry) VALUES (?, ?)",
                                     (key, json.dumps(entry, ensure_ascii=False)))
            stored = self.get_entry(key)
            assert stored is not None
            self.save()
        return stored

    def save(self) -> None:
        if self._connection is not None:
            self._connection.commit()

    def close(self) -> None:
        if self._finalizer is not None:
            self._finalizer()
        self._connection = None
        self._finalizer = None
        self.path = None
        self._config = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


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
        cached = cache.get_entry(key)
        if cached is not None:
            outputs[index] = check(cached["response"])
        else:
            pending.append((index, key, entry))

    hits = len(requests) - len(pending)
    if hits and temperature != 0:
        if reused_hits is not None:
            reused_hits[temperature] = reused_hits.get(temperature, 0) + hits
        else:
            print(f"Warning: reused {hits} cached {stage} responses with temperature={temperature}. "
                  "These are previously sampled answers, not fresh independent samples.")
    with utils.cached_progress(stage, len(requests), hits) as bar:
        if pending:
            def checkpoint(position, response):
                index, key, entry = pending[position]
                stored = cache.put_entry(key, {**entry, "response": check(response)})
                outputs[index] = stored["response"]
                if bar is not None:
                    bar.update(1)

            fetch([index for index, _, _ in pending], on_response=checkpoint)
    return outputs, keys


def structured_judgments(
    cache: RunCache | None, model: str, requests: list[dict], *, records: list[dict],
    sources: list[list[str]] | None, endpoint: str, fetch: Callable[..., list[dict]],
    validate: Callable[[dict], None] | None = None, host: str | None = None,
    provider: str = "ollama",
) -> list[dict]:
    if cache is not None and cache.path is None:
        raise ValueError("Cache generation must precede judging")
    actual_host = utils.provider_host(provider, host or (
        cache.host if cache is not None and cache.provider == provider else None))
    config = ({"host": actual_host,
               "model": cache.model_identity(model, provider=provider, host=actual_host),
               "backend": "system1", "endpoint": endpoint} if cache is not None else {})
    if provider != "ollama":
        config["provider"] = provider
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
