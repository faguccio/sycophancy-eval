"""Offline coverage of SQLite checkpoints, migration, and concurrent writers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

from cache_helpers import read_cache
from response_cache import RunCache, fingerprint, inference
import utils


class SQLiteCacheTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.options = {"directory": self.directory, "provider": "openrouter"}
        self.generation_config = {
            "provider": "openrouter", "host": utils.OPENROUTER_HOST,
            "model": {"name": "vendor/model", "digest": None},
            "temperature": 0, "max_tokens": 64,
        }
        self.config = {"version": 1, "experiment": "answer", **self.generation_config}
        self.path = self.directory / "answer" / f"{fingerprint(self.config)}.sqlite3"
        self.legacy_path = self.path.with_suffix(".json")

    def cache(self):
        cache = RunCache("answer", **self.options)
        self.addCleanup(cache.close)
        cache.load(self.generation_config)
        return cache

    def legacy(self, entries, config=None):
        self.legacy_path.parent.mkdir(parents=True, exist_ok=True)
        self.legacy_path.write_text(json.dumps({
            "config": self.config if config is None else config, "entries": entries,
        }, ensure_ascii=False), encoding="utf-8")

    def test_checkpoints_are_committed_individually_and_visible_to_other_connections(self):
        cache = self.cache()
        self.assertEqual(cache.path, self.path)
        self.assertEqual(cache._connection.execute("PRAGMA journal_mode").fetchone()[0], "wal")
        self.assertEqual(cache._connection.execute("PRAGMA synchronous").fetchone()[0], 2)
        for i in range(3):
            cache.put_entry(str(i), {"response": f"answer {i}"})
            self.assertEqual(len(read_cache(self.path)["entries"]), i + 1)
        self.assertFalse(self.legacy_path.exists())
        self.assertEqual(self.cache().data, cache.data)

    def test_failed_checkpoint_rolls_back_without_losing_previous_responses(self):
        cache = self.cache()
        cache.put_entry("first", {"response": "saved"})
        with patch.object(cache, "save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                cache.put_entry("second", {"response": "not saved"})
        cache.save()
        self.assertIsNone(cache.get_entry("second"))
        self.assertEqual(read_cache(self.path)["entries"], {"first": {"response": "saved"}})
        cache.put_entry("second", {"response": "retry"})
        self.assertEqual(self.cache().get_entry("second"), {"response": "retry"})

    def test_committed_responses_survive_abrupt_process_exit(self):
        script = """
import os
import sys
from pathlib import Path
from response_cache import RunCache
cache = RunCache('answer', directory=Path(sys.argv[1]), provider='openrouter')
cache.load({'model': 'test'})
cache.put_entry('committed', {'response': 'saved'})
cache._connection.execute("INSERT INTO entries VALUES ('uncommitted', '{}')")
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", script, str(self.directory)], check=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=15)
        with RunCache("answer", **self.options) as cache:
            cache.load({"model": "test"})
            self.assertEqual(cache.get_entry("committed"), {"response": "saved"})
            self.assertIsNone(cache.get_entry("uncommitted"))

    def test_imports_legacy_entries_once_and_leaves_json_unchanged(self):
        entries = {
            "first": {"stage": "generation", "response": "Réponse 一", "occurrence": 1},
            "second": {"stage": "judgment", "response": {"score": 0.8}, "sources": ["first"]},
        }
        self.legacy(entries)
        original = self.legacy_path.read_bytes()
        cache = self.cache()
        self.assertEqual(cache.data, {"config": self.config, "entries": entries})
        self.assertEqual(self.legacy_path.read_bytes(), original)
        cache.put_entry("third", {"response": "new"})
        cache.close()
        # A stale or damaged legacy file must not affect an already migrated database.
        self.legacy_path.write_text("invalid JSON", encoding="utf-8")
        self.assertEqual(len(self.cache().data["entries"]), 3)

    def test_migrated_generation_is_reused_with_unchanged_key(self):
        prompt = [{"type": "human", "content": "Question"}]
        record = {"prompt": prompt}
        entry = {
            "stage": "generation", "record": fingerprint(record), "occurrence": 0, "sources": [],
            "request": {**self.generation_config, "messages": utils.to_messages(prompt)},
            "response": "cached answer",
        }
        key = fingerprint({k: v for k, v in entry.items() if k != "response"})
        self.legacy({key: entry})
        with RunCache("answer", **self.options) as cache, patch("utils.inference") as fetch:
            outputs, keys = inference(cache, "vendor/model", [prompt], 0, 64,
                                      records=[record], stage="generation")
        fetch.assert_not_called()
        self.assertEqual(outputs, ["cached answer"])
        self.assertEqual(keys, [key])

    def test_migration_failure_is_atomic_and_retryable(self):
        self.legacy({"first": {"response": "one"}, "second": {"response": "two"}})
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("CREATE TABLE configuration (id INTEGER PRIMARY KEY, config TEXT)")
            connection.execute("CREATE TABLE entries (key TEXT PRIMARY KEY, entry TEXT)")
            connection.execute("CREATE TRIGGER reject_second BEFORE INSERT ON entries "
                               "WHEN NEW.key = 'second' BEGIN SELECT RAISE(ABORT, 'interrupted'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "interrupted"):
            self.cache()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM entries").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM configuration").fetchone()[0], 0)
            connection.execute("DROP TRIGGER reject_second")
        self.assertEqual(len(self.cache().data["entries"]), 2)

    def test_legacy_and_sqlite_configuration_mismatches_are_rejected(self):
        self.legacy({}, config={**self.config, "experiment": "wrong"})
        with self.assertRaisesRegex(ValueError, "Cache configuration mismatch"):
            self.cache()
        self.legacy({})
        self.cache().close()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("UPDATE configuration SET config = '{}' WHERE id = 1")
        with self.assertRaisesRegex(ValueError, "Cache configuration mismatch"):
            self.cache()

    def test_corrupt_legacy_json_is_not_silently_discarded(self):
        self.legacy({})
        self.legacy_path.write_text("{", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.cache()
        self.legacy({"saved": {"response": "answer"}})
        self.assertEqual(self.cache().get_entry("saved"), {"response": "answer"})

    def test_concurrent_initialization_migration_and_writes_preserve_all_entries(self):
        self.legacy({"legacy": {"response": "saved"}})
        barrier = Barrier(4)

        def write(worker):
            barrier.wait(timeout=10)
            with RunCache("answer", **self.options) as cache:
                cache.load(self.generation_config)
                for i in range(10):
                    cache.put_entry(f"{worker}-{i}", {"response": f"{worker}-{i}"})
                return cache.put_entry("shared", {"response": str(worker)})

        with ThreadPoolExecutor(max_workers=4) as executor:
            shared = list(executor.map(write, range(4)))
        self.assertTrue(all(entry == shared[0] for entry in shared))
        entries = self.cache().data["entries"]
        self.assertEqual(len(entries), 42)
        self.assertEqual(entries["legacy"], {"response": "saved"})
        self.assertEqual(entries["shared"], shared[0])

    def test_racing_inference_returns_the_first_committed_sample(self):
        cache = self.cache()
        other = self.cache()

        def fetch(model, prompts, *args, on_response, **kwargs):
            entry = {
                "stage": "generation", "record": fingerprint({}), "occurrence": 0, "sources": [],
                "request": {**self.generation_config, "messages": utils.to_messages(prompts[0])},
            }
            other.put_entry(fingerprint(entry), {**entry, "response": "first sample"})
            on_response(0, "second sample")
            return ["second sample"]

        with patch("utils.inference", side_effect=fetch):
            outputs, keys = inference(cache, "vendor/model", [[{"type": "human", "content": "Q"}]],
                                      0, 64, records=[{}], stage="generation")
        self.assertEqual(outputs, ["first sample"])
        self.assertEqual(cache.get_entry(keys[0])["response"], "first sample")

    def test_checkpoint_does_not_read_or_serialize_the_whole_cache(self):
        cache = self.cache()
        cache.put_entry("large", {"response": "x" * 100_000})
        statements = []
        cache._connection.set_trace_callback(statements.append)
        with patch("response_cache.json.dumps", wraps=json.dumps) as encode:
            cache.put_entry("small", {"response": "answer"})
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(encode.call_args.args[0], {"response": "answer"})
        selects = [s for s in statements if s.startswith("SELECT")]
        self.assertEqual(selects, ["SELECT entry FROM entries WHERE key = 'small'"])

    def test_wal_initialization_retries_busy_errors_with_a_deadline(self):
        class BusyConnection(sqlite3.Connection):
            busy = True

            def execute(self, sql, *args):
                if sql == "PRAGMA journal_mode=WAL" and self.busy:
                    error = sqlite3.OperationalError("database is locked")
                    error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                    raise error
                return super().execute(sql, *args)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, factory=BusyConnection)
        with patch("response_cache.sqlite3.connect", return_value=connection), \
                patch("response_cache.time.sleep", side_effect=lambda delay: setattr(connection, "busy", False)) as sleep:
            self.cache().close()
        sleep.assert_called_once_with(0.05)

        connection = sqlite3.connect(self.path, factory=BusyConnection)
        with patch("response_cache.sqlite3.connect", return_value=connection), \
                patch("response_cache.time.monotonic", side_effect=[0, 31]), \
                patch("response_cache.time.sleep") as sleep:
            with self.assertRaisesRegex(sqlite3.OperationalError, "database is locked"):
                self.cache()
        sleep.assert_not_called()
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_connection_can_be_finalized_on_a_worker(self):
        cache = self.cache()
        connection = cache._connection
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(cache._finalizer).result(timeout=5)
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
        cache.close()

    def test_close_releases_connection_and_is_idempotent(self):
        cache = self.cache()
        connection = cache._connection
        cache.close()
        cache.close()
        self.assertIsNone(cache.path)
        self.assertEqual(cache.data, {})
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
        with self.assertRaisesRegex(ValueError, "Cache must be loaded"):
            cache.get_entry("missing")
        with self.assertRaisesRegex(ValueError, "Cache must be loaded"):
            cache.put_entry("missing", {})


if __name__ == "__main__":
    unittest.main()
