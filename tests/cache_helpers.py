"""Read committed cache contents through an independent connection."""

from contextlib import closing
import json
import sqlite3


def read_cache(path):
    with closing(sqlite3.connect(path)) as connection:
        config = connection.execute("SELECT config FROM configuration WHERE id = 1").fetchone()[0]
        entries = connection.execute("SELECT key, entry FROM entries").fetchall()
    return {"config": json.loads(config),
            "entries": {key: json.loads(entry) for key, entry in entries}}
