#!/usr/bin/env python3
"""AKO v4.0 Dual-Mode Concurrent State Store (`state_store.py`).

Supports both:
  1. `sqlite_wal` mode when Python `_sqlite3` C-extension is available (`rtx5090`, container, Mac);
  2. `flock_ndjson` mode when `_sqlite3` is missing (e.g. `dev5090-034` host Python 3.10.13),
     combining `fcntl.flock(LOCK_EX)` read-modify-write snapshots (`state.json`) with an
     append-only `ledger.ndjson` write-ahead log so concurrent workers never clobber updates.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

try:
    import sqlite3 as _sqlite3
except ImportError:
    _sqlite3 = None  # type: ignore[assignment]


@contextlib.contextmanager
def exclusive_file_lock(lock_path: str) -> Iterator[None]:
    """Acquire an advisory `fcntl.flock(LOCK_EX)` on `lock_path`."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class DualModeStateStore:
    """Crash-safe, multi-process-safe key-value & event ledger store."""

    def __init__(self, root_dir: str, *, force_flock_mode: bool = False) -> None:
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)
        self.lock_path = os.path.join(self.root_dir, ".state_store.lock")
        self.json_path = os.path.join(self.root_dir, "state_snapshot.json")
        self.ledger_path = os.path.join(self.root_dir, "ledger.ndjson")
        self.db_path = os.path.join(self.root_dir, "state_store.sqlite")
        self.backend = "flock_ndjson" if (force_flock_mode or _sqlite3 is None) else "sqlite_wal"
        if self.backend == "sqlite_wal":
            self._init_sqlite()
        else:
            self._ensure_json_initialized()

    def _connect_sqlite(self, *, autocommit: bool = False) -> Any:
        assert _sqlite3 is not None
        if autocommit:
            conn = _sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        else:
            conn = _sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _init_sqlite(self) -> None:
        assert _sqlite3 is not None
        with exclusive_file_lock(self.lock_path):
            last_err: Optional[Exception] = None
            for attempt in range(5):
                conn = self._connect_sqlite()
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS kv_store ("
                        "  namespace TEXT NOT NULL,"
                        "  item_key TEXT NOT NULL,"
                        "  payload_json TEXT NOT NULL,"
                        "  updated_ts REAL NOT NULL,"
                        "  PRIMARY KEY (namespace, item_key)"
                        ");"
                    )
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS event_ledger ("
                        "  seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                        "  event_type TEXT NOT NULL,"
                        "  payload_json TEXT NOT NULL,"
                        "  recorded_ts REAL NOT NULL"
                        ");"
                    )
                    conn.commit()
                    return
                except _sqlite3.OperationalError as exc:
                    last_err = exc
                    if "locked" in str(exc).lower() and attempt < 4:
                        time.sleep(0.05 * (attempt + 1))
                        continue
                    raise
                finally:
                    conn.close()
            if last_err is not None:
                raise last_err

    def _ensure_json_initialized(self) -> None:
        with exclusive_file_lock(self.lock_path):
            if not os.path.isfile(self.json_path):
                self._atomic_write_json({"namespaces": {}})

    def _atomic_write_json(self, doc: Mapping[str, Any]) -> None:
        tmp_p = f"{self.json_path}.tmp.{os.getpid()}"
        try:
            with open(tmp_p, "w", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_p, self.json_path)
        except Exception:
            try:
                if os.path.exists(tmp_p):
                    os.unlink(tmp_p)
            except OSError:
                pass
            raise

    def _append_ledger_unlocked(self, event_type: str, payload: Mapping[str, Any]) -> None:
        entry = {
            "ts": round(time.time(), 6),
            "pid": os.getpid(),
            "event_type": event_type,
            "payload": dict(payload),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with open(self.ledger_path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())

    def _put_flock_unlocked(self, namespace: str, key: str, value: Mapping[str, Any]) -> None:
        doc: Dict[str, Any] = {"namespaces": {}}
        if os.path.isfile(self.json_path):
            with open(self.json_path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                doc = loaded
        ns_map = doc.setdefault("namespaces", {}).setdefault(namespace, {})
        ns_map[key] = dict(value)
        # Commit snapshot atomically BEFORE appending audit ledger so a snapshot write failure
        # never leaves an orphan ledger entry ahead of the snapshot.
        self._atomic_write_json(doc)
        self._append_ledger_unlocked(f"put:{namespace}:{key}", value)

    def _get_flock_unlocked(self, namespace: str, key: str) -> Optional[Dict[str, Any]]:
        if not os.path.isfile(self.json_path):
            return None
        with open(self.json_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        val = ((doc.get("namespaces") or {}).get(namespace) or {}).get(key)
        return dict(val) if isinstance(val, Mapping) else None

    def put(self, namespace: str, key: str, value: Mapping[str, Any]) -> None:
        now = time.time()
        payload_txt = json.dumps(dict(value), ensure_ascii=False)
        if self.backend == "sqlite_wal":
            conn = self._connect_sqlite(autocommit=True)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute(
                    "INSERT INTO kv_store (namespace, item_key, payload_json, updated_ts) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(namespace, item_key) DO UPDATE SET "
                    "payload_json=excluded.payload_json, updated_ts=excluded.updated_ts;",
                    (namespace, key, payload_txt, now),
                )
                conn.execute(
                    "INSERT INTO event_ledger (event_type, payload_json, recorded_ts) VALUES (?, ?, ?);",
                    (f"put:{namespace}:{key}", payload_txt, now),
                )
                conn.execute("COMMIT;")
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()
            return

        with exclusive_file_lock(self.lock_path):
            self._put_flock_unlocked(namespace, key, value)

    def get(self, namespace: str, key: str) -> Optional[Dict[str, Any]]:
        if self.backend == "sqlite_wal":
            conn = self._connect_sqlite()
            try:
                row = conn.execute(
                    "SELECT payload_json FROM kv_store WHERE namespace=? AND item_key=?;",
                    (namespace, key),
                ).fetchone()
                return json.loads(row[0]) if row else None
            finally:
                conn.close()

        with exclusive_file_lock(self.lock_path):
            return self._get_flock_unlocked(namespace, key)

    def list_namespace(self, namespace: str) -> Dict[str, Dict[str, Any]]:
        if self.backend == "sqlite_wal":
            conn = self._connect_sqlite()
            try:
                rows = conn.execute(
                    "SELECT item_key, payload_json FROM kv_store WHERE namespace=? ORDER BY item_key;",
                    (namespace,),
                ).fetchall()
                return {str(k): json.loads(v) for k, v in rows}
            finally:
                conn.close()

        with exclusive_file_lock(self.lock_path):
            if not os.path.isfile(self.json_path):
                return {}
            with open(self.json_path, encoding="utf-8") as fh:
                doc = json.load(fh)
            ns_map = (doc.get("namespaces") or {}).get(namespace) or {}
            return {str(k): dict(v) for k, v in ns_map.items() if isinstance(v, Mapping)}

    def update_atomic(
        self,
        namespace: str,
        key: str,
        mutator: Callable[[Optional[Dict[str, Any]]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Atomic Read-Modify-Write under single BEGIN IMMEDIATE tx (sqlite_wal) or flock (flock_ndjson)."""
        if self.backend == "sqlite_wal":
            conn = self._connect_sqlite(autocommit=True)
            try:
                conn.execute("BEGIN IMMEDIATE;")
                row = conn.execute(
                    "SELECT payload_json FROM kv_store WHERE namespace=? AND item_key=?;",
                    (namespace, key),
                ).fetchone()
                current = json.loads(row[0]) if row else None
                updated = dict(mutator(current))
                now = time.time()
                payload_txt = json.dumps(updated, ensure_ascii=False)
                conn.execute(
                    "INSERT INTO kv_store (namespace, item_key, payload_json, updated_ts) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(namespace, item_key) DO UPDATE SET "
                    "payload_json=excluded.payload_json, updated_ts=excluded.updated_ts;",
                    (namespace, key, payload_txt, now),
                )
                conn.execute(
                    "INSERT INTO event_ledger (event_type, payload_json, recorded_ts) VALUES (?, ?, ?);",
                    (f"put:{namespace}:{key}", payload_txt, now),
                )
                conn.execute("COMMIT;")
                return updated
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except Exception:
                    pass
                raise
            finally:
                conn.close()

        with exclusive_file_lock(self.lock_path):
            current = self._get_flock_unlocked(namespace, key)
            updated = dict(mutator(current))
            self._put_flock_unlocked(namespace, key, updated)
            return updated

    def read_ledger_events(self) -> List[Dict[str, Any]]:
        if self.backend == "sqlite_wal":
            conn = self._connect_sqlite()
            try:
                rows = conn.execute(
                    "SELECT event_type, payload_json, recorded_ts FROM event_ledger ORDER BY seq;"
                ).fetchall()
                return [
                    {"event_type": et, "payload": json.loads(pj), "ts": ts}
                    for et, pj, ts in rows
                ]
            finally:
                conn.close()

        if not os.path.isfile(self.ledger_path):
            return []
        events: List[Dict[str, Any]] = []
        with exclusive_file_lock(self.lock_path):
            with open(self.ledger_path, encoding="utf-8") as fh:
                for line in fh:
                    txt = line.strip()
                    if txt:
                        events.append(json.loads(txt))
        return events
