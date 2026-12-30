#!/usr/bin/env python3
"""SQLite WAL Checkpoint Store & Crash-Recovery State Machine for AKO `deep-explore`.

Guarantees zero lost work across SSH disconnects, AIDI timeouts, or process restarts:
  - Attempts `PRAGMA journal_mode=WAL` and explicitly verifies the returned mode,
    falling back to `DELETE` on filesystems (e.g. network mounts) that reject WAL.
  - Persists four normalized tables: `deep_state`, `deep_trials`, `deep_ablation`, `l2_drafts`
    including explicit `error_msg` diagnostics on failed trials.
  - `recover_interrupted_trials()` resets inflight `COMPILING` / `BOARD_EVAL` rows back to
    `PENDING` on startup while preserving all terminal rows.
"""
from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import fcntl
import json
import os
import time
from typing import Any, Dict, Iterator, List, Optional

try:
    import sqlite3 as _sqlite3_mod
    sqlite3: Any = _sqlite3_mod
except ModuleNotFoundError:  # pragma: no cover - triggered on custom Python builds lacking `_sqlite3`
    sqlite3 = None

INFLIGHT_STATUSES = ("COMPILING", "BOARD_EVAL")


@dataclasses.dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    stage: str
    family: str
    tier: str
    parent_trial_id: str
    equiv_spec: Dict[str, Any]
    hpc_recipe: Dict[str, Any]
    compile_opts: Dict[str, Any]
    description: str = ""
    pfir_spec: Optional[Dict[str, Any]] = None
    allow_tight_retry_2: bool = False


class CheckpointStore:
    """Durable SQLite checkpoint store backing `state/deep_explore.sqlite` (with atomic JSON fallback)."""

    def __init__(self, db_path: str, *, force_json_fallback: bool = False) -> None:
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._use_json = bool(force_json_fallback or sqlite3 is None)
        self._conn: Any = None
        self._json_doc: Dict[str, Any] = {
            "deep_state": {},
            "deep_trials": {},
            "deep_ablation": {},
            "l2_drafts": {},
        }
        if self._use_json:
            self._json_path = self.db_path + ".json"
            self._lock_path = self.db_path + ".flock"
            self._ledger_path = self.db_path + ".ledger.ndjson"
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                if not os.path.exists(self._json_path):
                    self._flush_json_unlocked()
        else:
            self._conn = sqlite3.connect(self.db_path, timeout=30.0)
            self._conn.row_factory = sqlite3.Row
            self._init_schema()

    @contextmanager
    def _json_exclusive_lock(self) -> Iterator[None]:
        fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _reload_json_unlocked(self) -> None:
        if os.path.exists(self._json_path):
            with open(self._json_path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                for k in self._json_doc:
                    if isinstance(loaded.get(k), dict):
                        self._json_doc[k] = loaded[k]

    def _append_ledger_unlocked(self, op: str, payload: Dict[str, Any]) -> None:
        rec = {"ts": round(time.time(), 6), "pid": os.getpid(), "op": op, "payload": payload}
        with open(self._ledger_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    def _flush_json_unlocked(self) -> None:
        tmp = f"{self._json_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._json_doc, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, self._json_path)

    def _mutate_json_locked(self, op: str, payload: Dict[str, Any], mutator: Any) -> None:
        with self._json_exclusive_lock():
            self._reload_json_unlocked()
            mutator()
            self._append_ledger_unlocked(op, payload)
            self._flush_json_unlocked()

    def __enter__(self) -> "CheckpointStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        _ = (exc_type, exc_val, exc_tb)
        self.close()

    def _configure_journal_mode(self, cur: Any) -> None:
        try:
            row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
            mode = str(row[0]).lower() if row else ""
            if mode != "wal":
                cur.execute("PRAGMA journal_mode=DELETE;")
        except sqlite3.OperationalError:
            cur.execute("PRAGMA journal_mode=DELETE;")
        cur.execute("PRAGMA synchronous=NORMAL;")

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        self._configure_journal_mode(cur)
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_state (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_trials (
                trial_id TEXT PRIMARY KEY,
                stage TEXT NOT NULL,
                family TEXT NOT NULL,
                tier TEXT NOT NULL,
                parent_trial_id TEXT NOT NULL,
                status TEXT NOT NULL,
                description TEXT NOT NULL,
                equiv_spec_json TEXT NOT NULL,
                hpc_recipe_json TEXT NOT NULL,
                compile_opts_json TEXT NOT NULL,
                hbm_path TEXT,
                hbm_sha256 TEXT,
                tmp7_cycles REAL,
                off_l1_bytes INTEGER,
                sync_op_count INTEGER,
                critical_bubble_cycles REAL,
                board_ip TEXT,
                board_median_us REAL,
                board_noise_us REAL,
                diff_bytes INTEGER,
                min_cos REAL,
                ddr_ratio REAL,
                mac_util_pct REAL,
                paired_recheck INTEGER DEFAULT 0,
                waterfall_json TEXT,
                error_msg TEXT,
                updated_at REAL NOT NULL
            );
            """
        )
        cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(deep_trials);").fetchall()}
        if "error_msg" not in cols:
            cur.execute("ALTER TABLE deep_trials ADD COLUMN error_msg TEXT;")
        if "pfir_spec_json" not in cols:
            cur.execute("ALTER TABLE deep_trials ADD COLUMN pfir_spec_json TEXT;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS deep_ablation (
                ablation_id TEXT PRIMARY KEY,
                champion_trial_id TEXT NOT NULL,
                knob_key TEXT NOT NULL,
                delta_us REAL NOT NULL,
                kept INTEGER NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS l2_drafts (
                draft_id TEXT PRIMARY KEY,
                trial_id TEXT NOT NULL,
                regression_us REAL NOT NULL,
                yaml_path TEXT NOT NULL,
                summary TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def journal_mode(self) -> str:
        if self._use_json:
            return "flock-ndjson-wal"
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]) if row else "unknown"

    def set_state(self, key: str, value: Any) -> None:
        now = time.time()
        if self._use_json:
            self._mutate_json_locked(
                f"set_state:{key}",
                {"key": key, "value": value},
                lambda: self._json_doc["deep_state"].__setitem__(key, {"value": value, "updated_at": now}),
            )
            return
        self._conn.execute(
            """
            INSERT INTO deep_state (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at;
            """,
            (key, json.dumps(value, ensure_ascii=False), now),
        )
        self._conn.commit()

    def get_state(self, key: str, default: Any = None) -> Any:
        if self._use_json:
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                rec = self._json_doc["deep_state"].get(key)
                return rec["value"] if isinstance(rec, dict) and "value" in rec else default
        row = self._conn.execute("SELECT value_json FROM deep_state WHERE key = ?;", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default

    def upsert_trial(
        self,
        spec: TrialSpec,
        *,
        status: str,
        hbm_path: Optional[str] = None,
        hbm_sha256: Optional[str] = None,
        tmp7_cycles: Optional[float] = None,
        off_l1_bytes: Optional[int] = None,
        sync_op_count: Optional[int] = None,
        critical_bubble_cycles: Optional[float] = None,
        board_ip: Optional[str] = None,
        board_median_us: Optional[float] = None,
        board_noise_us: Optional[float] = None,
        diff_bytes: Optional[int] = None,
        min_cos: Optional[float] = None,
        ddr_ratio: Optional[float] = None,
        mac_util_pct: Optional[float] = None,
        paired_recheck: bool = False,
        waterfall_factors: Optional[Dict[str, float]] = None,
        error_msg: Optional[str] = None,
    ) -> None:
        now = time.time()
        if self._use_json:
            def _do_upsert() -> None:
                prev = dict(self._json_doc["deep_trials"].get(spec.trial_id) or {})
                coalesce_fields = {
                    "hbm_path": hbm_path,
                    "hbm_sha256": hbm_sha256,
                    "tmp7_cycles": tmp7_cycles,
                    "off_l1_bytes": off_l1_bytes,
                    "sync_op_count": sync_op_count,
                    "critical_bubble_cycles": critical_bubble_cycles,
                    "board_ip": board_ip,
                    "board_median_us": board_median_us,
                    "board_noise_us": board_noise_us,
                    "diff_bytes": diff_bytes,
                    "min_cos": min_cos,
                    "ddr_ratio": ddr_ratio,
                    "mac_util_pct": mac_util_pct,
                    "waterfall_factors": dict(waterfall_factors) if waterfall_factors is not None else None,
                    "error_msg": error_msg,
                }
                merged = {
                    "trial_id": spec.trial_id,
                    "stage": spec.stage,
                    "family": spec.family,
                    "tier": spec.tier,
                    "parent_trial_id": spec.parent_trial_id,
                    "status": status,
                    "description": spec.description,
                    "equiv_spec": dict(spec.equiv_spec),
                    "hpc_recipe": dict(spec.hpc_recipe),
                    "compile_opts": dict(spec.compile_opts),
                    "pfir_spec": dict(spec.pfir_spec) if isinstance(spec.pfir_spec, dict) else None,
                    "paired_recheck": bool(prev.get("paired_recheck")) or bool(paired_recheck),
                    "updated_at": now,
                }
                for fk, fv in coalesce_fields.items():
                    if fk == "error_msg" and status in ("DONE", "PENDING") and fv is None:
                        merged[fk] = None
                    else:
                        merged[fk] = fv if fv is not None else prev.get(fk)
                self._json_doc["deep_trials"][spec.trial_id] = merged

            self._mutate_json_locked(
                f"upsert_trial:{spec.trial_id}",
                {"trial_id": spec.trial_id, "status": status},
                _do_upsert,
            )
            return
        wf_s = json.dumps(waterfall_factors) if waterfall_factors is not None else None
        pfir_s = json.dumps(spec.pfir_spec, sort_keys=True) if isinstance(spec.pfir_spec, dict) else None
        self._conn.execute(
            """
            INSERT INTO deep_trials (
                trial_id, stage, family, tier, parent_trial_id, status, description,
                equiv_spec_json, hpc_recipe_json, compile_opts_json, pfir_spec_json,
                hbm_path, hbm_sha256, tmp7_cycles, off_l1_bytes, sync_op_count, critical_bubble_cycles,
                board_ip, board_median_us, board_noise_us, diff_bytes, min_cos, ddr_ratio,
                mac_util_pct, paired_recheck, waterfall_json, error_msg, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trial_id) DO UPDATE SET
                stage=excluded.stage,
                family=excluded.family,
                tier=excluded.tier,
                parent_trial_id=excluded.parent_trial_id,
                status=excluded.status,
                description=excluded.description,
                equiv_spec_json=excluded.equiv_spec_json,
                hpc_recipe_json=excluded.hpc_recipe_json,
                compile_opts_json=excluded.compile_opts_json,
                pfir_spec_json=excluded.pfir_spec_json,
                hbm_path=COALESCE(excluded.hbm_path, deep_trials.hbm_path),
                hbm_sha256=COALESCE(excluded.hbm_sha256, deep_trials.hbm_sha256),
                tmp7_cycles=COALESCE(excluded.tmp7_cycles, deep_trials.tmp7_cycles),
                off_l1_bytes=COALESCE(excluded.off_l1_bytes, deep_trials.off_l1_bytes),
                sync_op_count=COALESCE(excluded.sync_op_count, deep_trials.sync_op_count),
                critical_bubble_cycles=COALESCE(excluded.critical_bubble_cycles, deep_trials.critical_bubble_cycles),
                board_ip=COALESCE(excluded.board_ip, deep_trials.board_ip),
                board_median_us=COALESCE(excluded.board_median_us, deep_trials.board_median_us),
                board_noise_us=COALESCE(excluded.board_noise_us, deep_trials.board_noise_us),
                diff_bytes=COALESCE(excluded.diff_bytes, deep_trials.diff_bytes),
                min_cos=COALESCE(excluded.min_cos, deep_trials.min_cos),
                ddr_ratio=COALESCE(excluded.ddr_ratio, deep_trials.ddr_ratio),
                mac_util_pct=COALESCE(excluded.mac_util_pct, deep_trials.mac_util_pct),
                paired_recheck=MAX(deep_trials.paired_recheck, excluded.paired_recheck),
                waterfall_json=COALESCE(excluded.waterfall_json, deep_trials.waterfall_json),
                error_msg=CASE
                    WHEN excluded.status IN ('DONE', 'PENDING') AND excluded.error_msg IS NULL THEN NULL
                    ELSE COALESCE(excluded.error_msg, deep_trials.error_msg)
                END,
                updated_at=excluded.updated_at;
            """,
            (
                spec.trial_id, spec.stage, spec.family, spec.tier, spec.parent_trial_id, status, spec.description,
                json.dumps(spec.equiv_spec, sort_keys=True),
                json.dumps(spec.hpc_recipe, sort_keys=True),
                json.dumps(spec.compile_opts, sort_keys=True),
                pfir_s,
                hbm_path, hbm_sha256, tmp7_cycles, off_l1_bytes, sync_op_count, critical_bubble_cycles,
                board_ip, board_median_us, board_noise_us, diff_bytes, min_cos, ddr_ratio,
                mac_util_pct, 1 if paired_recheck else 0, wf_s, error_msg, now,
            ),
        )
        self._conn.commit()

    def recover_interrupted_trials(self) -> List[str]:
        if self._use_json:
            ids: List[str] = []

            def _do_recover() -> None:
                found = sorted(
                    tid for tid, r in self._json_doc["deep_trials"].items() if r.get("status") in INFLIGHT_STATUSES
                )
                now = time.time()
                for tid in found:
                    self._json_doc["deep_trials"][tid] = {
                        **self._json_doc["deep_trials"][tid],
                        "status": "PENDING",
                        "error_msg": None,
                        "updated_at": now,
                    }
                ids.extend(found)

            self._mutate_json_locked("recover_interrupted_trials", {}, _do_recover)
            return ids
        rows = self._conn.execute(
            "SELECT trial_id FROM deep_trials WHERE status IN (?, ?) ORDER BY trial_id;",
            INFLIGHT_STATUSES,
        ).fetchall()
        ids = [str(r["trial_id"]) for r in rows]
        if ids:
            now = time.time()
            self._conn.executemany(
                "UPDATE deep_trials SET status = 'PENDING', error_msg = NULL, updated_at = ? WHERE trial_id = ?;",
                [(now, tid) for tid in ids],
            )
            self._conn.commit()
        return ids

    def _decode_row(self, row: Any) -> Dict[str, Any]:
        d = dict(row)
        d["equiv_spec"] = json.loads(d.pop("equiv_spec_json"))
        d["hpc_recipe"] = json.loads(d.pop("hpc_recipe_json"))
        d["compile_opts"] = json.loads(d.pop("compile_opts_json"))
        pfir_raw = d.pop("pfir_spec_json", None)
        d["pfir_spec"] = json.loads(pfir_raw) if pfir_raw else None
        wf_raw = d.pop("waterfall_json", None)
        d["waterfall_factors"] = json.loads(wf_raw) if wf_raw else None
        d["paired_recheck"] = bool(d.get("paired_recheck"))
        return d

    def get_trial(self, trial_id: str) -> Optional[Dict[str, Any]]:
        if self._use_json:
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                rec = self._json_doc["deep_trials"].get(trial_id)
                return dict(rec) if isinstance(rec, dict) else None
        row = self._conn.execute("SELECT * FROM deep_trials WHERE trial_id = ?;", (trial_id,)).fetchone()
        return self._decode_row(row) if row else None

    def list_trials(self) -> List[Dict[str, Any]]:
        if self._use_json:
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                return [dict(v) for v in self._json_doc["deep_trials"].values()]
        rows = self._conn.execute("SELECT * FROM deep_trials ORDER BY rowid ASC;").fetchall()
        return [self._decode_row(r) for r in rows]

    def known_hbm_shas(self) -> set[str]:
        if self._use_json:
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                return {
                    str(r["hbm_sha256"])
                    for r in self._json_doc["deep_trials"].values()
                    if r.get("hbm_sha256") and r.get("status") == "DONE"
                }
        rows = self._conn.execute(
            "SELECT DISTINCT hbm_sha256 FROM deep_trials WHERE hbm_sha256 IS NOT NULL AND status = 'DONE';"
        ).fetchall()
        return {str(r[0]) for r in rows if r[0]}

    def record_ablation(self, ablation_id: str, champion_id: str, knob_key: str, delta_us: float, kept: bool) -> None:
        if self._use_json:
            entry = {
                "ablation_id": ablation_id,
                "champion_trial_id": champion_id,
                "knob_key": knob_key,
                "delta_us": float(delta_us),
                "kept": bool(kept),
                "updated_at": time.time(),
            }
            self._mutate_json_locked(
                f"record_ablation:{ablation_id}",
                entry,
                lambda: self._json_doc["deep_ablation"].__setitem__(ablation_id, entry),
            )
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO deep_ablation (ablation_id, champion_trial_id, knob_key, delta_us, kept, updated_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (ablation_id, champion_id, knob_key, float(delta_us), 1 if kept else 0, time.time()),
        )
        self._conn.commit()

    def list_ablations(self) -> List[Dict[str, Any]]:
        if self._use_json:
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                return [dict(v) for v in self._json_doc["deep_ablation"].values()]
        rows = self._conn.execute("SELECT * FROM deep_ablation ORDER BY rowid ASC;").fetchall()
        return [{**dict(r), "kept": bool(r["kept"])} for r in rows]

    def record_l2_draft(self, draft_id: str, trial_id: str, regression_us: float, yaml_path: str, summary: str) -> None:
        if self._use_json:
            entry = {
                "draft_id": draft_id,
                "trial_id": trial_id,
                "regression_us": float(regression_us),
                "yaml_path": yaml_path,
                "summary": summary,
                "updated_at": time.time(),
            }
            self._mutate_json_locked(
                f"record_l2_draft:{draft_id}",
                entry,
                lambda: self._json_doc["l2_drafts"].__setitem__(draft_id, entry),
            )
            return
        self._conn.execute(
            """
            INSERT OR REPLACE INTO l2_drafts (draft_id, trial_id, regression_us, yaml_path, summary, updated_at)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            (draft_id, trial_id, float(regression_us), yaml_path, summary, time.time()),
        )
        self._conn.commit()

    def list_l2_drafts(self) -> List[Dict[str, Any]]:
        if self._use_json:
            with self._json_exclusive_lock():
                self._reload_json_unlocked()
                return [dict(v) for v in self._json_doc["l2_drafts"].values()]
        rows = self._conn.execute("SELECT * FROM l2_drafts ORDER BY rowid ASC;").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
