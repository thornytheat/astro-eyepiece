"""Low-level SQLite WAL persistence kernel for rule versions, checkpoints, and commits."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from astro_eyepiece.ephem_store.contracts import (
    BatchCommitRecord,
    OpticRuleVersion,
    OptimisticLockError,
    PayloadConflictError,
    QuarantineAuditEntry,
    RankCheckpoint,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ephem_rule_versions (
    version_id TEXT PRIMARY KEY, focal_weight REAL NOT NULL, afov_weight REAL NOT NULL,
    pupil_weight REAL NOT NULL, mag_weight REAL NOT NULL, rms_penalty REAL NOT NULL,
    clip_norm REAL NOT NULL, base_lr REAL NOT NULL, seeing_decay REAL NOT NULL,
    drift_tolerance REAL NOT NULL, sky_sqm_floor REAL NOT NULL, status TEXT NOT NULL, created_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ephem_rank_checkpoints (
    session_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, revision INTEGER NOT NULL,
    step_count INTEGER NOT NULL, valid_samples INTEGER NOT NULL, weight_json TEXT NOT NULL,
    score_digest TEXT NOT NULL, baseline_score REAL NOT NULL, updated_at REAL NOT NULL,
    FOREIGN KEY(version_id) REFERENCES ephem_rule_versions(version_id)
);
CREATE TABLE IF NOT EXISTS ephem_batch_commits (
    batch_id TEXT NOT NULL, session_id TEXT NOT NULL, version_id TEXT NOT NULL,
    payload_digest TEXT NOT NULL, sample_count INTEGER NOT NULL, status TEXT NOT NULL,
    quarantine_reason TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL, PRIMARY KEY (batch_id, session_id)
);
CREATE TABLE IF NOT EXISTS ephem_quarantine_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, session_id TEXT NOT NULL,
    version_id TEXT NOT NULL, sky_sqm_min REAL NOT NULL, seeing_max REAL NOT NULL,
    downweight_factor REAL NOT NULL, reason TEXT NOT NULL, logged_at REAL NOT NULL
);
"""


class EphemWalStorage:
    """Thread-safe SQLite WAL storage engine supporting file and in-memory DBs."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_rule_version(self, r: OpticRuleVersion) -> None:
        with self._lock:
            if r.status == "active":
                self._conn.execute("UPDATE ephem_rule_versions SET status='staged' WHERE status='active' AND version_id!=?", (r.version_id,))
            self._conn.execute(
                """INSERT INTO ephem_rule_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(version_id) DO UPDATE SET focal_weight=excluded.focal_weight,
                   afov_weight=excluded.afov_weight, pupil_weight=excluded.pupil_weight,
                   mag_weight=excluded.mag_weight, rms_penalty=excluded.rms_penalty,
                   clip_norm=excluded.clip_norm, base_lr=excluded.base_lr, seeing_decay=excluded.seeing_decay,
                   drift_tolerance=excluded.drift_tolerance, sky_sqm_floor=excluded.sky_sqm_floor, status=excluded.status""",
                (r.version_id, r.focal_weight, r.afov_weight, r.pupil_weight, r.mag_weight, r.rms_penalty,
                 r.clip_norm, r.base_lr, r.seeing_decay, r.drift_tolerance, r.sky_sqm_floor, r.status, r.created_seq),
            )
            self._conn.commit()

    def fetch_rule_version(self, version_id: str | None = None) -> OpticRuleVersion | None:
        sql = "SELECT * FROM ephem_rule_versions WHERE status='active' ORDER BY created_seq DESC LIMIT 1" if version_id is None else "SELECT * FROM ephem_rule_versions WHERE version_id=?"
        with self._lock:
            row = self._conn.execute(sql, () if version_id is None else (version_id,)).fetchone()
            return OpticRuleVersion(**dict(row)) if row is not None else None

    def commit_batch_idempotent(self, rec: BatchCommitRecord) -> BatchCommitRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM ephem_batch_commits WHERE batch_id=? AND session_id=?", (rec.batch_id, rec.session_id)
            ).fetchone()
            if row is not None:
                if row["payload_digest"] != rec.payload_digest:
                    raise PayloadConflictError(f"Digest conflict for batch {rec.batch_id} in {rec.session_id}")
                return BatchCommitRecord(
                    row["batch_id"], row["session_id"], row["version_id"], row["payload_digest"],
                    int(row["sample_count"]), row["status"], row["quarantine_reason"], is_replay=True,
                )
            self._conn.execute(
                "INSERT INTO ephem_batch_commits VALUES (?,?,?,?,?,?,?,?)",
                (rec.batch_id, rec.session_id, rec.version_id, rec.payload_digest,
                 rec.sample_count, rec.status, rec.quarantine_reason, time.time()),
            )
            self._conn.commit()
            return rec

    def update_batch_status(self, batch_id: str, session_id: str, status: str, reason: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE ephem_batch_commits SET status=?, quarantine_reason=? WHERE batch_id=? AND session_id=?",
                (status, reason, batch_id, session_id),
            )
            self._conn.commit()
            return cur.rowcount

    def retract_non_target_batches(self, session_id: str, target_version: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE ephem_batch_commits SET status='retracted', quarantine_reason='version_rollback_isolation' WHERE session_id=? AND version_id!=? AND status='committed'",
                (session_id, target_version),
            )
            self._conn.commit()
            return cur.rowcount

    def save_checkpoint_optimistic(self, ckpt: RankCheckpoint, expected_rev: int | None) -> RankCheckpoint:
        now_ts, w_json = time.time(), json.dumps(list(ckpt.weight_vector))
        with self._lock:
            row = self._conn.execute("SELECT revision FROM ephem_rank_checkpoints WHERE session_id=?", (ckpt.session_id,)).fetchone()
            if row is None:
                if expected_rev not in (None, 0):
                    raise OptimisticLockError(f"No checkpoint yet for {ckpt.session_id}; expected rev {expected_rev}")
                new_rev = 1
                self._conn.execute("INSERT INTO ephem_rank_checkpoints VALUES (?,?,?,?,?,?,?,?,?)", (ckpt.session_id, ckpt.version_id, new_rev, ckpt.step_count, ckpt.valid_samples, w_json, ckpt.score_digest, ckpt.baseline_score, now_ts))
            else:
                cur_rev = int(row["revision"])
                if expected_rev is None or expected_rev != cur_rev:
                    raise OptimisticLockError(f"Stale revision for {ckpt.session_id}: expected {expected_rev}, actual {cur_rev}")
                new_rev = cur_rev + 1
                cur = self._conn.execute("UPDATE ephem_rank_checkpoints SET version_id=?, revision=?, step_count=?, valid_samples=?, weight_json=?, score_digest=?, baseline_score=?, updated_at=? WHERE session_id=? AND revision=?", (ckpt.version_id, new_rev, ckpt.step_count, ckpt.valid_samples, w_json, ckpt.score_digest, ckpt.baseline_score, now_ts, ckpt.session_id, cur_rev))
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Concurrent checkpoint write on {ckpt.session_id}")
            self._conn.commit()
            return RankCheckpoint(ckpt.session_id, ckpt.version_id, new_rev, ckpt.step_count, ckpt.valid_samples, ckpt.weight_vector, ckpt.score_digest, ckpt.baseline_score, now_ts)

    def fetch_checkpoint(self, session_id: str) -> RankCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ephem_rank_checkpoints WHERE session_id=?", (session_id,)).fetchone()
            if row is None:
                return None
            return RankCheckpoint(row["session_id"], row["version_id"], int(row["revision"]), int(row["step_count"]), int(row["valid_samples"]), tuple(float(v) for v in json.loads(row["weight_json"])), row["score_digest"], float(row["baseline_score"]), float(row["updated_at"]))

    def log_quarantine(self, e: QuarantineAuditEntry) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO ephem_quarantine_log (shard_id, session_id, version_id, sky_sqm_min, seeing_max, downweight_factor, reason, logged_at) VALUES (?,?,?,?,?,?,?,?)", (e.shard_id, e.session_id, e.version_id, e.sky_sqm_min, e.seeing_max, e.downweight_factor, e.reason, time.time()))
            self._conn.commit()

    def count_commits_by_status(self, session_id: str) -> dict[str, int]:
        counts = {"committed": 0, "quarantined": 0, "retracted": 0}
        with self._lock:
            for row in self._conn.execute("SELECT status, COUNT(*) AS cnt FROM ephem_batch_commits WHERE session_id=? GROUP BY status", (session_id,)).fetchall():
                counts[row["status"]] = int(row["cnt"])
        return counts

    def list_quarantines(self, session_id: str) -> list[QuarantineAuditEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM ephem_quarantine_log WHERE session_id=? ORDER BY id ASC", (session_id,)).fetchall()
            return [QuarantineAuditEntry(r["shard_id"], r["session_id"], r["version_id"], float(r["sky_sqm_min"]), float(r["seeing_max"]), float(r["downweight_factor"]), r["reason"]) for r in rows]
