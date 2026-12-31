"""SQLite time-series store for longitudinal RuView RF occupancy, breathing, and event history."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import threading
import time
from typing import List, Optional


class HistoryStore:
    """Thread-safe SQLite store (pure stdlib) for downsampled RF metrics and discrete events."""

    def __init__(self, db_path: Path, sample_interval_s: float = 1.5) -> None:
        self.db_path = db_path
        self.sample_interval_s = sample_interval_s
        self._last_sample_ts = 0.0
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS telemetry_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    present INTEGER NOT NULL,
                    presence_score REAL NOT NULL,
                    motion_index REAL NOT NULL,
                    breathing_bpm REAL,
                    pose TEXT NOT NULL,
                    active_zone TEXT,
                    target_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_tel_ts ON telemetry_samples(ts);

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evt_ts ON events(ts);
                """
            )
            self._conn.commit()

    def maybe_record_telemetry(self, telemetry: dict, force: bool = False) -> bool:
        now = float(telemetry.get("ts", time.time()))
        if not force and (now - self._last_sample_ts) < self.sample_interval_s:
            return False
        self._last_sample_ts = now
        targets = telemetry.get("targets") or []
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO telemetry_samples
                (ts, present, presence_score, motion_index, breathing_bpm, pose, active_zone, target_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    1 if telemetry.get("present") else 0,
                    float(telemetry.get("presence_score", 0.0)),
                    float(telemetry.get("motion_index", 0.0)),
                    telemetry.get("breathing_bpm"),
                    str(telemetry.get("pose", "empty")),
                    str(telemetry.get("active_zone", "Clear")),
                    len(targets),
                ),
            )
            self._conn.commit()
        return True

    def record_event(self, event: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events (ts, kind, severity, message) VALUES (?, ?, ?, ?)",
                (
                    float(event.get("ts", time.time())),
                    str(event.get("kind", "info")),
                    str(event.get("severity", "info")),
                    str(event.get("message", "")),
                ),
            )
            self._conn.commit()

    def get_telemetry(self, minutes: int = 15, limit: int = 180) -> List[dict]:
        cutoff = time.time() - max(1, minutes) * 60
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, present, presence_score, motion_index, breathing_bpm, pose, active_zone, target_count
                FROM telemetry_samples
                WHERE ts >= ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                (cutoff, max(10, min(1000, limit))),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_events(self, limit: int = 40) -> List[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT ts, kind, severity, message FROM events ORDER BY ts DESC LIMIT ?",
                (max(1, min(200, limit)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self, minutes: int = 60) -> dict:
        cutoff = time.time() - max(1, minutes) * 60
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS samples,
                    AVG(present) AS occupancy_ratio,
                    AVG(CASE WHEN breathing_bpm IS NOT NULL THEN breathing_bpm END) AS avg_bpm,
                    MAX(motion_index) AS peak_motion
                FROM telemetry_samples
                WHERE ts >= ?
                """,
                (cutoff,),
            ).fetchone()
            falls = self._conn.execute(
                "SELECT COUNT(*) AS fall_count FROM events WHERE ts >= ? AND kind = 'fall'",
                (cutoff,),
            ).fetchone()
        samples = int(row["samples"] or 0)
        return {
            "window_minutes": minutes,
            "samples": samples,
            "occupancy_pct": round(float(row["occupancy_ratio"] or 0.0) * 100.0, 1),
            "avg_bpm": round(float(row["avg_bpm"]), 1) if row["avg_bpm"] is not None else None,
            "peak_motion": round(float(row["peak_motion"] or 0.0), 2),
            "fall_alerts": int(falls["fall_count"] or 0),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
