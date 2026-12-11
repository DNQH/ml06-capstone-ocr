"""
Lưu log thời gian chạy thực tế (Detection / Recognition latency) vào SQLite
để thống kê P50, P95 latency và lịch sử dự đoán trên giao diện web.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


DEFAULT_DB_PATH = Path("reports/inference_logs.db")


class InferenceMonitor:
    """Lightweight SQLite-backed telemetry store for live inference monitoring."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
        except sqlite3.OperationalError:
            self.db_path = Path("/tmp/inference_logs.db")
            self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    pipeline_mode TEXT NOT NULL,
                    image_name TEXT,
                    status TEXT NOT NULL,
                    num_text_regions INTEGER NOT NULL,
                    num_scene_objects INTEGER NOT NULL,
                    avg_confidence REAL NOT NULL,
                    detection_ms REAL NOT NULL,
                    recognition_ms REAL NOT NULL,
                    total_ms REAL NOT NULL,
                    error_message TEXT
                )
                """
            )
            conn.commit()

    def log_event(
        self,
        pipeline_mode: str,
        status: str,
        num_text_regions: int = 0,
        num_scene_objects: int = 0,
        avg_confidence: float = 0.0,
        detection_ms: float = 0.0,
        recognition_ms: float = 0.0,
        total_ms: float = 0.0,
        image_name: str = "uploaded_image",
        error_message: Optional[str] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO inference_events (
                    timestamp_utc, pipeline_mode, image_name, status,
                    num_text_regions, num_scene_objects, avg_confidence,
                    detection_ms, recognition_ms, total_ms, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    pipeline_mode,
                    image_name,
                    status,
                    int(num_text_regions),
                    int(num_scene_objects),
                    round(float(avg_confidence), 4),
                    round(float(detection_ms), 2),
                    round(float(recognition_ms), 2),
                    round(float(total_ms), 2),
                    error_message,
                ),
            )
            conn.commit()

    def get_summary_metrics(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM inference_events ORDER BY id DESC LIMIT 500"
            ).fetchall()

        if not rows:
            return {
                "total_requests": 0,
                "success_rate_pct": 100.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "mean_latency_ms": 0.0,
                "avg_confidence": 0.0,
                "recent_events": [],
            }

        total_reqs = len(rows)
        ok_rows = [r for r in rows if r["status"] == "OK"]
        success_rate = (len(ok_rows) / float(total_reqs)) * 100.0
        latencies = np.array([float(r["total_ms"]) for r in ok_rows] or [0.0])
        confs = [
            float(r["avg_confidence"])
            for r in ok_rows
            if float(r["avg_confidence"]) > 0.0
        ]

        return {
            "total_requests": total_reqs,
            "success_rate_pct": round(success_rate, 2),
            "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "avg_confidence": round(float(np.mean(confs)) if confs else 0.0, 4),
            "recent_events": [dict(r) for r in rows[:25]],
        }
