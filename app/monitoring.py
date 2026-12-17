"""Structured JSON request logging (no raw text/PII) and in-memory metrics."""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


class ServiceMonitor:
    def __init__(self, log_file_path: Path | None = None) -> None:
        self.log_file_path = log_file_path
        self.latencies_ms: list[float] = []
        self.status_counts: Counter[int] = Counter()
        self.category_counts: Counter[str] = Counter()
        self.low_confidence_total: int = 0
        self.predict_ok_total: int = 0

        self.logger = logging.getLogger("helpdesk_service")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        if not self.logger.handlers:
            stream_handler = logging.StreamHandler(sys.stdout)
            stream_handler.setFormatter(logging.Formatter("%(message)s"))
            self.logger.addHandler(stream_handler)

    def record_request(
        self,
        *,
        request_id: str,
        endpoint: str,
        status_code: int,
        latency_ms: float,
        manifest: dict[str, Any] | None,
        input_chars: int = 0,
        predicted_category: str | None = None,
        confidence: float | None = None,
        needs_human_review: bool | None = None,
        error_code: str | None = None,
    ) -> dict[str, Any]:
        meta = manifest or {}
        event = {
            "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "request_id": request_id,
            "endpoint": endpoint,
            "status_code": status_code,
            "latency_ms": round(latency_ms, 3),
            "release_id": meta.get("release_id", "unknown"),
            "model_version": meta.get("model_version", "unknown"),
            "mlflow_run_id": meta.get("mlflow_run_id", "unknown"),
            "git_commit": meta.get("git_commit", "unknown"),
            "input_chars": input_chars,
            "predicted_category": predicted_category,
            "confidence": confidence,
            "needs_human_review": needs_human_review,
            "error_code": error_code,
        }

        self.latencies_ms.append(latency_ms)
        self.status_counts[status_code] += 1
        if endpoint == "/predict" and status_code == 200 and predicted_category:
            self.predict_ok_total += 1
            self.category_counts[predicted_category] += 1
            if needs_human_review:
                self.low_confidence_total += 1

        line = json.dumps(event, ensure_ascii=False)
        self.logger.info(line)
        if self.log_file_path is not None:
            self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        return event

    def summary(self) -> dict[str, Any]:
        total = sum(self.status_counts.values())
        err_4xx = sum(cnt for code, cnt in self.status_counts.items() if 400 <= code < 500)
        err_5xx = sum(cnt for code, cnt in self.status_counts.items() if code >= 500)
        p50 = round(float(np.percentile(self.latencies_ms, 50)), 3) if self.latencies_ms else 0.0
        p95 = round(float(np.percentile(self.latencies_ms, 95)), 3) if self.latencies_ms else 0.0
        max_ms = round(float(max(self.latencies_ms)), 3) if self.latencies_ms else 0.0
        low_conf_rate = (
            round(self.low_confidence_total / self.predict_ok_total, 4)
            if self.predict_ok_total
            else 0.0
        )
        return {
            "requests_total": total,
            "predict_ok_total": self.predict_ok_total,
            "errors_4xx": err_4xx,
            "errors_5xx": err_5xx,
            "low_confidence_total": self.low_confidence_total,
            "low_confidence_rate": low_conf_rate,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
            "latency_max_ms": max_ms,
            "category_distribution": dict(self.category_counts),
        }
