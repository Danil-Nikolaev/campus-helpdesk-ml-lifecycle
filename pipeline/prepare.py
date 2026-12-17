"""Step 1: validate dataset/eval integrity, check PII patterns and record hashes."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.common import (
    DEFAULT_DATA_MANIFEST,
    DEFAULT_EVAL_DATA,
    DEFAULT_EXPERIMENTS_CONFIG,
    DEFAULT_TRAIN_DATA,
    atomic_write_json,
    get_git_commit,
    load_json,
    load_yaml,
    sha256_file,
    utc_now_iso,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(\+7|8)\s*[\(\-]?\d{3}[\)\-]?\s*\d{3}[\-\s]?\d{2}[\-\s]?\d{2}")


def _check_no_pii(texts: list[str], source_name: str) -> None:
    for idx, text in enumerate(texts):
        if _EMAIL_RE.search(text) or _PHONE_RE.search(text):
            raise ValueError(f"Detected PII-like pattern in {source_name} at row {idx}")


def run_prepare(
    run_dir: Path,
    train_path: Path = DEFAULT_TRAIN_DATA,
    eval_path: Path = DEFAULT_EVAL_DATA,
    manifest_path: Path = DEFAULT_DATA_MANIFEST,
    config_path: Path = DEFAULT_EXPERIMENTS_CONFIG,
) -> Path:
    cfg = load_yaml(config_path)
    allowed_classes = set(cfg["classes"])
    manifest = load_json(manifest_path)

    train_sha = sha256_file(train_path)
    eval_sha = sha256_file(eval_path)
    if train_sha != manifest["train_sha256"]:
        raise ValueError("Train dataset SHA-256 mismatch against data/manifest.json")
    if eval_sha != manifest["eval_sha256"]:
        raise ValueError("Eval dataset SHA-256 mismatch against data/manifest.json")

    df = pd.read_csv(train_path)
    required_cols = {"id", "text", "category"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Train CSV must contain columns {sorted(required_cols)}")
    if df[["id", "text", "category"]].isna().any().any():
        raise ValueError("Train CSV contains null values")

    unknown_train = set(df["category"].unique()) - allowed_classes
    if unknown_train:
        raise ValueError(f"Unknown categories in train CSV: {sorted(unknown_train)}")

    train_texts = [str(t).strip() for t in df["text"].tolist()]
    _check_no_pii(train_texts, "tickets_train.csv")

    eval_rows = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_valid_texts = []
    for row in eval_rows:
        for field in ("id", "case_type", "text", "expected_category"):
            if field not in row:
                raise ValueError(f"Missing field '{field}' in eval case {row}")
        if row["case_type"] != "invalid":
            if row["expected_category"] not in allowed_classes:
                raise ValueError(f"Unknown category in eval case {row['id']}")
            eval_valid_texts.append(str(row["text"]).strip())

    _check_no_pii(eval_valid_texts, "eval_cases.jsonl")

    overlap = set(t.casefold() for t in train_texts) & set(t.casefold() for t in eval_valid_texts)
    if overlap:
        raise ValueError(f"Data leakage detected: {len(overlap)} overlapping texts in train and eval")

    prepared: dict[str, Any] = {
        "prepared_at": utc_now_iso(),
        "git_commit": get_git_commit(),
        "data_version": manifest["data_version"],
        "eval_version": manifest["eval_version"],
        "train_path": str(train_path.resolve()),
        "eval_path": str(eval_path.resolve()),
        "train_sha256": train_sha,
        "eval_sha256": eval_sha,
        "train_rows": int(len(df)),
        "eval_total_cases": len(eval_rows),
        "eval_valid_cases": sum(1 for r in eval_rows if r["case_type"] != "invalid"),
        "eval_invalid_cases": sum(1 for r in eval_rows if r["case_type"] == "invalid"),
        "classes": sorted(allowed_classes),
        "pii_check": "passed",
    }

    output_path = run_dir / "prepared_manifest.json"
    atomic_write_json(output_path, prepared)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate train/eval datasets")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_DATA)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_DATA_MANIFEST)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    args = parser.parse_args()

    out = run_prepare(
        run_dir=args.run_dir,
        train_path=args.train_path,
        eval_path=args.eval_path,
        manifest_path=args.manifest_path,
        config_path=args.config_path,
    )
    print(f"Prepared manifest saved to {out}")


if __name__ == "__main__":
    main()
