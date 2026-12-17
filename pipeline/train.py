"""Step 2: train scikit-learn text classification pipeline for a selected profile."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from pipeline.common import (
    DEFAULT_EXPERIMENTS_CONFIG,
    atomic_write_json,
    load_json,
    load_yaml,
    sha256_file,
    utc_now_iso,
)


def build_pipeline(profile_cfg: dict[str, Any], seed: int) -> Pipeline:
    vec_cfg = profile_cfg["vectorizer"]
    clf_cfg = profile_cfg["classifier"]
    vec_type = vec_cfg["type"]

    if vec_type == "word_only":
        features = TfidfVectorizer(
            analyzer="word",
            lowercase=True,
            ngram_range=tuple(vec_cfg["ngram_range"]),
            max_features=vec_cfg.get("max_features"),
            min_df=vec_cfg.get("min_df", 1),
            sublinear_tf=vec_cfg.get("sublinear_tf", False),
        )
    elif vec_type == "char_only":
        features = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=True,
            ngram_range=tuple(vec_cfg["char_ngram_range"]),
            min_df=vec_cfg.get("char_min_df", 2),
            sublinear_tf=vec_cfg.get("sublinear_tf", True),
        )
    elif vec_type == "word_plus_char":
        features = FeatureUnion(
            [
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        analyzer="word",
                        lowercase=True,
                        ngram_range=tuple(vec_cfg["word_ngram_range"]),
                        min_df=vec_cfg.get("word_min_df", 1),
                        sublinear_tf=vec_cfg.get("sublinear_tf", True),
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        lowercase=True,
                        ngram_range=tuple(vec_cfg["char_ngram_range"]),
                        min_df=vec_cfg.get("char_min_df", 2),
                        sublinear_tf=vec_cfg.get("sublinear_tf", True),
                    ),
                ),
            ],
            transformer_weights={
                "word_tfidf": float(vec_cfg.get("word_weight", 1.0)),
                "char_tfidf": float(vec_cfg.get("char_weight", 1.0)),
            },
        )
    else:
        raise ValueError(f"Unsupported vectorizer type: {vec_type}")

    classifier = LogisticRegression(
        C=float(clf_cfg["C"]),
        max_iter=int(clf_cfg["max_iter"]),
        class_weight=clf_cfg.get("class_weight"),
        random_state=seed,
    )

    return Pipeline([("features", features), ("classifier", classifier)])


def _atomic_dump_model(model: Pipeline, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_", suffix=".joblib")
    os.close(fd)
    try:
        joblib.dump(model, tmp_name)
        os.replace(tmp_name, dest)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def run_train(
    run_dir: Path,
    profile: str,
    config_path: Path = DEFAULT_EXPERIMENTS_CONFIG,
) -> Path:
    prepared = load_json(run_dir / "prepared_manifest.json")
    cfg = load_yaml(config_path)
    if profile not in cfg["profiles"]:
        raise ValueError(f"Unknown profile '{profile}'. Available: {sorted(cfg['profiles'])}")

    seed = int(cfg["seed"])
    profile_cfg = cfg["profiles"][profile]
    df = pd.read_csv(prepared["train_path"])

    model = build_pipeline(profile_cfg, seed=seed)
    started = perf_counter()
    model.fit(df["text"].astype(str).tolist(), df["category"].astype(str).tolist())
    train_ms = round((perf_counter() - started) * 1000, 2)

    model_path = run_dir / "model.joblib"
    _atomic_dump_model(model, model_path)

    meta = {
        "trained_at": utc_now_iso(),
        "profile": profile,
        "model_version": profile_cfg["model_version"],
        "release_id": profile_cfg["release_id"],
        "feature_version": profile_cfg["feature_version"],
        "description": profile_cfg["description"],
        "seed": seed,
        "confidence_threshold": float(cfg["confidence_threshold"]),
        "vectorizer": profile_cfg["vectorizer"],
        "classifier": profile_cfg["classifier"],
        "model_path": str(model_path.resolve()),
        "model_sha256": sha256_file(model_path),
        "model_size_kb": round(model_path.stat().st_size / 1024, 2),
        "train_duration_ms": train_ms,
        "train_rows": int(len(df)),
        "classes": [str(c) for c in model.classes_],
    }

    meta_path = run_dir / "train_meta.json"
    atomic_write_json(meta_path, meta)
    return meta_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ticket routing model")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--profile", type=str, required=True, choices=["baseline", "stable_v1", "candidate"])
    parser.add_argument("--config-path", type=Path, default=DEFAULT_EXPERIMENTS_CONFIG)
    args = parser.parse_args()

    out = run_train(run_dir=args.run_dir, profile=args.profile, config_path=args.config_path)
    print(f"Train metadata saved to {out}")


if __name__ == "__main__":
    main()
