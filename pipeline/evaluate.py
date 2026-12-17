"""Step 3: evaluate model on versioned eval set and log run/artifacts to MLflow."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from app.validation import validate_ticket_text
from pipeline.common import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_TRACKING_URI,
    PROJECT_ROOT,
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    utc_now_iso,
)


def _save_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    out_path: Path,
    title: str,
) -> list[list[int]]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Истинная очередь",
        xlabel="Предсказанная очередь",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm.tolist()


def run_evaluate(
    run_dir: Path,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    airflow_dag_run_id: str | None = None,
) -> Path:
    prepared = load_json(run_dir / "prepared_manifest.json")
    train_meta = load_json(run_dir / "train_meta.json")
    model = joblib.load(train_meta["model_path"])
    classes: list[str] = [str(c) for c in model.classes_]
    conf_threshold = float(train_meta["confidence_threshold"])

    eval_rows = [
        json.loads(line)
        for line in Path(prepared["eval_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    y_true: list[str] = []
    y_pred: list[str] = []
    predictions_log: list[dict[str, Any]] = []
    invalid_total = 0
    invalid_rejected = 0
    latencies_ms: list[float] = []

    for row in eval_rows:
        started = perf_counter()
        val = validate_ticket_text(row["text"])
        if row["case_type"] == "invalid":
            invalid_total += 1
            if not val.is_valid:
                invalid_rejected += 1
            predictions_log.append(
                {
                    "id": row["id"],
                    "case_type": row["case_type"],
                    "expected_category": row["expected_category"],
                    "predicted_category": "REJECTED" if not val.is_valid else "PASSED_UNEXPECTEDLY",
                    "correct": not val.is_valid,
                    "error_code": val.error_code,
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                }
            )
            continue

        if not val.is_valid:
            pred_label = "REJECTED"
            confidence = 0.0
            probs_map = {c: 0.0 for c in classes}
            needs_review = True
        else:
            probs = model.predict_proba([val.cleaned_text])[0]
            best_idx = int(np.argmax(probs))
            pred_label = classes[best_idx]
            confidence = round(float(probs[best_idx]), 4)
            probs_map = {c: round(float(p), 4) for c, p in zip(classes, probs)}
            needs_review = confidence < conf_threshold

        latency = round((perf_counter() - started) * 1000, 3)
        latencies_ms.append(latency)
        y_true.append(row["expected_category"])
        y_pred.append(pred_label)

        predictions_log.append(
            {
                "id": row["id"],
                "case_type": row["case_type"],
                "text": row["text"],
                "expected_category": row["expected_category"],
                "predicted_category": pred_label,
                "confidence": confidence,
                "needs_human_review": needs_review,
                "probabilities": probs_map,
                "correct": pred_label == row["expected_category"],
                "latency_ms": latency,
                "notes": row.get("notes", ""),
            }
        )

    macro_f1 = round(float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)), 4)
    accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
    per_class_scores = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    per_class_f1 = {c: round(float(s), 4) for c, s in zip(classes, per_class_scores)}
    min_class_f1 = round(min(per_class_f1.values()), 4)
    invalid_rejection_rate = round(invalid_rejected / invalid_total, 4) if invalid_total else 1.0

    cm_path = run_dir / "confusion_matrix.png"
    cm_matrix = _save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        labels=classes,
        out_path=cm_path,
        title=f"Confusion Matrix ({train_meta['profile']}, macro-F1={macro_f1:.3f})",
    )

    predictions_path = run_dir / "eval_predictions.jsonl"
    atomic_write_jsonl(predictions_path, predictions_log)

    errors = [
        p
        for p in predictions_log
        if p["case_type"] != "invalid" and not p["correct"]
    ]

    report: dict[str, Any] = {
        "evaluated_at": utc_now_iso(),
        "profile": train_meta["profile"],
        "model_version": train_meta["model_version"],
        "release_id": train_meta["release_id"],
        "feature_version": train_meta["feature_version"],
        "git_commit": prepared["git_commit"],
        "data_version": prepared["data_version"],
        "data_sha256": prepared["train_sha256"],
        "eval_version": prepared["eval_version"],
        "eval_sha256": prepared["eval_sha256"],
        "model_sha256": train_meta["model_sha256"],
        "seed": train_meta["seed"],
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "metrics": {
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "min_class_f1": min_class_f1,
            "invalid_rejection_rate": invalid_rejection_rate,
            "valid_cases": len(y_true),
            "invalid_cases": invalid_total,
            "errors_count": len(errors),
            "avg_inference_ms": round(float(np.mean(latencies_ms)), 3) if latencies_ms else 0.0,
            "p95_inference_ms": round(float(np.percentile(latencies_ms, 95)), 3) if latencies_ms else 0.0,
        },
        "per_class_f1": per_class_f1,
        "classes": classes,
        "confusion_matrix": cm_matrix,
        "error_cases": [
            {
                "id": e["id"],
                "case_type": e["case_type"],
                "expected": e["expected_category"],
                "predicted": e["predicted_category"],
                "confidence": e["confidence"],
                "needs_human_review": e["needs_human_review"],
                "text": e["text"],
            }
            for e in errors
        ],
    }

    report_path = run_dir / "eval_report.json"
    atomic_write_json(report_path, report)

    # Log experiment run to MLflow (SQLite backend supports Model Registry)
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    exp_name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT_NAME
    mlflow.set_tracking_uri(uri)
    artifact_root = (PROJECT_ROOT / "mlartifacts").resolve().as_uri()
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=artifact_root)
    mlflow.set_experiment(exp_name)

    with mlflow.start_run(run_name=f"{train_meta['profile']}_{prepared['git_commit']}") as run:
        mlflow.set_tags(
            {
                "git_commit": prepared["git_commit"],
                "data_version": prepared["data_version"],
                "data_sha256": prepared["train_sha256"][:16],
                "eval_version": prepared["eval_version"],
                "eval_sha256": prepared["eval_sha256"][:16],
                "model_profile": train_meta["profile"],
                "model_version": train_meta["model_version"],
                "feature_version": train_meta["feature_version"],
                "release_id": train_meta["release_id"],
                "airflow_dag_run_id": airflow_dag_run_id or os.getenv("AIRFLOW_CTX_DAG_RUN_ID", "cli_manual"),
            }
        )
        mlflow.log_params(
            {
                "profile": train_meta["profile"],
                "feature_version": train_meta["feature_version"],
                "vectorizer_type": train_meta["vectorizer"]["type"],
                "classifier_type": train_meta["classifier"]["type"],
                "classifier_C": train_meta["classifier"]["C"],
                "class_weight": str(train_meta["classifier"].get("class_weight")),
                "seed": train_meta["seed"],
                "confidence_threshold": conf_threshold,
            }
        )
        mlflow.log_metrics(
            {
                "macro_f1": macro_f1,
                "accuracy": accuracy,
                "min_class_f1": min_class_f1,
                "invalid_rejection_rate": invalid_rejection_rate,
                "errors_count": float(len(errors)),
                "avg_inference_ms": report["metrics"]["avg_inference_ms"],
                "model_size_kb": float(train_meta["model_size_kb"]),
                **{f"f1_{cls}": val for cls, val in per_class_f1.items()},
            }
        )
        mlflow.log_artifact(str(report_path), artifact_path="evaluation")
        mlflow.log_artifact(str(predictions_path), artifact_path="evaluation")
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=mlflow.models.infer_signature(
                ["Не могу войти в LMS после смены пароля"],
                model.predict(["Не могу войти в LMS после смены пароля"]),
            ),
        )

        stored_uri = uri
        prefix = f"sqlite:///{PROJECT_ROOT.resolve()}/"
        if stored_uri.startswith(prefix):
            stored_uri = "sqlite:///" + stored_uri.removeprefix(prefix)

        report["mlflow_tracking_uri"] = stored_uri
        report["mlflow_experiment_name"] = exp_name
        report["mlflow_experiment_id"] = run.info.experiment_id
        report["mlflow_run_id"] = run.info.run_id
        atomic_write_json(report_path, report)

    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained model and log to MLflow")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--experiment-name", type=str, default=None)
    parser.add_argument("--airflow-dag-run-id", type=str, default=None)
    args = parser.parse_args()

    out = run_evaluate(
        run_dir=args.run_dir,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        airflow_dag_run_id=args.airflow_dag_run_id,
    )
    report = load_json(out)
    print(
        f"Eval done [{report['profile']}]: macro_f1={report['metrics']['macro_f1']} "
        f"accuracy={report['metrics']['accuracy']} min_class_f1={report['metrics']['min_class_f1']} "
        f"mlflow_run_id={report['mlflow_run_id']}"
    )


if __name__ == "__main__":
    main()
