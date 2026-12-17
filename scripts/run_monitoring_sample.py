"""Send a representative batch of requests and save structured logs and summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app.config import ServiceConfig
from app.main import create_app

SAMPLE_REQUESTS = [
    {"text": "Не могу авторизоваться в LMS после смены пароля"},
    {"text": "Пропал Wi-Fi в третьем корпусе на ноутбуке"},
    {"text": "Когда начислят повышенную академическую стипендию"},
    {"text": "Нужна квитанция на оплату обучения за второй семестр"},
    {"text": "Как заказать бумажную справку об обучении с печатью"},
    {"text": "В расписании исчезла пара по статистике в пятницу"},
    {"text": "Сломался проектор в аудитории 402"},
    {"text": "Размагнитился пропуск в корпус, турникет не пускает"},
    {"text": "В ЛМС нажимаю скачать справку, но выходит ошибка 403"},
    {"text": "Оплатил проживание в общежитии, но в бухгалтерии висит долг"},
    {"text": "   "},
    {"text": "'; DROP TABLE tickets; -- !!!"},
    {"text": "Очень длинная заявка " * 80},
    {"text": "Прошу проверить статус заявки, мой email test.user@example.com и телефон +79991234567"},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate monitoring log and summary artifacts")
    parser.add_argument("--model-path", type=Path, default=Path("runtime_models/release_v2/model.joblib"))
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=Path("runtime_models/release_v2/release_manifest.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/monitoring"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / "requests_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    cfg = ServiceConfig(
        app_env="monitoring_sample",
        service_version="0.2.0",
        model_path=args.model_path,
        release_manifest_path=args.manifest_path,
        confidence_threshold=0.55,
        max_text_length=1000,
        log_file_path=log_path,
    )
    app = create_app(config=cfg)

    with TestClient(app) as client:
        for item in SAMPLE_REQUESTS:
            client.post("/predict", json=item)
        summary = client.get("/metrics").json()
        version = client.get("/version").json()

    summary_payload = {
        "release_id": version["release_id"],
        "model_version": version["model_version"],
        "mlflow_run_id": version["mlflow_run_id"],
        "git_commit": version["git_commit"],
        "summary": summary,
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
