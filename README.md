# Campus Helpdesk Ticket Router (ML Lifecycle Project)

Итоговый индивидуальный проект по дисциплине «Жизненный цикл ML и LLM моделей».

## 1. Задача, пользователь и выбранный путь

- **Задача**: автоматическая первичная маршрутизация текстовых обращений студентов и сотрудников в единый сервисдеск вуза по 4 очередям:
  - `it_access` (LMS, почта, Wi-Fi, VPN, 2FA, сброс пароля)
  - `billing_grants` (стипендии, оплата обучения, квитанции, договор, бухгалтерия)
  - `academic_docs` (справки, расписание, зачётка, пересдачи, академотпуск)
  - `campus_facility` (общежитие, пропуска, поломки в аудиториях, бронь переговорных)
- **Пользователь**: оператор первой линии и тикет-система сервисдеска.
- **Выход сервиса**: категория очереди, уверенность (`confidence`), флаг `needs_human_review` (если уверенность ниже `0.55`, заявка уходит на ручную проверку оператору), вероятности по классам, `request_id` и метаданные версии.
- **Выбранный путь реализации**: **Путь В** (компактная CPU ML-модель на `scikit-learn`). Не требует GPU, платных API и ключей, воспроизводится локально и в GitHub Actions.
- **Ограничения**: сервис работает только с короткими русскоязычными текстами длиной `5..1000` символов, не обрабатывает вложения и не генерирует текст ответа пользователю.

## 2. Архитектура и структура репозитория

```text
data/tickets_train.csv + eval/eval_cases.jsonl
   -> pipeline/prepare.py   (схема, проверка на PII, SHA-256)
   -> pipeline/train.py     (sklearn Pipeline, seed=42)
   -> pipeline/evaluate.py  (метрики, confusion matrix, MLflow run)
   -> pipeline/validate.py  (quality gate: PASS/FAIL)
   -> pipeline/publish.py   (MLflow Model Registry + release_manifest)
   -> app/main.py + Docker  (FastAPI, structured JSON logs, /metrics)
```

Основные каталоги:
- `data/`: учебный синтетический датасет `tickets_train.csv` (200 заявок, без PII) и `manifest.json` с SHA-256 хешами.
- `eval/`: версионированный набор `eval_cases.jsonl` (20 кейсов: 12 regular, 5 boundary, 3 invalid) и `rubric.md`.
- `configs/`: профили моделей `experiments.yaml` и заранее объявленные пороги `quality_gate.yaml`.
- `pipeline/`: модульные CLI-шаги (`prepare`, `train`, `evaluate`, `validate`, `publish`, `run`).
- `dags/`: Airflow DAG `helpdesk_lifecycle_dag.py`.
- `app/`: FastAPI-сервис, валидатор ввода, загрузчик модели и структурированное логирование.
- `tests/`: автотесты API, безопасности, pipeline/quality gate и DAG.
- `artifacts/`: сохранённые отчёты оценки, матрицы ошибок, логи Airflow, манифесты релизов, логи Docker/rollback и сводка мониторинга (без весов и секретов).
- `.github/workflows/ci.yml`: автоматический CI в GitHub Actions.

## 3. Требования к компьютеру

- Python `3.12` (проверено на `3.12.8`, Apple M1 8 GB RAM, а также в GitHub Actions на Ubuntu x86_64).
- Около 1 GB свободного места для `.venv` и Docker-образа; GPU и ключи API не нужны.
- Docker (локально проверено в OrbStack, контекст `orbstack`).

## 4. Установка с чистого клона

```bash
git clone https://github.com/Danil-Nikolaev/campus-helpdesk-ml-lifecycle.git
cd campus-helpdesk-ml-lifecycle

python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
```

Данные (`data/tickets_train.csv`, 28 KB) и eval-набор (`eval/eval_cases.jsonl`, 5 KB) версионируются прямо в Git. Веса моделей (`*.joblib`) в Git не коммитятся и создаются воспроизводимой командой pipeline ниже за ~2 секунды.

## 5. Запуск pipeline, оценки качества и MLflow

Пороги quality gate (`configs/quality_gate.yaml`, объявлены заранее):
- `macro_f1 >= 0.80`
- `min_class_f1 >= 0.65`
- `invalid_rejection_rate == 1.0`

Проверка блокировки `baseline` (ожидается ненулевой код возврата, шаг `publish` не выполняется):

```bash
python -m pipeline.run --profile baseline --run-id local_baseline
```

Выпуск предыдущей стабильной версии `stable_v1` (для демонстрации rollback) и целевой версии `candidate`:

```bash
python -m pipeline.run --profile stable_v1 --run-id local_v1 --alias previous
python -m pipeline.run --profile candidate --run-id local_v2 --alias production
```

Запуск отдельных шагов вручную без правки исходников:

```bash
python -m pipeline.prepare --run-dir runs/manual_check
python -m pipeline.train --run-dir runs/manual_check --profile candidate
python -m pipeline.evaluate --run-dir runs/manual_check
python -m pipeline.validate --run-dir runs/manual_check
python -m pipeline.publish --run-dir runs/manual_check --alias production
```

Просмотр экспериментов и Model Registry в MLflow UI (SQLite backend):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000
```

Основные результаты сравнения (подробный разбор ошибок в `artifacts/experiments/error_analysis.md`):

| Профиль | macro-F1 | Accuracy | min_class_f1 | Ошибок (из 17) | Gate | Registry |
|---|---:|---:|---:|---:|---|---|
| `baseline` (`1.0.0-baseline`) | 0.7827 | 0.7647 | 0.6667 | 4 | FAIL | не зарегистрирован |
| `stable_v1` (`1.1.0-stable`) | 0.8875 | 0.8824 | 0.7500 | 2 | PASS | v1 (`previous`) |
| `candidate` (`2.0.0-candidate`) | 0.9365 | 0.9412 | 0.8571 | 1 | PASS | v3 (`production`, повторный прогон v2) |

## 6. Запуск Airflow DAG

Для локального прогона DAG без конфликта зависимостей с основным окружением используется отдельное окружение `.venv_airflow`:

```bash
python3.12 -m venv .venv_airflow
.venv_airflow/bin/pip install "apache-airflow==2.10.4" \
  --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.4/constraints-3.12.txt"
.venv_airflow/bin/pip install -r requirements.txt

export AIRFLOW_HOME="$PWD/airflow_home"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"

.venv_airflow/bin/airflow db migrate
.venv_airflow/bin/airflow tasks list helpdesk_ml_lifecycle --tree
```

Запуск трёх проверочных сценариев через `airflow dags test` (без тяжёлого веб-сервера и планировщика):

```bash
# 1. Заблокированный запуск (baseline проваливает validate, publish получает upstream_failed)
.venv_airflow/bin/airflow dags test helpdesk_ml_lifecycle 2026-12-16 \
  --conf '{"profile":"baseline","run_tag":"baseline_blocked"}'

# 2. Успешный запуск (candidate проходит все 5 задач)
.venv_airflow/bin/airflow dags test helpdesk_ml_lifecycle 2026-12-17 \
  --conf '{"profile":"candidate","alias":"production","run_tag":"release_v2"}'

# 3. Повторный запуск (идемпотентность: метрики совпадают, артефакты не портятся)
.venv_airflow/bin/airflow dags test helpdesk_ml_lifecycle 2026-12-18 \
  --conf '{"profile":"candidate","alias":"production","run_tag":"release_v2"}'
```

Подтверждения всех прогонов лежат в `artifacts/airflow/airflow_runs_summary.json`, `artifacts/airflow/dag_tree.txt` и `artifacts/airflow/run_*.log`.

## 7. Запуск FastAPI-сервиса и примеры API

После прогона `pipeline.run --profile candidate`:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Проверка эндпоинтов:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -s http://127.0.0.1:8000/metrics

# Валидный запрос
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Не могу зайти в LMS, система просит сбросить пароль"}'

# Невалидный запрос (HTTP 422, модель не вызывается)
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "   "}'
```

Автоматический smoke-test:

```bash
python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --expected-release release_v2
```

## 8. Docker, выпуск и откат (Rollback)

Сначала убедитесь, что собраны оба артефакта (`stable_v1` и `candidate`) командами из раздела 5.

Сборка образов (используется лёгкий `requirements-service.txt`, размер ~410 MB, запуск под non-root `appuser`):

```bash
docker build --build-arg RELEASE_DIR=runtime_models/release_v1 -t helpdesk-router:v1 .
docker build --build-arg RELEASE_DIR=runtime_models/release_v2 -t helpdesk-router:v2 .
```

Выпуск `v2` и smoke-test:

```bash
docker run -d --name helpdesk-live --memory=512m --cpus=1 -p 8000:8000 helpdesk-router:v2
python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --expected-release release_v2
```

Откат на предыдущую стабильную версию `v1` с повторным smoke-test:

```bash
docker rm -f helpdesk-live
docker run -d --name helpdesk-live --memory=512m --cpus=1 -p 8000:8000 helpdesk-router:v1
python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --expected-release release_v1
```

Лог реального цикла `v2 -> rollback v1 -> restore v2` в OrbStack сохранён в `artifacts/releases/docker_release_and_rollback.log`.

## 9. Автотесты и GitHub Actions CI

Локальный запуск всех 16 тестов (API, безопасность и PII, quality gate, идемпотентность, DAG):

```bash
pytest -v
```

CI настроен в `.github/workflows/ci.yml` и запускается на каждый push/PR в `main`:
1. Проверяет отсутствие `.env` и шаблонов секретов в репозитории.
2. Проверяет, что `baseline` блокируется quality gate (ненулевой exit code).
3. Прогоняет `candidate` и проверяет статус `PASS`.
4. Запускает `pytest -v`.
5. Собирает Docker-образ и прогоняет `scripts/smoke_test.py` против живого контейнера.

## 10. Мониторинг, логи, ресурсы и безопасность

Генерация сводки по набору тестовых запросов:

```bash
python scripts/run_monitoring_sample.py
```

- **Логи**: каждый запрос пишет одну JSON-строку в stdout (и в `LOG_FILE_PATH`, если задан) с полями `timestamp`, `request_id`, `endpoint`, `status_code`, `latency_ms`, `release_id`, `model_version`, `mlflow_run_id`, `git_commit`, `input_chars`, `predicted_category`, `confidence`, `needs_human_review`, `error_code`. Сырой текст обращения и возможные PII пользователя в логи не пишутся (покрыто тестом `tests/test_security.py`).
- **Пороги реакции и отката**:
  - `low_confidence_rate > 0.25` за скользящее окно 100 запросов: предупреждение и разбор дрейфа формулировок; `> 0.40`: откат на `v1`.
  - Перекос предсказаний (> 60% заявок в одну очередь при базовом балансе ~25%): проверка сдвига входных данных.
  - Ошибки `5xx > 1%` или `p95 latency > 200 ms`: инцидент и откат контейнера на предыдущий тег `helpdesk-router:v1`.
- **Отложенная обратная связь (delayed ground truth)**: при закрытии тикета оператор фиксирует итоговую очередь в тикет-системе с привязкой к `request_id`. Раз в неделю выполняется join логов и закрытых тикетов по `request_id` для расчёта фактического `macro_f1` и доли переназначений (`override_rate > 15%` запускает пополнение датасета и переобучение).
- **Ресурсы и стоимость**: API и подписки = 0 руб.; обучение < 1 с на CPU; размер `model.joblib` = 391 KB; latency одного запроса в контейнере для `v2`: ~1.8-3.4 ms (`p95 = 1.38 ms` в batch-замере); потребление памяти контейнера = 82.9 MiB при лимите 512 MiB и 1 CPU.
- **Безопасность**: лимит входа `5..1000` символов, блокировка управляющих символов, null-байтов и инъекционных конструкций до вызова модели, 0 секретов и 0 реальных PII в репозитории.

## 11. Типичные сбои и решения

- `ModuleNotFoundError: No module named 'app'` при запуске `pytest`: убедитесь, что команда запускается из корня репозитория (где лежит `pyproject.toml`).
- `503 Service Unavailable` на `/health` или `/predict`: не собран файл `runtime_models/release_v2/model.joblib`. Запустите `python -m pipeline.run --profile candidate`.
- Конфликт `SQLAlchemy` с `mlflow==2.19.0`: используйте точные версии из `requirements.txt` (`SQLAlchemy==2.0.36`).
- Таймаут импорта Airflow DAG: все тяжёлые импорты (`sklearn`, `mlflow`, `matplotlib`) вынесены внутрь функций `task_*` в `dags/helpdesk_lifecycle_dag.py`.

## 12. Известные ограничения

- Модель обучена на компактном синтетическом датасете из 200 заявок, поэтому на редких смешанных формулировках (например, оплата общежития в `eval_14`) возможны ошибки, которые страхуются флагом `needs_human_review`.
- Поддерживаются только короткие русскоязычные тексты; английский язык и мультимодальные вложения не поддерживаются.
- Между отдельными процессами Python хеш файла `.joblib` может отличаться из-за `PYTHONHASHSEED` при сериализации словаря, при этом предсказания и метрики воспроизводятся точно (`macro_f1 = 0.9365`).
