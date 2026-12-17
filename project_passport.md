# Паспорт проекта: Campus Helpdesk Ticket Router

## 1. Общие сведения

- **Задача**: автоматическая первичная маршрутизация текстовых обращений студентов и сотрудников в сервисдеск вуза по 4 очередям (`it_access`, `billing_grants`, `academic_docs`, `campus_facility`) с оценкой уверенности и флагом `needs_human_review`.
- **Пользователь**: оператор первой линии и тикет-система сервисдеска.
- **Выбранный вариант реализации**: Путь В (компактная ML-модель на CPU, `scikit-learn`, полностью локально и бесплатно).
- **Текущая версия проекта**: `v2.0.0` (релиз сервиса `0.2.0`, релиз модели `release_v2`).

## 2. Репозиторий, версии и lineage

- **Репозиторий**: `https://github.com/Danil-Nikolaev/campus-helpdesk-ml-lifecycle`
- **Git commit прогонов / релизный тег**: `ef55a8b` / тег `v2.0.0`
- **Окружение**: Python `3.12.8`, `scikit-learn==1.5.2`, `fastapi==0.115.6`, `mlflow==2.19.0`, `SQLAlchemy==2.0.36`, `apache-airflow==2.10.4` (в `.venv_airflow`). Полный список в `requirements.txt`, `requirements-service.txt`, `requirements-airflow.txt`.
- **Данные (`data/tickets_train.csv`)**: версия `v1.0.0`, 200 строк (по 50 на класс), SHA-256 `ad5a585c856cbdb0ea55cd03116ef61de7af9a4ae0b911c8398a23301d754d2d` (`data/manifest.json`).
- **Eval-набор (`eval/eval_cases.jsonl`)**: версия `v1.0.0`, 20 кейсов (12 regular, 5 boundary, 3 invalid), SHA-256 `bf951eaee5f359c02a582a2450dc5f39bd3a5abfb5d0f91873ce9823595cbe88`, рубрика `eval/rubric.md`.
- **Модели, признаки и seed (`configs/experiments.yaml`, `seed=42`)**:
  - `baseline` (`1.0.0-baseline`, `tfidf_word_small_v1`): word unigrams (`max_features=45`, `min_df=3`) + `LogisticRegression(C=0.2)`.
  - `stable_v1` (`1.1.0-stable`, `tfidf_word_bigrams_v1`): word `(1,2)`-grams (`max_features=1500`, `sublinear_tf=True`) + `LogisticRegression(C=1.5, class_weight="balanced")`.
  - `candidate` (`2.0.0-candidate`, `tfidf_word_char_wb_v2`): `FeatureUnion` word `(1,2)`-grams (вес 0.5) + `char_wb (3,5)`-grams (вес 1.0) + `LogisticRegression(C=2.0, class_weight="balanced")`.
- **Восстановление происхождения по ответу API**: по полям `release_id`, `model_version`, `git_commit` и `request_id` из ответа `POST /predict` (и `GET /version`) находится манифест `artifacts/releases/release_v2_manifest.json`, из которого берутся `mlflow_run_id`, `registry_version`, `data_sha256`, `eval_sha256` и `model_sha256`.

## 3. Оценка качества и разбор ошибок

- **Главная метрика и пороги (`configs/quality_gate.yaml`, объявлены заранее)**:
  - `macro_f1 >= 0.80` (по 17 валидным кейсам)
  - `min_class_f1 >= 0.65`
  - `invalid_rejection_rate == 1.0` (по 3 невалидным кейсам)
- **Сравнение на одинаковом eval-наборе `v1.0.0`**:
  - `baseline`: `macro_f1 = 0.7827`, `accuracy = 0.7647`, `min_class_f1 = 0.6667`, `invalid_rejection_rate = 1.0`, ошибок 4 из 17 -> **FAIL (заблокирован gate)**.
  - `stable_v1`: `macro_f1 = 0.8875`, `accuracy = 0.8824`, `min_class_f1 = 0.7500`, `invalid_rejection_rate = 1.0`, ошибок 2 из 17 -> **PASS (`release_v1`)**.
  - `candidate`: `macro_f1 = 0.9365`, `accuracy = 0.9412`, `min_class_f1 = 0.8571`, `invalid_rejection_rate = 1.0`, ошибок 1 из 17 -> **PASS (`release_v2`)**.
- **Разобранные ошибки** (полный текст в `artifacts/experiments/error_analysis.md`):
  1. `eval_14` (остаётся у `candidate`): *"Заплатил за проживание в общежитии через банк, но в бухгалтерии долг за комнату всё ещё висит"* (`expected=billing_grants`, `predicted=campus_facility`, `confidence=0.4551`). Перетянули основы слов "общежит", "комнат", "прожив". Страховка сработала: выставлен флаг `needs_human_review=true`. План: добавить в train примеры про оплату общежития в `billing_grants`.
  2. `eval_13` (ошибка `baseline` и `stable_v1`, исправлена в `candidate`): *"В ЛМС нажимаю кнопку выгрузить справку об обучении, но открывается пустая страница с ошибкой 403"* (`expected=it_access`, word-модели предсказали `academic_docs`). Из-за падежа "ошибкой" word-словарь не сработал, а `char_wb` в `candidate` распознал основу "ошибк" и код `403`.
  3. Дополнительно разобран кейс `eval_04` в `baseline`, где узкий словарь потерял именительный падеж слова "стипендия".

## 4. MLflow и Model Registry

- **Tracking URI**: `sqlite:///mlflow.db` (локальные артефакты в `./mlartifacts`).
- **Experiment**: `helpdesk_ticket_routing` (ID `1`), сводка в `artifacts/experiments/mlflow_summary.json`.
- **Зафиксированные runs**:
  - `baseline` (blocked): `1ee78e394c0b4380b8e4f6ac656ef743` (`macro_f1=0.7827`, тег `quality_gate_status=FAIL`, `airflow_dag_run_id=manual__2026-12-16T00:00:00+00:00`).
  - `stable_v1` (previous): `4b93e04f96644758a3896efd39f8e52e` (`macro_f1=0.8875`, тег `quality_gate_status=PASS`, `airflow_dag_run_id=manual__2026-12-15T00:00:00+00:00`).
  - `candidate` (1-й выпуск): `4d997e9cef7449fb8dc85e8fbdc117e1` (`macro_f1=0.9365`, `airflow_dag_run_id=manual__2026-12-17T00:00:00+00:00`).
  - `candidate` (повторный выпуск, текущий prod): `d56b07f7f44a4d50a478ec7eff0bb3b4` (`macro_f1=0.9365`, `airflow_dag_run_id=manual__2026-12-18T00:00:00+00:00`).
- **Model Registry**: модель `helpdesk_ticket_router`:
  - Version `1` (alias `previous`) -> run `4b93e04f96644758a3896efd39f8e52e` (`release_v1`).
  - Version `3` (alias `production`) -> run `d56b07f7f44a4d50a478ec7eff0bb3b4` (`release_v2`).
- **Артефакты оценки**: `artifacts/experiments/{baseline,stable_v1,candidate}/{eval_report.json,gate_report.json,eval_predictions.jsonl,confusion_matrix.png}`.
- **Структурированный лог запросов с версией и run ID**: `artifacts/monitoring/requests_log.jsonl`.

## 5. Pipeline и Airflow

- **Шаги pipeline**: `prepare -> train -> evaluate -> validate -> publish` (`pipeline/prepare.py`, `train.py`, `evaluate.py`, `validate.py`, `publish.py`, обёртка `pipeline/run.py`). Все записи атомарны, `publish` перепроверяет `gate_report.status == "PASS"`.
- **Airflow DAG**: `helpdesk_ml_lifecycle` (`dags/helpdesk_lifecycle_dag.py`), `schedule=None`, `catchup=False`, `retries=0` на `validate`, в XCom передаются только пути к файлам.
- **Подтверждённые прогоны (`artifacts/airflow/airflow_runs_summary.json`, `dag_tree.txt`, `run_*.log`)**:
  - Успешный запуск (`manual__2026-12-17T00:00:00+00:00`, `candidate`): все 5 задач `success`.
  - Заблокированный запуск (`manual__2026-12-16T00:00:00+00:00`, `baseline`): `prepare/train/evaluate = success`, `validate = failed`, `publish = upstream_failed`.
  - Повторный запуск (`manual__2026-12-18T00:00:00+00:00`, `candidate`): все 5 задач `success`, `macro_f1 = 0.9365` совпал до 4-го знака, артефакты не испорчены.

## 6. Сервис, Docker, тесты и CI

- **FastAPI (`app/main.py`)**: `POST /predict`, `GET /health`, `GET /version`, `GET /metrics`. Конфиг из env (`.env.example`, `.env` в `.gitignore`). Невалидный ввод отклоняется с HTTP 422 до вызова модели, внутренние сбои возвращают контролируемый HTTP 500 без traceback.
- **Docker-образы (OrbStack, aarch64, `Dockerfile`)**:
  - `helpdesk-router:v1` (`245485322087`, 410 MB) -> `release_v1` (`1.1.0-stable`).
  - `helpdesk-router:v2` (`30581c752d95`, 410 MB) -> `release_v2` (`2.0.0-candidate`).
- **Smoke-test и откат**: проверены последовательно `v2` (`release_v2`) -> rollback `v1` (`release_v1`) -> restore `v2` (`release_v2`) через `scripts/smoke_test.py`. Полный лог в `artifacts/releases/docker_release_and_rollback.log`.
- **Тесты**: `pytest -v` (16 тестов в `tests/test_api.py`, `test_security.py`, `test_pipeline.py`, `test_dag.py`).
- **CI**: `.github/workflows/ci.yml` (проверка секретов, блокировка `baseline`, проход `candidate`, `pytest`, `docker build` + `smoke_test.py` без ключей и GPU).

## 7. Мониторинг, ресурсы, безопасность и откат

- **Сводка эксплуатации (`artifacts/monitoring/summary.json`, 14 запросов)**: 11 успешных (`200`), 3 отклонённых валидатором (`422`), 0 ошибок `5xx`, `low_confidence_rate = 0.3636` (из-за намеренно добавленных пограничных запросов), `p50 = 0.573 ms`, `p95 = 1.381 ms`, `max = 2.497 ms`.
- **Пороги реакции и отката**:
  - `low_confidence_rate > 25%` (окно 100 запросов): разбор дрейфа; `> 40%`: откат.
  - Перекос классов (`> 60%` в одну очередь): проверка входного потока.
  - `5xx > 1%` или `p95 latency > 200 ms`: инцидент и откат.
  - Отложенная обратная связь: еженедельный join логов и закрытых тикетов по `request_id`; при `override_rate > 15%` запускается дообучение и обновление eval.
- **Порядок отката (Rollback runbook)**:
  1. Остановить проблемный контейнер `docker rm -f helpdesk-live`.
  2. Запустить предыдущий тег `docker run -d --name helpdesk-live --memory=512m --cpus=1 -p 8000:8000 helpdesk-router:v1`.
  3. Проверить контракт `python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --expected-release release_v1`.
  4. Зафиксировать инцидент по `request_id` и разобрать расхождения на обновлённом eval-наборе.
- **Ресурсы и стоимость**: 0 руб. за API/подписки; обучение < 1 с на CPU; модель 391 KB; инференс для `v2`: 1.8-3.4 ms в Docker; RAM контейнера 82.9 MiB (лимит 512 MiB, 1 CPU).
- **Безопасность и данные**: синтетический датасет без реальных PII, 0 секретов в репо, лимит текста `5..1000` символов, блокировка управляющих символов и инъекций до вызова модели, сырой текст и PII не попадают в логи (подтверждено `tests/test_security.py`).
