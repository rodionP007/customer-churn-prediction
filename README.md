# Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-ML-FFCC00?style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-MLOps-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![MinIO](https://img.shields.io/badge/MinIO-S3-C72E49?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Monitoring-E6522C?style=flat-square&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-Dashboards-F46800?style=flat-square&logo=grafana&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-Testing-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

[![CI](https://github.com/rodionP007/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/rodionP007/customer-churn-prediction/actions/workflows/ci.yml)

End-to-end ML-проект для прогнозирования оттока клиентов телекоммуникационной компании. Реализован полный цикл от анализа данных и подбора модели до версионирования, предоставления предсказаний через REST API, автоматических тестов и мониторинга сервиса.

**Основной акцент — ML Engineering и воспроизводимость:** исследовательский код преобразован в модульный Python-проект, модель зарегистрирована в MLflow, инфраструктура контейнеризирована, а конфигурация мониторинга хранится в Git.

## Результаты модели

Финальная модель — CatBoost с предобработкой в Scikit-learn Pipeline и порогом классификации **0.33**, выбранным по F1 на out-of-fold предсказаниях обучающей выборки.

| Метрика | Test |
|---|---:|
| ROC-AUC | **0.8474** |
| Average Precision (AP) | **0.6706** |
| F1 | 0.6283 |
| Recall | 0.7299 |
| Precision | 0.5515 |
| Accuracy | 0.7708 |

Тестовая выборка — 1 409 клиентов. Матрица ошибок при пороге 0.33:

| Фактический класс | Прогноз 0 | Прогноз 1 |
|---|---:|---:|
| 0 — не ушёл | 813 | 222 |
| 1 — ушёл | 101 | 273 |

На пятифолдовой кросс-валидации CatBoost достиг ROC-AUC 0.8501. Снижение порога с 0.50 до 0.33 на OOF-предсказаниях повысило Recall с 0.5171 до 0.7271 и F1 с 0.5852 до 0.6405 ценой снижения Precision. Такой компромисс подходит для сценария, где пропустить потенциальный отток дороже, чем дополнительно связаться с частью лояльных клиентов.

В учебном бизнес-сценарии (ценность удержания 500 у. е., стоимость контакта 50 у. е., вероятность успешного удержания 30%) ожидаемый результат на тестовой выборке составил 16 200 у. е., ROI — 65.45%, lift — 2.08. Это расчёт при заданных допущениях, а не измеренный эффект реальной кампании.

## Архитектура

```mermaid
flowchart LR
    Train["Training Pipeline<br/>Scikit-learn + CatBoost"]
    Client["REST API Client"]

    subgraph Docker["Docker Compose"]
        MLflow["MLflow<br/>Tracking & Model Registry"]
        PostgreSQL[("PostgreSQL")]
        MinIO[("MinIO")]
        API["FastAPI<br/>Model Inference"]
        Prometheus["Prometheus"]
        Grafana["Grafana"]

        MLflow --> PostgreSQL
        MLflow --> MinIO
        API -->|Load model| MLflow
        Prometheus -->|Scrape metrics| API
        Grafana -->|PromQL| Prometheus
    end

    Train -->|Log model and metrics| MLflow
    Client -->|HTTP requests| API
```

**Обучение:** Python-скрипт выполняет предобработку, обучает CatBoost, сохраняет локальный артефакт и логирует результаты в MLflow. PostgreSQL хранит метаданные экспериментов и реестра моделей; MinIO — файлы моделей и другие артефакты.

**Развёртывание:** FastAPI при запуске получает версию модели по алиасу `champion` из MLflow Model Registry и загружает эту конкретную версию в память через `lifespan`. Запросы к API используют уже загруженный pipeline; для каждого предсказания повторной загрузки не требуется.

**Мониторинг:** Prometheus каждые 15 секунд опрашивает `/metrics` FastAPI. Grafana выполняет запросы к Prometheus и отображает показатели на дашборде, который загружается автоматически через provisioning.

**CI:** GitHub Actions устанавливает зависимости и запускает pytest в Linux-окружении при push и pull request в `main`. Автоматическое развёртывание (CD) не реализовано.

## ML-исследование

Данные — [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7 043 клиента, целевой признак `Churn`. Стратифицированное разбиение 80/20 (5 634 / 1 409), `random_state=42`.

Основные этапы:

- **EDA:** анализ пропусков, дисбаланса классов, числовых и категориальных признаков; статистические проверки гипотез (Mann–Whitney U, χ²).
- **Baseline:** DummyClassifier и Logistic Regression.
- **Modeling:** сравнение Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM и CatBoost на стратифицированной 5-fold CV.
- **Ablation study:** исследование вклада признаков; в итоговой конфигурации исключён `PhoneService`.
- **Подбор гиперпараметров:** RandomizedSearchCV с основной метрикой ROC-AUC.
- **Предобработка:** преобразование `TotalCharges` в число, обработка новых клиентов с `tenure=0`, StandardScaler и OneHotEncoder. Итоговая модель использует 18 исходных признаков и 29 преобразованных.
- **Evaluation:** ROC/PR-кривые, OOF-подбор порога, отдельная тестовая выборка, confusion matrix, сценарная бизнес-оценка и SHAP.

Исследовательские ноутбуки находятся в `notebooks/`, параметры выбранной модели — в `reports/best_model_config.json`. Предобработка включена в обученный pipeline и используется при инференсе.

## Структура проекта

```text
customer-churn-prediction/
├── notebooks/                     # EDA, baseline, modeling, evaluation
├── data/raw/                      # Исходный датасет (подготовить локально)
├── reports/
│   └── best_model_config.json     # Конфигурация выбранной модели
├── src/
│   ├── config.py                  # Пути, признаки, настройки
│   ├── preprocessing.py           # Предобработка
│   ├── train.py                   # Обучение и оценка
│   ├── predict.py                 # Инференс и проверка признаков
│   ├── tracking.py                # Логирование в MLflow
│   ├── model.py                   # MLflow PyFunc-обёртка
│   ├── registry.py                # Model Registry
│   └── visualization.py           # Графики оценки модели
├── api/
│   ├── main.py                    # FastAPI и жизненный цикл модели
│   ├── schemas.py                 # Pydantic-схемы
│   └── metrics.py                 # ML-метрики для Prometheus
├── docker/
│   ├── api/Dockerfile
│   ├── mlflow/Dockerfile
│   ├── minio/Dockerfile
│   ├── prometheus/prometheus.yml
│   └── grafana/
│       ├── dashboards/
│       └── provisioning/
├── tests/                         # Unit-тесты и тесты API
├── docs/architecture.png
├── .github/workflows/ci.yml         # Непрерывная интеграция
├── predict.py                      # Локальный CSV-инференс
├── registry.py                     # CLI для реестра моделей
├── compose.yaml
├── requirements.txt               # Исследование и обучение
├── requirements-api.txt           # Runtime-зависимости API
├── requirements-dev.txt           # Зависимости тестирования
├── pytest.ini
└── .env.example
```

## Запуск

### 1. Подготовка окружения

Требуются Python 3.11, Git, Docker с Docker Compose, работающий Docker Engine (Linux-контейнеры).

Команды ниже приведены для Windows PowerShell; выполняются из корня репозитория.

```powershell
git clone https://github.com/rodionP007/customer-churn-prediction.git
cd customer-churn-prediction

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
```

Для обучения подготовьте файл `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (см. ссылку на датасет выше).

Создайте локальный `.env` на основе шаблона:

```powershell
Copy-Item .env.example .env
```

Заполните переменные PostgreSQL, MinIO, MLflow и Grafana. Для первого локального запуска задайте собственные пароли и имя бакета (например, `mlflow`). Используйте значения портов из шаблона; инструкции ниже предполагают 5000 для MLflow и 9101 для консоли MinIO. Текущая конфигурация формирует PostgreSQL URI из переменных окружения, поэтому для локальной демонстрации выбирайте длинный пароль без специальных символов URL, либо обеспечьте корректное URL-кодирование пароля. Не публикуйте `.env` в Git.

### 2. Первичный запуск инфраструктуры

На чистом окружении требуется подготовить хранилище и модель **до запуска FastAPI**, поскольку приложение загружает модель при старте.

```powershell
docker volume create minio_data
docker compose config --quiet
docker compose up -d postgres minio mlflow
docker compose ps
```

Том `minio_data` объявлен external. Его нужно создать один раз, если он ещё не существует. MinIO собирается из исходников через Dockerfile проекта; первая сборка может занять несколько минут и требует доступа к GitHub, Docker Hub и зависимостям Go.

1. Откройте [консоль MinIO](http://127.0.0.1:9101), войдите с учётными данными из `.env`.
2. Создайте бакет с именем из `MINIO_BUCKET` (если он отсутствует).
3. Убедитесь, что [MLflow](http://127.0.0.1:5000) доступен, а контейнер MLflow имеет статус healthy.

### 3. Обучение и регистрация модели

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m src.train
```

Скрипт обучает pipeline, оценивает модель, сохраняет локальный joblib-артефакт и логирует модель, параметры, метрики и файлы в MLflow.

В интерфейсе MLflow найдите залогированную модель из успешного запуска и её Model URI (в формате `models:/m-...`).

На новом окружении зарегистрируйте модель под именем `customer_churn_model` и назначьте полученной версии алиас `champion`. Для этого можно использовать интерфейс MLflow либо CLI проекта:

```powershell
python registry.py --help
```

Альтернативно через Python API MLflow (подставьте фактический URI модели):

```powershell
$uri = "models:/m-REPLACE_WITH_MODEL_ID"
python -c "import mlflow, sys; from mlflow import MlflowClient; v = mlflow.register_model(sys.argv[1], 'customer_churn_model'); MlflowClient().set_registered_model_alias('customer_churn_model', 'champion', v.version); print(v.version)" $uri
```

На уже настроенном окружении этот этап пропускается, если подходящая версия уже зарегистрирована и имеет алиас `champion`. Не переназначайте алиас без проверки новой модели.

### 4. Запуск всех сервисов

```powershell
docker compose up -d
docker compose ps
```

Подождите загрузки модели: FastAPI переходит в рабочее состояние после успешной инициализации через MLflow. При необходимости:

```powershell
docker compose logs --tail=50 api
```

После начальной настройки повторное развёртывание локальной инфраструктуры выполняется одной командой `docker compose up -d`; существующие тома сохраняют данные.

| Сервис | Адрес на хосте по умолчанию |
|---|---|
| FastAPI / Swagger | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| MLflow | [http://127.0.0.1:5000](http://127.0.0.1:5000) |
| MinIO Console | [http://127.0.0.1:9101](http://127.0.0.1:9101) |
| MinIO S3 API | http://127.0.0.1:9100 |
| Prometheus | [http://127.0.0.1:9090](http://127.0.0.1:9090) |
| Grafana | [http://127.0.0.1:3000](http://127.0.0.1:3000) |

Внутри Compose сервисы взаимодействуют по именам (`mlflow:5000`, `postgres:5432`, `minio:9000`, `api:8000`, `prometheus:9090`). PostgreSQL не опубликован на хосте.

Для остановки без удаления данных:

```powershell
docker compose stop
```

Не используйте `docker compose down -v`, если нужно сохранить метаданные, модели, историю метрик и настройки Grafana.

## REST API

| Метод | Эндпоинт | Назначение |
|---|---|---|
| GET | `/health` | Проверка доступности API |
| GET | `/model/info` | Имя и версия загруженной модели |
| POST | `/predict` | Предсказание для одного клиента |
| POST | `/predict/batch` | Предсказания для 1–1 000 клиентов |
| GET | `/metrics` | Метрики Prometheus |

Пример запроса к `POST /predict` (через Swagger или HTTP-клиент):

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 1,
  "MultipleLines": "No phone service",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85,
  "TotalCharges": 29.85
}
```

Пример ответа (вероятность зависит от версии модели):

```json
{
  "churn_probability": 0.708291,
  "prediction": 1
}
```

Пакетный эндпоинт принимает несколько клиентов за один запрос. Точный формат тела запроса и ответа описан в Swagger UI (/docs). Один пакет обрабатывается одним вызовом модели.

Входные данные проверяются Pydantic (типы и ограничения допустимых значений). Некорректные запросы возвращают HTTP 422, внутренние ошибки инференса — HTTP 500 с общим сообщением. Логи содержат технические сведения о запросах и времени выполнения, без намеренного логирования входных признаков клиентов. Для применения новой версии модели после изменения алиаса требуется перезапуск API.

Локальный CSV-инференс (после создания joblib-артефакта):

```powershell
python predict.py data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Мониторинг

Дашборд **Customer Churn — Model Monitoring** доступен в папке **ML Monitoring** Grafana. Вход: `admin`, пароль — из `GRAFANA_ADMIN_PASSWORD` при первичной инициализации.

| Панель | Что отслеживается |
|---|---|
| API Status | Успешность опроса API через Prometheus |
| Total Predictions | Количество обработанных клиентов с запуска API |
| Prediction Request Rate | Интенсивность запросов к эндпоинтам инференса |
| P95 Inference Latency | Приближённый 95-й перцентиль длительности вызовов модели |
| Prediction Distribution | Распределение предсказанных классов |
| Server Error Rate | Доля HTTP 5xx |
| API Memory Usage | Память процесса API |

HTTP-метрики собираются через `prometheus-fastapi-instrumentator`. Собственные ML-метрики:
`churn_predictions_total` (метка `prediction` принимает значения `"0"` или `"1"`) и `churn_inference_duration_seconds` (гистограмма).
Prometheus хранит историю в именованном томе; источник данных и дашборд Grafana задаются файлами в `docker/grafana/`. Счётчики приложения сбрасываются при перезапуске процесса; для оценки изменения за период используются функции PromQL `rate()` и `increase()`.

Дашборд характеризует работоспособность и нагрузку сервиса, но не измеряет качество модели на новых клиентах без фактических меток.

## Тестирование и CI

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

Тесты покрывают предобработку, инференс, Pydantic-валидацию и эндпоинты API.

Fixtures, Mock и patch позволяют проводить unit/API-тесты без PostgreSQL, MinIO, запущенного MLflow и реальной модели. GitHub Actions повторяет эти тесты в Linux при изменениях в основной ветке. Статус последнего запуска отображает CI badge.

## Технологии

| Область | Стек |
|---|---|
| Data Science | Pandas, NumPy, Scikit-learn, CatBoost, XGBoost, LightGBM, SciPy, Statsmodels, SHAP |
| Experiment tracking и registry | MLflow, PostgreSQL, MinIO |
| Model serving | FastAPI, Pydantic, Uvicorn |
| Инфраструктура | Docker, Docker Compose, переменные окружения, healthchecks |
| Тестирование и CI | pytest, unittest.mock, GitHub Actions |
| Мониторинг | Prometheus, PromQL, Grafana |

## Ограничения

- Используется исторический статический датасет. В исследовании EDA проводился на полном наборе; подбор модели и порога использовал одну схему CV. Результаты не заменяют внешнюю или временную валидацию.
- Бизнес-метрики являются сценарными, SHAP описывает влияние признаков на предсказания модели, а не доказывает причинность.
- Инфраструктура предназначена для локальной демонстрации. Не реализованы внешняя аутентификация API, TLS, автоматический деплой, переобучение, Data Drift, Concept Drift и контроль фактического качества модели в эксплуатации.
- Автоматические тесты изолируют сервис от инфраструктуры. Полная установка из пустого окружения и сквозное интеграционное тестирование требуют отдельной проверки.
- Загружайте только доверенные joblib/MLflow-модели: десериализация таких артефактов может выполнять код.

**Назначение проекта:** демонстрация практических навыков разработки и сопровождения ML-сервиса — от исследования и обучения модели до тестирования, контейнеризации и наблюдаемости.
