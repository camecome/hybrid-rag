# hybrid-rag

RAG-сервис для вопросов к документам: гибридный поиск E5 + BM25 и ответы Qwen со ссылками на источники. Доступен через CLI и Streamlit.

## Запуск

Из каталога репозитория:

```bash
docker compose up --build -d
```

Compose соберёт образы, скачает модели и запустит сервисы.
Проверить их состояние: `docker compose ps`.
GUI доступен на [localhost:8501](http://localhost:8501).

Остановить контейнеры:

```bash
docker compose stop
```

Запустить их снова:

```bash
docker compose start
```

Данные сохраняются. Команды выполняются из каталога репозитория.

### Запуск из готовых образов

Можно запустить готовые образы без клонирования репозитория и установки Python.
Этот вариант занимает те же порты 8000 и 8501, что и Compose.

Сначала скачайте образы и создайте сеть для обращения к контейнерам по именам:

```bash
docker pull camecome/hybrid-rag-app:0.1.4
docker pull camecome/hybrid-rag-e5:0.1.4
docker pull qdrant/qdrant:v1.20.3
docker pull ollama/ollama:0.40.21

docker network create rag-net
```

Хранилище векторов Qdrant:

```bash
docker run -d --name rag-qdrant \
  --network rag-net \
  -v rag-qdrant-data:/qdrant/storage \
  qdrant/qdrant:v1.20.3
```

Сервер Qwen через Ollama:

```bash
docker run -d --name rag-ollama \
  --network rag-net \
  -e OLLAMA_HOST=0.0.0.0:11434 \
  -e OLLAMA_NUM_PARALLEL=1 \
  -v rag-ollama-data:/root/.ollama \
  ollama/ollama:0.40.21
```

Сервер эмбеддингов E5:

```bash
docker run -d --name rag-e5 \
  --network rag-net \
  -v rag-model-cache:/cache \
  camecome/hybrid-rag-e5:0.1.4

docker logs -f rag-e5
```

При первом запуске E5 скачает модель. Дождитесь `Application startup complete.`

Контейнер приложения с открытой оболочкой:

```bash
docker run -it --name rag-app \
  --network rag-net \
  -p 127.0.0.1:8000:8000 \
  -p 127.0.0.1:8501:8501 \
  -v rag-app-data:/data \
  -v rag-model-cache:/cache \
  -e QDRANT_URL=http://rag-qdrant:6333 \
  -e E5_BASE_URL=http://rag-e5:8001/v1 \
  -e OLLAMA_BASE_URL=http://rag-ollama:11434/v1 \
  -e RAG_API_URL=http://127.0.0.1:8000 \
  camecome/hybrid-rag-app:0.1.4 bash
```

Следующие команды выполняются внутри контейнера. Подготовка Qwen:

```bash
poetry run python -m hybrid_rag.inference.ollama_setup
```

Запуск worker для индексации и API для CLI и GUI:

```bash
poetry run rag-worker > /tmp/worker.log 2>&1 &
poetry run rag-api --host=0.0.0.0 > /tmp/api.log 2>&1 &

tail -n 30 /tmp/worker.log
tail -n 30 /tmp/api.log
```

После запуска в логах появятся `worker_started` и `Application startup complete.`
соответственно.

Запуск GUI на [localhost:8501](http://localhost:8501):

```bash
poetry run streamlit run hybrid_rag/ui/app.py --server.address=0.0.0.0
```

Терминал должен оставаться открытым. Данные и модели хранятся в Docker-томах (`-v`).
Для повторного запуска: `docker start rag-qdrant rag-ollama rag-e5`,
затем `docker start -ai rag-app` и команды запуска worker, API и GUI.

## Использование

В GUI перетащите файлы или папку и нажмите «Проиндексировать».
После статуса `Completed` можно задавать вопросы. Источники раскрываются под ответом.

Для работы через CLI выполните в другом терминале:

```bash
docker cp ./docs rag-app:/data/docs
docker exec -it rag-app bash
```

Для Compose: `docker compose cp ./docs api:/data/docs`
и `docker compose exec api bash`.

Индексация и вопрос внутри контейнера:

```bash
poetry run rag index /data/docs --wait=True --timeout=7200
poetry run rag ask "О чём эти документы?"
```

`rag index` принимает файл или папку с вложенными каталогами.
С `--wait=True` команда ждёт окончания индексации, без него возвращает ID задачи.
Посмотреть задачи: `poetry run rag status`.

`rag ask` выводит ответ и источники. По умолчанию используется `hybrid`;
для отдельных поисков есть `--mode=vector` и `--mode=bm25`.

Корпус общий для CLI и GUI: загрузить документы можно через любой из интерфейсов.

## Архитектура

```mermaid
flowchart TD
    UI["Streamlit / CLI"] <-->|HTTP| API["FastAPI"]
    API <--> DB[("SQLite: задачи и документы")]
    DB <--> W["Worker: чтение и чанкинг"]
    W -->|тексты чанков| E5["E5: сервер эмбеддингов"]
    W -->|векторы и тексты| Q[("Qdrant")]
    W -->|тексты| B["BM25Plus"]
    API --> R["Поиск и RRF"]
    R --> E5
    R --> Q
    R --> B
    R -->|фрагменты| P["Промпт: вопрос и источники"]
    P -->|HTTP| L["Ollama / Qwen"]
    L -->|ответ с цитатами| API
```

### Индексация

FastAPI сохраняет файлы и возвращает `202 Accepted` с ID задачи.
Индексация вынесена в отдельный worker, чтобы API не ждал её завершения.
Worker берёт задачи из SQLite; там же хранятся статусы, прогресс и сведения
о документах и версиях индекса. Это состояние общее для CLI и GUI
и сохраняется после перезапуска, если сохранён том с данными.

Для каждого формата есть загрузчик, который извлекает текст и делит его по заголовкам.
Длинные разделы разбиваются на чанки: по умолчанию до 400 токенов с перекрытием 50.

Для эмбеддингов используется `intfloat/multilingual-e5-small`, размерность — 384.
Векторы, тексты и метаданные хранятся в Qdrant. На тех же текстах строится BM25.
Версия корпуса публикуется после подготовки обоих индексов: поиск всегда
работает с согласованными данными.

### Гибридный поиск

Векторный поиск использует E5 и косинусную близость в Qdrant.
Для точных совпадений слов добавлен `BM25Plus` из `rank-bm25`.
Его токенизация приводит заголовок и текст к нижнему регистру, сохраняет
`snake_case` и разбивает `numpy.reshape` на два термина. Лемматизации
и удаления стоп-слов нет.

Каждый поиск возвращает до 20 кандидатов. RRF складывает для чанка
$1 / (60 + r)$ по спискам, где он встретился; $r$ — позиция, начиная с 1.
После слияния остаются пять лучших чанков. Нормировать исходные скоры
BM25 и векторного поиска при таком слиянии не нужно.

### Генерация ответа

Промпт собирается из Jinja2-шаблона, вопроса и найденных фрагментов.
Qwen2.5-1.5B запускается через Ollama с OpenAI-совместимым HTTP API.
E5 тоже работает как отдельный HTTP-сервис. Окно Qwen — 8192 токена,
из них 512 зарезервированы под ответ.

В промпте задано отвечать по источникам и ссылаться на них как `[1]`, `[2]`.
Код проверяет номера ссылок и сопоставляет их с фрагментами.
При пустой выдаче сервис сообщает об отсутствии информации без вызова Qwen.

## Оценка качества

Для оценки взяты [40 размеченных вопросов](hybrid_rag/evaluation/datasets/python_docs.json)
и 404 страницы документации Python 3.15.2. Язык вопросов и документов — английский.

Recall@5 считается как доля вопросов, у которых эталонный фрагмент целиком попал
хотя бы в один из пяти найденных чанков. Для каждого размера чанка оба режима
проверялись на одной версии корпуса.

| Размер чанка, токены | Перекрытие | Чанков | Recall@5: vector | Recall@5: hybrid |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 16 | 22 044 | 0.375 | 0.475 |
| 256 | 32 | 11 234 | 0.600 | 0.625 |
| 480 | 60 | 6 737 | 0.575 | 0.775 |

Запуск оценки из окружения разработки при работающих API и worker:

```bash
poetry run python -m hybrid_rag.evaluation.corpus
poetry run rag evaluate
```

Для готового корпуса нужна только вторая команда. Отчёты записываются
в `data/evaluation/results/`.

## Конфигурация

Адреса сервисов задаются переменными окружения `QDRANT_URL`, `E5_BASE_URL`,
`OLLAMA_BASE_URL` и `RAG_API_URL`. `RAG_DATA_DIR` задаёт папку с документами,
SQLite-базой и кешем BM25 (`/data` в Docker).

Размер чанка и перекрытие: `RAG_CHUNK_TOKENS=400`, `RAG_OVERLAP_TOKENS=50`.
Окно Qwen и резерв ответа: `QWEN_CONTEXT_WINDOW=8192`, `QWEN_MAX_ANSWER_TOKENS=512`.

## Структура проекта

```text
hybrid_rag/
├── ingest/       # Чтение документов и чанкинг
├── index/        # E5-клиент, Qdrant, BM25 и RRF
├── rag/          # Промпт, вызов Qwen и цитаты
├── inference/    # Сервер E5 и настройка Ollama
├── storage/      # SQLite и загруженные файлы
├── jobs/         # Очередь и worker индексации
├── api/          # FastAPI
├── client/       # Общий HTTP-клиент для CLI и GUI
├── cli/          # Команды Fire
├── ui/           # Streamlit
├── evaluation/   # Набор вопросов и оценка поиска
└── tests/        # Модульные и интеграционные тесты
```

## Разработка

Для разработки нужны Conda и Poetry 2.3.2, для теста загрузки папок в браузере —
Node.js 20+. Установка зависимостей и запуск проверок из каталога репозитория:

```bash
conda create -n hybrid-rag python=3.13.12 pip -y
conda activate hybrid-rag
poetry config virtualenvs.create false --local
poetry install --with dev,inference
poetry run pre-commit install
poetry run pre-commit run -a
```

Тесты отдельно: `poetry run pytest --cov`.

JSON-логи: `docker compose logs -f api worker`. При ручном запуске логи лежат
в `/tmp/api.log` и `/tmp/worker.log` внутри `rag-app`.

## Известные ограничения

Истории диалога нет: каждый вопрос обрабатывается независимо, включая переходы
между GUI и CLI.

Из PDF извлекается только текстовый слой. Изображения не обрабатываются,
OCR не поддерживается.

Qwen может ошибаться и ссылаться на фрагмент, который не подтверждает ответ.
Если поиск вернул источники без нужной информации, отказ зависит от модели.
