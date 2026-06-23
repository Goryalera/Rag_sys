# Financial RAG — вопросы по годовым финансовым отчётам

RAG-система для ответов на вопросы по годовым финансовым отчётам компаний.
За основу взят датасет **FinQA**: фрагменты отчётов (таблицы + текстовый контекст)
готовятся в документы, разбиваются семантическим chunking-ом, индексируются в
**OpenSearch** и используются для генерации ответов через **GigaChat 2 Max**.

Извлечение — **гибридное**: dense-эмбеддинги (BGE-M3) + BM25 sparse-retrieval в
OpenSearch, слияние результатов через RRF, переранжирование **BGE-reranker**-ом и
техника **HyDE** для повышения релевантности. Поддерживается фильтрация документов
по компании, году, теме и роли. Качество измеряется на **RAGAS** и retrieval-метриках
(Hit@5, MRR, no-answer accuracy).

---

## Архитектура

```
              ┌──────────────────────── ingestion ────────────────────────┐
 raw_docs ──► loaders ──► SemanticChunker ──► DenseEmbedder ──► OpenSearchStore
 (FinQA .txt)                (BGE-M3)            (BGE-M3)        dense + BM25 index
              └────────────────────────────────────────────────────────────┘

              ┌──────────────────────── retrieval ────────────────────────┐
 question ──► HyDE (GigaChat) ─┐
                               ├─► DenseEmbedder ─► OpenSearchStore.hybrid_search
              metadata filters ┘                    (kNN dense + BM25 → RRF)
                                                            │
                                                            ▼
                                                     BGEReranker ──► top-k chunks
              └────────────────────────────────────────────────────────────┘

 top-k chunks + question ──► AnswerGenerator (GigaChat 2 Max) ──► ответ + источники
```

### Структура проекта

```
financial_rag/                 # основной пакет
├── config.py                  # конфигурация из переменных окружения (.env)
├── schemas.py                 # dataclasses: Document, Chunk, RetrievedChunk, RAGAnswer
├── utils.py                   # JSON I/O, форматирование источников
├── ingestion/                 # подготовка и индексация
│   ├── loaders.py             # загрузка PDF/DOCX/TXT/HTML + парсинг метаданных FinQA
│   ├── chunking.py            # SemanticChunker — семантический chunking
│   ├── embeddings.py          # DenseEmbedder (BGE-M3, кэш модели)
│   └── pipeline.py            # IngestionPipeline: load → chunk → embed → index
├── indexing/
│   └── opensearch_store.py    # OpenSearchStore: dense (kNN) + BM25 + RRF hybrid
├── retrieval/                 # поиск
│   ├── filters.py             # фильтры по компании / году / теме / роли
│   ├── hyde.py                # HyDEGenerator (GigaChat)
│   ├── reranker.py            # BGEReranker (cross-encoder)
│   └── pipeline.py            # RetrieverPipeline — весь поиск целиком
├── generation/                # генерация ответов
│   ├── gigachat_client.py     # GigaChatClient — обёртка над GigaChat 2 Max
│   ├── prompts.py             # системный промпт, шаблоны ответа и HyDE
│   └── generator.py           # AnswerGenerator
├── evaluation/                # оценка качества
│   ├── metrics.py             # Hit@K, MRR, no-answer
│   └── evaluator.py           # Evaluator: RAGAS + retrieval-метрики
└── ui/
    └── streamlit_app.py       # интерактивный интерфейс Streamlit

scripts/
├── prepare_finqa.py           # подготовка подвыборки FinQA → документы + eval-датасет
├── ingest.py                  # запуск индексации
└── evaluate.py                # запуск оценки

data/
├── raw_docs/                  # подготовленные фрагменты отчётов (.txt)
├── eval_dataset.csv           # вопросы для оценки
└── processed/                 # манифесты, summary, результаты RAGAS

Dockerfile                     # образ приложения (Streamlit + пайплайн)
docker-compose.yml             # OpenSearch + приложение
pyproject.toml                 # установка пакета (pip install -e .)
```

---

## Установка

```bash
cp .env.example .env               # затем заполните GIGACHAT_CREDENTIALS
```

Дальше есть два пути: всё в Docker или локальное окружение.

### Вариант A — Docker (рекомендуется)

В репозитории есть `Dockerfile` и `docker-compose.yml`. Compose поднимает два сервиса:
**OpenSearch** (single-node, с kNN) и **app** (Streamlit-интерфейс), уже связанные
между собой по сети (`OPENSEARCH_HOST=opensearch`). Ключ GigaChat подхватывается из
вашего `.env`.

```bash
docker compose up -d --build          # поднять OpenSearch + приложение
docker compose run --rm app python scripts/ingest.py   # один раз: индексация
# UI доступен на http://localhost:8501
```

Оценка качества:

```bash
docker compose run --rm app python scripts/evaluate.py
```

Только OpenSearch (если приложение хотите запускать локально):

```bash
docker compose up -d opensearch
```

### Вариант B — локальное окружение

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .                   # делает пакет financial_rag импортируемым отовсюду
```

OpenSearch при этом всё равно нужен — поднимите его через `docker compose up -d
opensearch` (или свой инстанс) и укажите в `.env`:

```text
OPENSEARCH_HOST=localhost
OPENSEARCH_PORT=9200
```

В `.env` укажите как минимум `GIGACHAT_CREDENTIALS` (ключ авторизации GigaChat).
Полный список переменных — в `.env.example`.

---

## Использование

### 1. Подготовка данных FinQA

Положите исходные файлы FinQA в `data/`: `train.json`, `dev.json`, `test.json`,
затем выполните:

```bash
python scripts/prepare_finqa.py
```

Скрипт отбирает сбалансированную по темам подвыборку target/distractor-документов и
создаёт:

- `data/raw_docs/*.txt` — фрагменты отчётов с метаданными (компания, год, тема, роль);
- `data/eval_dataset.csv` — вопросы (включая no-answer) для оценки;
- `data/processed/finqa_financial_{manifest,summary,targets,distractors}.json`.

> Готовые `data/raw_docs/` и `data/eval_dataset.csv` уже лежат в репозитории, так что
> этот шаг можно пропустить.

### 2. Индексация в OpenSearch

```bash
python scripts/ingest.py
```

Загружает документы из `data/raw_docs`, делает семантический chunking, считает
dense-эмбеддинги (BGE-M3) и индексирует чанки в OpenSearch. Поле `text`
индексируется анализатором для **BM25**, поле `dense_vector` — как `knn_vector`
(HNSW, cosine) для dense-поиска.

### 3. Интерфейс Streamlit

```bash
streamlit run financial_rag/ui/streamlit_app.py
```

В интерфейсе можно задать вопрос и отфильтровать документы по теме, компании, году
и роли. В ответе показываются источники с rerank-скором.

### 4. Оценка качества

```bash
python scripts/evaluate.py
```

Прогоняет весь пайплайн по `data/eval_dataset.csv` и считает:

- **Retrieval:** `retrieval_hit_at_5`, `retrieval_mrr`, `no_answer_accuracy`;
- **Generation (RAGAS):** `faithfulness`, `answer_relevancy`.

Результаты сохраняются в `data/processed/ragas_results.json`.

---

## Как реализованы пункты резюме

| Пункт резюме | Где в коде |
| --- | --- |
| Подготовка документов из FinQA | `scripts/prepare_finqa.py`, `ingestion/loaders.py` |
| Семантический chunking | `ingestion/chunking.py` (`SemanticChunker`) |
| Индексация на OpenSearch | `indexing/opensearch_store.py`, `ingestion/pipeline.py` |
| Генерация через GigaChat 2 Max | `generation/gigachat_client.py`, `generation/generator.py` |
| Гибридный поиск: dense + BM25 в OpenSearch | `indexing/opensearch_store.py` (`hybrid_search`, RRF) |
| Переранжирование BGE-reranker | `retrieval/reranker.py` (`BGEReranker`) |
| HyDE | `retrieval/hyde.py`, `generation/prompts.py` |
| Фильтрация по компании / году / теме / роли | `retrieval/filters.py` + filters в `opensearch_store.py` |
| Интерфейс Streamlit | `financial_rag/ui/streamlit_app.py` |
| Оценка на RAGAS + Hit@5 / MRR / no-answer | `evaluation/evaluator.py`, `evaluation/metrics.py` |

---

## Конфигурация

Все параметры читаются из переменных окружения (см. `financial_rag/config.py` и
`.env.example`): модели эмбеддингов и reranker-а, порог семантического chunking-а,
лимиты извлечения (`INITIAL_RETRIEVAL_LIMIT`, `FINAL_TOP_K`), коэффициент RRF,
включение HyDE (`USE_HYDE`), параметры генерации и подключения к OpenSearch /
GigaChat.
```
