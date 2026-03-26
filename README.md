# QA-бот по Python-документации

QA-бот с RAG-архитектурой, отвечающий на вопросы по Python-документации. Качество оценивается через Ragas-метрики с автоматическими quality gates в CI.

## Архитектура

```
Вопрос → TF-IDF Retriever → Top-3 чанка → GPT-4o-mini → Ответ
```

- **Retriever**: TF-IDF (scikit-learn) по 15 чанкам Python-документации
- **LLM**: GPT-4o-mini через OpenAI-совместимый API (polza.ai)
- **Оценка**: Ragas-метрики через pytest

## Метрики качества

| Метрика | Описание | Порог |
|---------|----------|-------|
| **Faithfulness** | Фактическая согласованность ответа с контекстом (антигаллюцинации) | >= 0.7 |
| **Answer Relevancy** | Релевантность ответа заданному вопросу | >= 0.7 |
| **Context Recall** | Полнота найденного контекста относительно эталона | >= 0.7 |

## Локальный запуск

### Установка

```bash
pip install -e ".[dev]"
```

### Настройка

```bash
cp .env.example .env
# Заполните POLZA_API_KEY
```

### Запуск тестов

```bash
pytest tests/test_ragas.py -v
```

Результаты сохраняются в `results/ragas_results.json`.

## CI/CD (GitLab)

Пайплайн запускает Ragas-тесты при каждом push. Падает, если любая метрика ниже порога 0.7.

Настройка: добавьте `POLZA_API_KEY` в Settings → CI/CD → Variables.

## Структура проекта

```
├── src/
│   ├── config.py       # Конфигурация (API, пороги)
│   ├── retriever.py    # TF-IDF retriever
│   └── qa_bot.py       # QA-бот
├── data/
│   └── python_docs.json # Контекстные чанки
├── tests/
│   ├── goldens.json    # 15 golden-тестов
│   ├── conftest.py     # pytest-фикстуры
│   └── test_ragas.py   # Ragas-тесты
└── results/            # Результаты оценки (JSON)
```