import json
import os
from datetime import datetime

import pytest
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextRecall

from src.config import POLZA_API_KEY, BASE_URL, MODEL
from src.qa_bot import QABot


@pytest.fixture(scope="session")
def llm():
    client = AsyncOpenAI(api_key=POLZA_API_KEY, base_url=BASE_URL)
    return llm_factory(MODEL, provider="openai", client=client)


@pytest.fixture(scope="session")
def embeddings():
    client = AsyncOpenAI(api_key=POLZA_API_KEY, base_url=BASE_URL)
    return embedding_factory("openai", model="text-embedding-3-small", client=client)


@pytest.fixture(scope="session")
def metrics(llm, embeddings):
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_recall": ContextRecall(llm=llm),
    }


@pytest.fixture(scope="session")
def evaluated_goldens():
    bot = QABot()
    with open("tests/goldens.json") as f:
        goldens = json.load(f)

    results = []
    for golden in goldens:
        response = bot.ask(golden["user_input"])
        results.append(
            {
                "user_input": golden["user_input"],
                "response": response["answer"],
                "retrieved_contexts": response["contexts"],
                "reference": golden["reference"],
            }
        )
    return results


@pytest.fixture(scope="session")
def all_scores(evaluated_goldens, metrics):
    scores = {"faithfulness": [], "answer_relevancy": [], "context_recall": []}

    metric_args = {
        "faithfulness": lambda item: dict(
            user_input=item["user_input"],
            response=item["response"],
            retrieved_contexts=item["retrieved_contexts"],
        ),
        "answer_relevancy": lambda item: dict(
            user_input=item["user_input"],
            response=item["response"],
        ),
        "context_recall": lambda item: dict(
            user_input=item["user_input"],
            retrieved_contexts=item["retrieved_contexts"],
            reference=item["reference"],
        ),
    }

    for item in evaluated_goldens:
        for metric_name, scorer in metrics.items():
            kwargs = metric_args[metric_name](item)
            result = scorer.score(**kwargs)
            scores[metric_name].append(result.value)

    os.makedirs("results", exist_ok=True)
    results_data = {
        "timestamp": datetime.now().isoformat(),
        "per_question": [],
        "averages": {},
    }
    for i, item in enumerate(evaluated_goldens):
        results_data["per_question"].append(
            {
                "user_input": item["user_input"],
                "response": item["response"],
                "faithfulness": scores["faithfulness"][i],
                "answer_relevancy": scores["answer_relevancy"][i],
                "context_recall": scores["context_recall"][i],
            }
        )
    for metric_name, values in scores.items():
        results_data["averages"][metric_name] = sum(values) / len(values)

    with open("results/ragas_results.json", "w") as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)

    return scores