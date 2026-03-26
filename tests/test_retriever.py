import json
from src.retriever import Retriever


def test_retriever_returns_top_k_chunks():
    with open("data/python_docs.json") as f:
        chunks = json.load(f)
    retriever = Retriever(chunks, top_k=3)
    results = retriever.search("Как создать список в Python?")
    assert len(results) == 3
    assert all(isinstance(r, str) for r in results)


def test_retriever_relevance():
    with open("data/python_docs.json") as f:
        chunks = json.load(f)
    retriever = Retriever(chunks, top_k=3)
    results = retriever.search("Как работают декораторы?")
    assert any("декоратор" in r.lower() for r in results)