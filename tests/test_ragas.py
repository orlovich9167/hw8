from src.config import (
    FAITHFULNESS_THRESHOLD,
    ANSWER_RELEVANCY_THRESHOLD,
    CONTEXT_RECALL_THRESHOLD,
)


def test_faithfulness(all_scores):
    scores = all_scores["faithfulness"]
    avg = sum(scores) / len(scores)
    assert avg >= FAITHFULNESS_THRESHOLD, (
        f"Avg Faithfulness {avg:.2f} < {FAITHFULNESS_THRESHOLD}"
    )


def test_answer_relevancy(all_scores):
    scores = all_scores["answer_relevancy"]
    avg = sum(scores) / len(scores)
    assert avg >= ANSWER_RELEVANCY_THRESHOLD, (
        f"Avg Answer Relevancy {avg:.2f} < {ANSWER_RELEVANCY_THRESHOLD}"
    )


def test_context_recall(all_scores):
    scores = all_scores["context_recall"]
    avg = sum(scores) / len(scores)
    assert avg >= CONTEXT_RECALL_THRESHOLD, (
        f"Avg Context Recall {avg:.2f} < {CONTEXT_RECALL_THRESHOLD}"
    )