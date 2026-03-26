import json
from openai import OpenAI
from src.config import POLZA_API_KEY, BASE_URL, MODEL
from src.retriever import Retriever

SYSTEM_PROMPT = (
    "Ты — помощник по Python-документации. "
    "Отвечай на вопросы, используя ТОЛЬКО предоставленный контекст. "
    "Если ответа нет в контексте, скажи об этом."
)


class QABot:
    def __init__(self):
        self.client = OpenAI(api_key=POLZA_API_KEY, base_url=BASE_URL)
        with open("data/python_docs.json") as f:
            chunks = json.load(f)
        self.retriever = Retriever(chunks, top_k=3)

    def ask(self, question: str) -> dict:
        contexts = self.retriever.search(question)
        context_text = "\n\n---\n\n".join(contexts)

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Контекст:\n{context_text}\n\nВопрос: {question}",
                },
            ],
            temperature=0.3,
        )

        return {
            "answer": response.choices[0].message.content,
            "contexts": contexts,
        }