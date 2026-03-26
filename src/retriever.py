from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, chunks: list[dict], top_k: int = 3):
        self.chunks = chunks
        self.top_k = top_k
        texts = [chunk["content"] for chunk in chunks]
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str) -> list[str]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[-self.top_k :][::-1]
        return [self.chunks[i]["content"] for i in top_indices]