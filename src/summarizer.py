import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ExtractiveSummarizer:
    def __init__(self, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6) -> None:
        self.damping = damping
        self.max_iter = max_iter
        self.tol = tol

    def summarize(self, sentences: list[str], top_n: int = 2) -> str:
        if len(sentences) <= top_n:
            return " ".join(sentences)

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(sentences)
        sim_matrix = cosine_similarity(tfidf_matrix)

        # Zero out self-similarity and normalize rows into a stochastic transition matrix
        np.fill_diagonal(sim_matrix, 0.0)
        row_sums = sim_matrix.sum(axis=1, keepdims=True)
        transition = np.divide(
            sim_matrix,
            row_sums,
            out=np.full_like(sim_matrix, 1.0 / len(sentences)),
            where=row_sums != 0,
        )

        # Power iteration for sentence centrality scores
        n = len(sentences)
        scores = np.ones(n) / n
        for _ in range(self.max_iter):
            next_scores = (1 - self.damping) / n + self.damping * transition.T.dot(scores)
            if np.linalg.norm(next_scores - scores, ord=1) < self.tol:
                break
            scores = next_scores

        # Pick top_n sentences and restore original narrative order
        ranked_indices = sorted(np.argsort(scores)[-top_n:])
        return " ".join(sentences[i] for i in ranked_indices)