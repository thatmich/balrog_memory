import math
import re
from collections import Counter


class MemoryStore:
    """A lightweight TF-IDF based memory store for retrieving similar past observations.

    Stores (observation, action) pairs and retrieves the most relevant ones
    using TF-IDF cosine similarity. No external dependencies beyond stdlib.
    
    TODO: use embeddings (compression of ideas)
    """

    def __init__(self, top_k=3):
        self.memories = []  # List of {"text": str, "action": str, "tfidf": dict}
        self.doc_freq = Counter()  # Document frequency for IDF
        self.top_k = top_k

    def _tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def _term_freq(self, tokens):
        counts = Counter(tokens)
        total = len(tokens)
        if total == 0:
            return {}
        return {t: c / total for t, c in counts.items()}

    def _tfidf(self, tokens):
        tf = self._term_freq(tokens)
        n_docs = len(self.memories) + 1  # +1 for smoothing
        return {t: freq * math.log(n_docs / (1 + self.doc_freq[t])) for t, freq in tf.items()}

    def _cosine_sim(self, vec_a, vec_b):
        common = set(vec_a) & set(vec_b)
        if not common:
            return 0.0
        dot = sum(vec_a[t] * vec_b[t] for t in common)
        mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
        mag_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)

    def add(self, observation, action):
        tokens = self._tokenize(observation)
        unique_tokens = set(tokens)
        for t in unique_tokens:
            self.doc_freq[t] += 1
        tfidf = self._tfidf(tokens)
        self.memories.append({"text": observation, "action": action, "tfidf": tfidf})

    def retrieve(self, query):
        if not self.memories:
            return []

        query_tokens = self._tokenize(query)
        query_vec = self._tfidf(query_tokens)

        scored = []
        for mem in self.memories:
            sim = self._cosine_sim(query_vec, mem["tfidf"])
            scored.append((sim, mem))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [(mem["text"], mem["action"]) for _, mem in scored[: self.top_k] if _ > 0.0]

    def clear(self):
        self.memories.clear()
        self.doc_freq.clear()
