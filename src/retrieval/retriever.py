from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_DIR = Path("data/raw/knowledge")


class KnowledgeRetriever:
    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        self.documents = []
        self.embeddings = None

        self._load_documents()

    def _load_documents(self):
        for path in KNOWLEDGE_DIR.glob("*.md"):
            text = path.read_text(encoding="utf-8")

            self.documents.append(
                {
                    "source": path.name,
                    "text": text,
                }
            )

        texts = [document["text"] for document in self.documents]

        self.embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
        )

    def search(self, query: str, top_k: int = 3):
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
        )

        scores = cosine_similarity(
            query_embedding,
            self.embeddings,
        )[0]

        ranked_indexes = scores.argsort()[::-1][:top_k]

        results = []

        for index in ranked_indexes:
            results.append(
                {
                    "source": self.documents[index]["source"],
                    "text": self.documents[index]["text"],
                    "score": float(scores[index]),
                }
            )

        return results


if __name__ == "__main__":
    retriever = KnowledgeRetriever()

    results = retriever.search(
        "I forgot my password and cannot login"
    )

    for result in results:
        print("=" * 60)
        print("SOURCE:", result["source"])
        print("SCORE:", round(result["score"], 3))