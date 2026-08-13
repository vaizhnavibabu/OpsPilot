from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_DIR = Path("data/raw/knowledge")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class KnowledgeRetriever:
    def __init__(self):
        print("Loading embedding model...")

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu",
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

        if not self.documents:
            raise RuntimeError(
                f"No knowledge documents found in {KNOWLEDGE_DIR}"
            )

        texts = [
            document["text"]
            for document in self.documents
        ]

        self.embeddings = self.model.encode(
            texts,
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        print(
            f"Loaded {len(self.documents)} knowledge documents."
        )

    def search(self, query: str, top_k: int = 3):
        query_embedding = self.model.encode(
            [query],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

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