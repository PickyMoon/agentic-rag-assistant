import json
from pathlib import Path

import numpy as np

from app.rag.embedding import (
    embed_texts,
    embed_query,
)


class LocalVectorStore:
    def __init__(
        self,
        index_path: str = "data/vector_store/index.json",
    ):
        self.index_path = Path(index_path)

        self.chunks: list[str] = []
        self.embeddings: np.ndarray | None = None


    def build(
        self,
        chunks: list[str],
    ) -> None:

        if not chunks:
            raise ValueError(
                "Cannot build vector store with empty chunks."
            )

        print("Generating embeddings...")

        embeddings = embed_texts(chunks)

        self.chunks = chunks

        self.embeddings = np.array(
            embeddings,
            dtype=np.float32,
        )

        self._save()

        print(
            f"Vector store built with {len(chunks)} chunks."
        )


    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:

        if self.embeddings is None:
            self._load()

        query_embedding = np.array(
            embed_query(query),
            dtype=np.float32,
        )

        scores = np.dot(
            self.embeddings,
            query_embedding,
        )

        top_indices = np.argsort(
            scores
        )[::-1][:top_k]

        results = []

        for index in top_indices:
            results.append(
                {
                    "chunk": self.chunks[index],
                    "score": float(
                        scores[index]
                    ),
                }
            )

        return results


    def _save(self) -> None:

        self.index_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        data = {
            "chunks": self.chunks,
            "embeddings": self.embeddings.tolist(),
        }

        with open(
            self.index_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
            )


    def _load(self) -> None:

        if not self.index_path.exists():
            raise FileNotFoundError(
                "Vector store index not found. "
                "Please build the index first."
            )

        with open(
            self.index_path,
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        self.chunks = data["chunks"]

        self.embeddings = np.array(
            data["embeddings"],
            dtype=np.float32,
        )