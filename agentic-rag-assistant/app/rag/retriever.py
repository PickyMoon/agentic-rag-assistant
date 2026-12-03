import numpy as np

from app.rag.embedding import (
    embed_texts,
    embed_query,
)


def retrieve_top_k(
    query: str,
    chunks: list[str],
    top_k: int = 3,
) -> list[dict]:

    if not chunks:
        return []

    chunk_embeddings = np.array(
        embed_texts(chunks)
    )

    query_embedding = np.array(
        embed_query(query)
    )

    scores = np.dot(
        chunk_embeddings,
        query_embedding,
    )

    top_indices = np.argsort(
        scores
    )[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append(
            {
                "chunk": chunks[index],
                "score": float(
                    scores[index]
                ),
            }
        )

    return results