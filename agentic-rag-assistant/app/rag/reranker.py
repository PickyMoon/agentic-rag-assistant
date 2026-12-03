from sentence_transformers import CrossEncoder


RERANKER_MODEL = (
    "BAAI/bge-reranker-v2-m3"
)


reranker = CrossEncoder(
    RERANKER_MODEL
)


def rerank_results(
    query: str,
    results: list[dict],
    top_k: int = 3,
) -> list[dict]:

    if not results:
        return []

    pairs = []

    for result in results:
        pairs.append(
            (
                query,
                result["text"],
            )
        )

    scores = reranker.predict(
        pairs
    )

    reranked_results = []

    for result, score in zip(
        results,
        scores,
    ):
        new_result = result.copy()

        new_result["rerank_score"] = float(
            score
        )

        reranked_results.append(
            new_result
        )

    reranked_results.sort(
        key=lambda item: item[
            "rerank_score"
        ],
        reverse=True,
    )

    return reranked_results[:top_k]