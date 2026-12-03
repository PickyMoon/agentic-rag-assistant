from app.rag.qdrant_store import (
    QdrantVectorStore,
)

from app.rag.reranker import (
    rerank_results,
)


query = (
    "这份简历的应聘岗位是什么？"
)


vector_store = QdrantVectorStore()


try:

    candidate_results = vector_store.search(
        query=query,
        top_k=10,
    )


    print(
        "===== BEFORE RERANK ====="
    )


    for index, result in enumerate(
        candidate_results,
        start=1,
    ):

        print(
            f"\nResult {index}"
        )

        print(
            "Vector score:",
            result["score"],
        )

        print(
            result["text"][:200]
        )


    reranked_results = rerank_results(
        query=query,
        results=candidate_results,
        top_k=3,
    )


    print(
        "\n===== AFTER RERANK ====="
    )


    for index, result in enumerate(
        reranked_results,
        start=1,
    ):

        print(
            f"\nResult {index}"
        )

        print(
            "Vector score:",
            result["score"],
        )

        print(
            "Rerank score:",
            result["rerank_score"],
        )

        print(
            result["text"][:200]
        )


finally:

    vector_store.close()