from app.rag.qdrant_store import (
    QdrantVectorStore,
)

from app.rag.reranker import (
    rerank_results,
)


TEST_CASES = [
    {
        "query": "这份简历的应聘岗位是什么？",
        "expected_source": "sample.pdf",
        "expected_keyword": "嵌入式软件开发工程师",
    },
    {
        "query": "简历中有哪些 Python 相关项目？",
        "expected_source": "sample.pdf",
        "expected_keyword": "网易云",
    },
    {
        "query": "这份简历中参加了什么海洋航行器比赛？",
        "expected_source": "sample.pdf",
        "expected_keyword": "海洋航行器",
    },
    {
        "query": "肺炎识别报告比较了哪些模型？",
        "expected_source": "sample2.pdf",
        "expected_keyword": "EfficientNet",
    },
    {
        "query": "CXformer 如何处理类别不平衡？",
        "expected_source": "sample2.pdf",
        "expected_keyword": "类别权重",
    },
]


def is_relevant(
    result: dict,
    expected_source: str,
    expected_keyword: str,
) -> bool:

    source_match = (
        result["source"]
        == expected_source
    )

    keyword_match = (
        expected_keyword.lower()
        in result["text"].lower()
    )

    return (
        source_match
        and keyword_match
    )


def hit_at_k(
    results: list[dict],
    expected_source: str,
    expected_keyword: str,
    k: int,
) -> float:

    for result in results[:k]:

        if is_relevant(
            result,
            expected_source,
            expected_keyword,
        ):
            return 1.0

    return 0.0


def reciprocal_rank(
    results: list[dict],
    expected_source: str,
    expected_keyword: str,
) -> float:

    for rank, result in enumerate(
        results,
        start=1,
    ):

        if is_relevant(
            result,
            expected_source,
            expected_keyword,
        ):
            return 1.0 / rank

    return 0.0


vector_store = QdrantVectorStore()


vector_hit_1 = []
vector_hit_3 = []
vector_rr = []

rerank_hit_1 = []
rerank_hit_3 = []
rerank_rr = []


try:

    for index, test_case in enumerate(
        TEST_CASES,
        start=1,
    ):

        query = test_case["query"]

        expected_source = (
            test_case["expected_source"]
        )

        expected_keyword = (
            test_case["expected_keyword"]
        )


        print(
            f"\n===== TEST {index} ====="
        )

        print(
            "Query:",
            query,
        )


        vector_results = (
            vector_store.search(
                query=query,
                top_k=10,
            )
        )


        reranked_results = (
            rerank_results(
                query=query,
                results=vector_results,
                top_k=10,
            )
        )


        current_vector_hit_1 = hit_at_k(
            vector_results,
            expected_source,
            expected_keyword,
            k=1,
        )

        current_vector_hit_3 = hit_at_k(
            vector_results,
            expected_source,
            expected_keyword,
            k=3,
        )

        current_vector_rr = reciprocal_rank(
            vector_results,
            expected_source,
            expected_keyword,
        )


        current_rerank_hit_1 = hit_at_k(
            reranked_results,
            expected_source,
            expected_keyword,
            k=1,
        )

        current_rerank_hit_3 = hit_at_k(
            reranked_results,
            expected_source,
            expected_keyword,
            k=3,
        )

        current_rerank_rr = reciprocal_rank(
            reranked_results,
            expected_source,
            expected_keyword,
        )


        vector_hit_1.append(
            current_vector_hit_1
        )

        vector_hit_3.append(
            current_vector_hit_3
        )

        vector_rr.append(
            current_vector_rr
        )


        rerank_hit_1.append(
            current_rerank_hit_1
        )

        rerank_hit_3.append(
            current_rerank_hit_3
        )

        rerank_rr.append(
            current_rerank_rr
        )


        print(
            "Vector rank:",
            (
                0
                if current_vector_rr == 0
                else int(
                    1 / current_vector_rr
                )
            ),
        )

        print(
            "Rerank rank:",
            (
                0
                if current_rerank_rr == 0
                else int(
                    1 / current_rerank_rr
                )
            ),
        )


    total = len(
        TEST_CASES
    )


    vector_hit_1_score = (
        sum(vector_hit_1)
        / total
    )

    vector_hit_3_score = (
        sum(vector_hit_3)
        / total
    )

    vector_mrr = (
        sum(vector_rr)
        / total
    )


    rerank_hit_1_score = (
        sum(rerank_hit_1)
        / total
    )

    rerank_hit_3_score = (
        sum(rerank_hit_3)
        / total
    )

    rerank_mrr = (
        sum(rerank_rr)
        / total
    )


    print(
        "\n=============================="
    )

    print(
        "FINAL EVALUATION RESULTS"
    )

    print(
        "=============================="
    )


    print(
        "\nQdrant Vector Search"
    )

    print(
        f"Hit@1: "
        f"{vector_hit_1_score:.3f}"
    )

    print(
        f"Hit@3: "
        f"{vector_hit_3_score:.3f}"
    )

    print(
        f"MRR@10: "
        f"{vector_mrr:.3f}"
    )


    print(
        "\nQdrant + BGE Reranker"
    )

    print(
        f"Hit@1: "
        f"{rerank_hit_1_score:.3f}"
    )

    print(
        f"Hit@3: "
        f"{rerank_hit_3_score:.3f}"
    )

    print(
        f"MRR@10: "
        f"{rerank_mrr:.3f}"
    )


finally:

    vector_store.close()