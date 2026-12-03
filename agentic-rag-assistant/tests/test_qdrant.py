from app.rag.rag_service import (
    build_index,
    retrieve_context,
)


pdf_path = (
    "data/documents/sample.pdf"
)


print(
    "===== BUILD QDRANT INDEX ====="
)

build_index(
    pdf_path=pdf_path
)


print(
    "\n===== SEARCH ====="
)


query = (
    "这份简历的应聘岗位是什么？"
)


results = retrieve_context(
    query=query,
    top_k=3,
)


for index, result in enumerate(
    results,
    start=1,
):

    print(
        f"\n===== RESULT {index} ====="
    )

    print(
        "Score:",
        result["score"],
    )

    print(
        "Source:",
        result["source"],
    )

    print(
        "Chunk ID:",
        result["chunk_id"],
    )

    print(
        "Text:",
        result["text"],
    )