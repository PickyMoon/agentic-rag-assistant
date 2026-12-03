from app.rag.rag_service import (
    build_index,
    retrieve_context,
)


pdf_1 = (
    "data/documents/sample.pdf"
)

pdf_2 = (
    "data/documents/sample2.pdf"
)


print(
    "===== ADD DOCUMENT 1 ====="
)

document_id_1 = build_index(
    pdf_path=pdf_1
)

print(
    "Document 1 ID:",
    document_id_1,
)


print(
    "\n===== ADD DOCUMENT 2 ====="
)

document_id_2 = build_index(
    pdf_path=pdf_2
)

print(
    "Document 2 ID:",
    document_id_2,
)


print(
    "\n===== SEARCH DOCUMENT 1 ====="
)

results = retrieve_context(
    query="本科专业是什么？",
    top_k=3,
    document_id=document_id_1,
)


for result in results:

    print(
        "\nSource:",
        result["source"],
    )

    print(
        "Document ID:",
        result["document_id"],
    )

    print(
        "Score:",
        result["score"],
    )

    print(
        result["text"],
    )