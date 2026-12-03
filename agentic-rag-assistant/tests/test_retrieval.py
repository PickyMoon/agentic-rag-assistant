from app.rag.loader import load_pdf
from app.rag.chunker import split_text
from app.rag.retriever import retrieve_top_k


pdf_path = "data/documents/sample.pdf"


text = load_pdf(
    pdf_path
)


chunks = split_text(
    text=text,
    chunk_size=500,
    chunk_overlap=100,
)


query = (
    "What is the main topic of this document?"
)


results = retrieve_top_k(
    query=query,
    chunks=chunks,
    top_k=3,
)


print(
    "\n===== RETRIEVAL RESULTS ====="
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
        result["chunk"]
    )