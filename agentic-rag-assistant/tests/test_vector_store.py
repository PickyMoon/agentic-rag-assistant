from app.rag.rag_service import (
    build_index,
    build_context,
)


pdf_path = (
    "data/documents/sample.pdf"
)


print(
    "===== BUILDING INDEX ====="
)

build_index(
    pdf_path=pdf_path
)


print(
    "\n===== SEARCH TEST ====="
)

query = (
    "这份简历的应聘岗位是什么？"
)


context = build_context(
    query=query,
    top_k=3,
)


print(context)