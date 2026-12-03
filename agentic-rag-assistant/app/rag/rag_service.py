import uuid
from pathlib import Path

from app.rag.loader import load_pdf
from app.rag.chunker import split_text
from app.rag.qdrant_store import (
    QdrantVectorStore,
)

from app.rag.reranker import (
    rerank_results,
)

class DocumentNotFoundError(Exception):
    pass

def build_index(
    pdf_path: str,
    source_name: str | None = None,
) -> str:

    text = load_pdf(
        pdf_path
    )

    chunks = split_text(
        text=text,
        chunk_size=500,
        chunk_overlap=100,
    )

    document_id = str(
        uuid.uuid4()
    )

    vector_store = (
        QdrantVectorStore()
    )

    try:

        vector_store.add_chunks(
            chunks=chunks,
            source=(
                    source_name
                    or Path(
                        pdf_path
                    ).name
                ),
            document_id=document_id,
        )

    finally:

        vector_store.close()

    return document_id


def retrieve_context(
    query: str,
    top_k: int = 3,
    document_id: str | None = None,
) -> list[dict]:

    vector_store = QdrantVectorStore()

    candidate_results = vector_store.search(
        query=query,
        top_k=10,
        document_id=document_id,
    )

    reranked_results = rerank_results(
        query=query,
        results=candidate_results,
        top_k=top_k,
    )

    return reranked_results


def build_context(
    query: str,
    top_k: int = 3,
    document_id: str | None = None,
) -> str:

    vector_store = QdrantVectorStore()

    try:

        if document_id is not None:

            exists = (
                vector_store
                .document_exists(
                    document_id=document_id
                )
            )

            if not exists:

                raise DocumentNotFoundError(
                    f"Document not found: "
                    f"{document_id}"
                )

        results = vector_store.search(
            query=query,
            top_k=10,
            document_id=document_id,
        )

    finally:

        vector_store.close()


    if not results:

        return ""


    reranked_results = rerank_results(
        query=query,
        results=results,
        top_k=top_k,
    )


    context_parts = []

    for index, result in enumerate(
        reranked_results,
        start=1,
    ):

        citation = (
            f"[{result['source']} "
            f"Chunk {result['chunk_id']}]"
        )

        context_parts.append(
            f"[Context {index}]\n"
            f"Source: {citation}\n"
            f"Document ID: "
            f"{result['document_id']}\n"
            f"{result['text']}"
        )

    return "\n\n".join(
        context_parts
    )

#上传文档管理
def list_documents() -> list[dict]:

    vector_store = (
        QdrantVectorStore()
    )

    try:

        return (
            vector_store
            .list_documents()
        )

    finally:

        vector_store.close()


def delete_document(
    document_id: str,
) -> None:

    vector_store = (
        QdrantVectorStore()
    )

    try:

        vector_store.delete_document(
            document_id=document_id
        )

    finally:

        vector_store.close()