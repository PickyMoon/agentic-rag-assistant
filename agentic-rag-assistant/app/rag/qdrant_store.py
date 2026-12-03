import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Filter,
    FieldCondition,
    MatchValue,
    PointStruct,
    VectorParams,
    FilterSelector,
)

from app.rag.embedding import (
    embed_texts,
    embed_query,
    get_embedding_dimension,
)


COLLECTION_NAME = "documents"
QDRANT_PATH = "data/qdrant"


class QdrantVectorStore:

    def __init__(self):

        Path(QDRANT_PATH).mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = QdrantClient(
            path=QDRANT_PATH
        )

        self.collection_name = COLLECTION_NAME


    def create_collection(self):

        if self.client.collection_exists(
            collection_name=self.collection_name
        ):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=get_embedding_dimension(),
                distance=Distance.COSINE,
            ),
        )


    def add_chunks(
        self,
        chunks: list[str],
        source: str,
        document_id: str,
    ):

        self.create_collection()

        embeddings = embed_texts(
            chunks
        )

        points = []

        for index, (
            chunk,
            embedding,
        ) in enumerate(
            zip(chunks, embeddings)
        ):

            point = PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    "text": chunk,
                    "source": source,
                    "document_id": document_id,
                    "chunk_id": index,
                },
            )

            points.append(point)

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )


    def search(
        self,
        query: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[dict]:

        query_embedding = embed_query(
            query
        )

        query_filter = None

        if document_id is not None:

            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(
                            value=document_id
                        ),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results = []

        for point in response.points:

            payload = point.payload or {}

            results.append(
                {
                    "text": payload.get(
                        "text",
                        "",
                    ),
                    "source": payload.get(
                        "source",
                        "",
                    ),
                    "document_id": payload.get(
                        "document_id",
                        "",
                    ),
                    "chunk_id": payload.get(
                        "chunk_id",
                    ),
                    "score": float(
                        point.score
                    ),
                }
            )

        return results

    def list_documents(
        self,
    ) -> list[dict]:

        if not self.client.collection_exists(
            collection_name=self.collection_name
        ):
            return []

        documents = {}

        offset = None

        while True:

            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )

            for point in points:

                payload = point.payload or {}

                document_id = payload.get(
                    "document_id"
                )

                source = payload.get(
                    "source",
                    "",
                )

                if not document_id:
                    continue

                if document_id not in documents:

                    documents[document_id] = {
                        "document_id": document_id,
                        "source": source,
                        "chunk_count": 0,
                    }

                documents[
                    document_id
                ]["chunk_count"] += 1

            if next_offset is None:
                break

            offset = next_offset

        return list(
            documents.values()
        )
    #若文档不存在，则不调用大模型
    def document_exists(
        self,
        document_id: str,
    ) -> bool:

        if not self.client.collection_exists(
            collection_name=self.collection_name
        ):
            return False

        document_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(
                        value=document_id
                    ),
                )
            ]
        )

        points, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=document_filter,
            limit=1,
            with_payload=False,
            with_vectors=False,
        )

        return len(points) > 0

    def delete_document(
        self,
        document_id: str,
    ) -> None:

        if not self.client.collection_exists(
            collection_name=self.collection_name
        ):
            return

        document_filter = Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(
                        value=document_id
                    ),
                )
            ]
        )

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(
                filter=document_filter
            ),
            wait=True,
        )


    def close(self):
        self.client.close()