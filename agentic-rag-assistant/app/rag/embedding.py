from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"


model = SentenceTransformer(
    MODEL_NAME
)


def embed_texts(
    texts: list[str],
) -> list[list[float]]:

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
    )

    return embeddings.tolist()


def embed_query(
    query: str,
) -> list[float]:

    embedding = model.encode(
        query,
        normalize_embeddings=True,
    )

    return embedding.tolist()

def get_embedding_dimension() -> int:
    return model.get_sentence_embedding_dimension()