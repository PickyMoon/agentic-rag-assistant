from pathlib import Path

from app.rag.loader import load_pdf
from app.rag.chunker import (
    split_text,
    recursive_chunk_text,
)


PDF_PATH = Path("data/documents/sample.pdf")


def print_chunk_results(
    name: str,
    chunks: list[str],
    original_length: int,
):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    if not chunks:
        print("No chunks generated.")
        return

    lengths = [
        len(chunk)
        for chunk in chunks
    ]

    total_length = sum(lengths)

    print("Original length:", original_length)
    print("Chunk count:", len(chunks))
    print("Average length:", round(
        total_length / len(chunks), 2
    ))
    print("Max length:", max(lengths))
    print("Min length:", min(lengths))
    print("Total chunk characters:", total_length)

    for index, chunk in enumerate(chunks):

        print(
            f"\n===== CHUNK {index} ====="
        )

        print("Length:", len(chunk))
        print(chunk)


def main():

    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    text = load_pdf(str(PDF_PATH))

    if not text.strip():
        print("No text extracted from PDF.")
        return

    fixed_chunks = split_text(
        text,
        chunk_size=500,
        chunk_overlap=100,
    )

    recursive_chunks = recursive_chunk_text(
        text,
        chunk_size=500,
        overlap=100,
    )

    print_chunk_results(
        name="FIXED-SIZE CHUNKING",
        chunks=fixed_chunks,
        original_length=len(text),
    )

    print_chunk_results(
        name="RECURSIVE CHUNKING",
        chunks=recursive_chunks,
        original_length=len(text),
    )


if __name__ == "__main__":
    main()