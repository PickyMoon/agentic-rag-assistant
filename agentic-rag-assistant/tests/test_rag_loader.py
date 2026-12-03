from app.rag.loader import load_pdf
from app.rag.chunker import split_text


pdf_path = "data/documents/sample.pdf"


text = load_pdf(pdf_path)

print("===== PDF TEXT =====")
print(text[:2000])


chunks = split_text(
    text=text,
    chunk_size=500,
    chunk_overlap=100,
)


print("\n===== CHUNK INFO =====")
print("Total chunks:", len(chunks))


for index, chunk in enumerate(
    chunks[:3],
    start=1,
):
    print(
        f"\n===== CHUNK {index} ====="
    )

    print(chunk)