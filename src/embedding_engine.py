from sentence_transformers import SentenceTransformer

def generate_embeddings(chunks, model):
    if not chunks:
        raise ValueError("No readable text found in the PDF.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings
