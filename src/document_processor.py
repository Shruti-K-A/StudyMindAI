from pypdf import PdfReader

def process_pdf(pdf_file, filename, chunk_size=150, overlap=30):
    reader = PdfReader(pdf_file)
    chunks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        words = text.split()

        for start in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[start:start + chunk_size])
            if chunk.strip():
                chunks.append({"document": filename, "page": page_number, "text": chunk})
            if start + chunk_size >= len(words):
                break

    return chunks
