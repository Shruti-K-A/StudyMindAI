
import numpy as np
import re


STOP_WORDS = {
    "what", "is", "the", "a", "an",
    "of", "in", "to", "for", "and",
    "how", "does", "do", "explain",
    "describe", "define", "with",
    "about", "are", "give", "me"
}


def extract_keywords(query):

    words = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        query.lower()
    )

    return set(
        word for word in words
        if word not in STOP_WORDS
    )


def retrieve_chunks(
    query,
    model,
    chunks,
    embeddings,
    top_k=5,
    min_score=0.25
):

    if not chunks or embeddings is None:
        return []

    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    semantic_scores = embeddings @ query_embedding

    keywords = extract_keywords(query)

    candidates = []

    for i, chunk in enumerate(chunks):

        text = chunk["text"].strip()

        if not text:
            continue

        text_words = set(
            re.findall(
                r"\b[a-zA-Z0-9]+\b",
                text.lower()
            )
        )

        matched = keywords & text_words

        keyword_score = (
            len(matched) / len(keywords)
            if keywords else 0.0
        )

        semantic_score = float(semantic_scores[i])

        hybrid_score = (
            0.7 * semantic_score
            + 0.3 * keyword_score
        )

        if (
            semantic_score < min_score
            and keyword_score < 0.8
        ):
            continue

        candidates.append({
            "document": chunk["document"],
            "page": chunk["page"],
            "text": text,
            "score": hybrid_score,
            "semantic_score": semantic_score,
            "keyword_score": keyword_score
        })

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    results = []
    seen = set()

    for candidate in candidates:

        if candidate["text"] in seen:
            continue

        seen.add(candidate["text"])

        results.append(candidate)

        if len(results) >= top_k:
            break

    return results


def build_context(results):

    return "\n\n".join(
        f"[Source {i + 1}: "
        f"{chunk['document']}, "
        f"Page {chunk['page']}]\n"
        f"{chunk['text']}"
        for i, chunk in enumerate(results)
    )


def get_sources(results):

    return list(dict.fromkeys(
        f"{chunk['document']} - Page {chunk['page']}"
        for chunk in results
    ))
