
from pathlib import Path
import json
import re
import math
from collections import Counter, defaultdict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
STORE_DIR = Path("vector_store/saved_index")


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_chunks(pages):
    all_chunks = []

    for page in pages:
        page_chunks = split_text(page["text"])

        for chunk in page_chunks:
            all_chunks.append({
                "text": chunk,
                "metadata": page["metadata"].copy()
            })

    return all_chunks


def build_vector_store(chunks):
    if not chunks:
        raise ValueError("No text chunks available for indexing.")

    print("Loading embedding model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    texts = [item["text"] for item in chunks]

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index, chunks, model


def save_vector_store(index, chunks):
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(
        index,
        str(STORE_DIR / "index.faiss")
    )

    metadata_path = STORE_DIR / "chunks.json"

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("Vector store saved successfully.")


def load_vector_store():
    index_path = STORE_DIR / "index.faiss"
    metadata_path = STORE_DIR / "chunks.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Saved vector store not found.")

    index = faiss.read_index(str(index_path))

    with metadata_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and chunk metadata count do not match."
        )

    return index, chunks


def normalize_tokens(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    normalized = []

    for token in tokens:
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 5 and token.endswith("ing"):
            token = token[:-3]
        elif len(token) > 4 and token.endswith("ed"):
            token = token[:-2]
        elif len(token) > 4 and token.endswith("es"):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s"):
            token = token[:-1]

        normalized.append(token)

    return normalized


STOP_WORDS = {
    "what", "which", "when", "where", "who", "whom",
    "does", "did", "is", "are", "was", "were", "be",
    "the", "a", "an", "of", "for", "to", "in", "on",
    "and", "or", "with", "by", "from", "how", "many",
    "much", "can", "could", "would", "should", "will",
    "shall", "has", "have", "had", "it", "its", "this",
    "that", "each", "per", "their", "there", "therefore",
    "student", "students"
}


QUERY_SYNONYMS = {
    "fail": ["reappear", "supplementary", "grade", "ab"],
    "attendance": ["present", "shortage"],
    "duration": ["minutes", "hours"],
    "maximum": ["max"],
    "minimum": ["min"]
}


def calculate_bm25(query_tokens, tokenized_chunks):
    total_documents = len(tokenized_chunks)

    if total_documents == 0:
        return []

    document_frequencies = Counter()

    for tokens in tokenized_chunks:
        for token in set(tokens):
            document_frequencies[token] += 1

    average_length = (
        sum(len(tokens) for tokens in tokenized_chunks)
        / total_documents
    )

    k1 = 1.5
    b = 0.75

    scores = []

    for tokens in tokenized_chunks:
        frequencies = Counter(tokens)
        document_length = len(tokens)
        score = 0.0

        for token, query_weight in query_tokens.items():
            frequency = frequencies.get(token, 0)

            if frequency == 0:
                continue

            document_frequency = document_frequencies[token]

            inverse_frequency = math.log(
                1 + (
                    (total_documents - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
            )

            denominator = frequency + k1 * (
                1 - b + b * document_length / max(average_length, 1)
            )

            term_score = (
                inverse_frequency
                * (frequency * (k1 + 1))
                / denominator
            )

            score += term_score * query_weight

        scores.append(score)

    return scores


def search_similar_chunks(question, index, chunks, model, top_k=5):
    if not question or not question.strip():
        return []

    if not chunks:
        return []

    # Step 1: Semantic search using FAISS.
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    semantic_count = min(
        max(top_k * 8, 40),
        len(chunks)
    )

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        semantic_count
    )

    semantic_results = {}

    for score, idx in zip(
        semantic_scores[0],
        semantic_indices[0]
    ):
        if idx == -1:
            continue

        semantic_results[int(idx)] = float(score)

    # Step 2: Prepare normalized query keywords.
    question_tokens = normalize_tokens(question)

    query_terms = {
        token for token in question_tokens
        if len(token) > 2 and token not in STOP_WORDS
    }

    weighted_query = {
        token: 1.0
        for token in query_terms
    }

    # Add related terms to improve word variation matching.
    for token in query_terms:
        for synonym in QUERY_SYNONYMS.get(token, []):
            weighted_query[synonym] = max(
                weighted_query.get(synonym, 0.0),
                0.5
            )

    # Step 3: Lexical search across ALL stored chunks.
    tokenized_chunks = [
        normalize_tokens(item["text"])
        for item in chunks
    ]

    lexical_scores = calculate_bm25(
        weighted_query,
        tokenized_chunks
    )

    max_lexical_score = max(lexical_scores, default=0.0)

    # Step 4: Combine semantic and lexical candidates.
    candidates = []

    for idx, item in enumerate(chunks):
        semantic_score = max(
            semantic_results.get(idx, 0.0),
            0.0
        )

        lexical_score = (
            lexical_scores[idx] / max_lexical_score
            if max_lexical_score > 0
            else 0.0
        )

        # Weighted hybrid relevance score.
        combined_score = (
            0.55 * semantic_score
            + 0.45 * lexical_score
        )

        if semantic_score == 0.0 and lexical_score == 0.0:
            continue

        result = {
            "text": item["text"],
            "metadata": item["metadata"].copy(),
            "score": float(combined_score),
            "semantic_score": float(semantic_score),
            "lexical_score": float(lexical_score)
        }

        candidates.append(result)

    # Step 5: Rank by combined relevance.
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    # Step 6: Avoid excessive chunks from the same page.
    selected = []
    page_counts = defaultdict(int)

    for item in candidates:
        metadata = item["metadata"]

        page_key = (
            metadata.get("source"),
            metadata.get("page")
        )

        if page_counts[page_key] >= 2:
            continue

        selected.append(item)
        page_counts[page_key] += 1

        if len(selected) >= top_k:
            break

    return selected
