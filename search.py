import json
from pathlib import Path

import numpy as np

from embeddings import EMBEDDING_MODEL, get_client


def load_index(folder="."):
    folder = Path(folder)
    vectors_file = folder / "index_vectors.npy"
    chunks_file = folder / "index_chunks.json"
    if not vectors_file.exists() or not chunks_file.exists():
        raise FileNotFoundError(
            "Index files not found. Run embeddings.py first to create "
            "index_vectors.npy and index_chunks.json."
        )
    vectors = np.load(vectors_file)
    chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
    return chunks, vectors


def embed_question(client, question):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[question])
    return np.array(response.data[0].embedding)


def search(question, chunks, vectors, client, top_k=3):
    query = embed_question(client, question)
    query = query / np.linalg.norm(query)
    norms = np.linalg.norm(vectors, axis=1)
    scores = (vectors @ query) / norms

    best = np.argsort(scores)[::-1][:top_k]
    results = []
    for i in best:
        results.append(
            {
                "id": chunks[i]["id"],
                "topic": chunks[i]["topic"],
                "text": chunks[i]["text"],
                "score": float(scores[i]),
            }
        )
    return results


TEST_QUESTIONS = [
    ("IN NOTES", "I forgot my password, how do I get back in?"),
    ("IN NOTES", "How do I connect to the VPN from home?"),
    ("IN NOTES", "How many sick days do I get?"),
    ("IN NOTES", "When do my stock options vest?"),
    ("IN NOTES", "What do I need to do on my first day?"),
    ("IN NOTES", "How do I claim back money I spent on a work trip?"),
    ("NOT IN NOTES", "My monitor keeps flickering"),
    ("NOT IN NOTES", "Where can I park my car at the office?"),
    ("NOT IN NOTES", "Does the company help with moving to a new city?"),
    ("NOT IN NOTES", "How do I set up my desk phone?"),
    ("NOT IN NOTES", "What is on the cafeteria menu today?"),
    ("NOT IN NOTES", "What is the weather like today?"),
]


if __name__ == "__main__":
    chunks, vectors = load_index()
    client = get_client()

    print(f"{'EXPECTED':<13}{'SCORE':<8}{'TOP NOTE':<10}QUESTION")
    for label, question in TEST_QUESTIONS:
        top = search(question, chunks, vectors, client, top_k=1)[0]
        print(f"{label:<13}{top['score']:<8.3f}{top['id']:<10}{question}")
