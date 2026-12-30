import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import numpy as np
from openai import OpenAI

from chunking import load_chunks

EMBEDDING_MODEL = "text-embedding-3-small"


def get_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Put it in a .env file (see "
            ".env.example) or set it as an environment variable."
        )
    return OpenAI(api_key=api_key)


def embed_texts(client, texts):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def build_index(kb_path, client=None):
    chunks = load_chunks(kb_path)
    if client is None:
        client = get_client()
    vectors = embed_texts(client, [chunk["text"] for chunk in chunks])
    return chunks, np.array(vectors)


def save_index(chunks, vectors, folder="."):
    folder = Path(folder)
    np.save(folder / "index_vectors.npy", vectors)
    (folder / "index_chunks.json").write_text(
        json.dumps(chunks, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    kb_file = sys.argv[1] if len(sys.argv) > 1 else "knowledge_base.json"
    chunks, vectors = build_index(kb_file)
    save_index(chunks, vectors)
    print(f"Embedded {len(chunks)} chunks.")
    print(f"Each vector has {vectors.shape[1]} numbers.")
    print("Saved index_vectors.npy and index_chunks.json")
