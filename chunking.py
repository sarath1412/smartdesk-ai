import json
import sys
from pathlib import Path


def load_chunks(kb_path):
    path = Path(kb_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find the knowledge base file at: {path}. "
            "Check that knowledge_base.json is in the same folder."
        )

    data = json.loads(path.read_text(encoding="utf-8"))

    chunks = []
    for note in data["entries"]:
        text = f"Question: {note['question']}\nAnswer: {note['answer']}"
        chunks.append(
            {
                "id": note["id"],
                "category": note["category"],
                "topic": note["topic"],
                "text": text,
            }
        )
    return chunks


if __name__ == "__main__":
    kb_file = sys.argv[1] if len(sys.argv) > 1 else "knowledge_base.json"
    chunks = load_chunks(kb_file)
    print(f"Made {len(chunks)} chunks.")
    print(chunks[0]["text"])
    print(chunks[-1]["text"])
