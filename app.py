try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import logging
import os

import gradio as gr

from controller import GREETING, Assistant
from embeddings import get_client
from search import load_index

EXAMPLES = [
    "How many sick days do I get?",
    "My monitor keeps flickering",
    "What's the status of my ticket?",
]

shared = {}
sessions = {}


def get_assistant(session_id):
    if not shared:
        chunks, vectors = load_index()
        shared["chunks"] = chunks
        shared["vectors"] = vectors
        shared["client"] = get_client()
    if session_id not in sessions:
        sessions[session_id] = Assistant(
            shared["chunks"], shared["vectors"], shared["client"]
        )
    return sessions[session_id]


def respond(message, history, request: gr.Request):
    try:
        return get_assistant(request.session_hash).reply(message)
    except Exception as error:
        logging.getLogger("smartdesk").error("SmartDesk could not start: %s", error)
        return (
            "SmartDesk could not start. Check that the search index exists "
            "(run python embeddings.py) and that OPENAI_API_KEY is set. "
            f"Details: {error}"
        )


demo = gr.ChatInterface(
    fn=respond,
    title="SmartDesk AI",
    description=GREETING,
    examples=EXAMPLES,
    cache_examples=False,
)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    demo.launch(share=os.environ.get("GRADIO_SHARE") == "1")
