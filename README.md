# SmartDesk AI: IT & HR Help Desk Agent

IT and HR help desk agent in plain Python using the OpenAI API: answers from a knowledge base (RAG) and creates and tracks support tickets.

![SmartDesk architecture](architecture.png)

## How it was built

SmartDesk is a help desk agent for a fictional company, Meridian Software, written in plain Python with the OpenAI API and no agent framework. I wrote 35 question-and-answer notes covering IT, HR, onboarding and payroll (`knowledge_base.json`). Each note is kept as one chunk, because every note is already a self-contained question and answer: splitting it would separate the answer from its question, and merging notes would blur their topics. The chunks are turned into vectors with OpenAI's `text-embedding-3-small` and saved to disk. When an employee sends a message, `controller.py` first asks the AI (through `intents.py`) what kind of message it is. Questions go to `answer.py`, which finds the 3 closest notes by cosine similarity (`search.py`) and asks `gpt-4o-mini` to answer using only those notes. If the notes do not cover the question (a low similarity score, or the AI replies `NO_ANSWER`), the agent offers to create a ticket instead of guessing. For a ticket, `drafting.py` has the AI draft the summary, description, category and priority, the employee confirms it, and `tickets.py` saves it to a local `tickets.json` file, which acts as a mock ticket system. Employees can also ask for the status of their tickets by email, and the email is remembered during the chat. AI calls are retried, there are fallbacks if the AI fails, and the API key is read from the environment, never from the code. The flow is drawn in `architecture.png`.

## How to run

Requires Python 3.10 or newer and an OpenAI API key.

```bash
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
# open .env and put your OpenAI key after OPENAI_API_KEY=
python embeddings.py        # run once to build the search index
python controller.py chat   # type quit to leave
```

To use the same agent as a web chat page instead of the terminal, run `python app.py` and open the link it prints (usually http://127.0.0.1:7860).

To try the ticket status check without creating a ticket first, run `python tickets.py seed` once, then ask about the tickets of `jane.doe@meridian-software.example`.

## Tests

The controller tests use a fake AI client, so they need no API key:

```bash
python test_controller.py
```
