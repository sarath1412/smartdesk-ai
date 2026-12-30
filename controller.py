try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

import logging
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import tickets
from answer import answer_question
from drafting import apply_edit, draft_ticket, format_draft
from embeddings import get_client
from intents import (
    detect_intent,
    extract_ticket_id,
    wants_to_stop,
    words_of,
    yes_no,
    EMAIL_FINDER,
)
from llm_utils import log, with_retries
from search import load_index

MAX_INPUT_CHARS = int(os.environ.get("MAX_INPUT_CHARS", "1000"))
TICKET_URL_BASE = os.environ.get("TICKET_URL_BASE")

IDLE = "idle"
OFFERED_TICKET = "offered_ticket"
AWAITING_PROBLEM = "awaiting_problem"
AWAITING_EMAIL = "awaiting_email"
AWAITING_CONFIRMATION = "awaiting_confirmation"
STATUS_EMAIL = "status_email"
STATUS_RETRY = "status_retry"
AWAITING_CHOICE = "awaiting_choice"

GREETING = (
    "Hi, I'm SmartDesk, the IT and HR help desk assistant for Meridian Software. "
    "I can answer IT and HR questions, create a support ticket, or check the "
    "status of a ticket. What do you need?"
)
THANKS = "You're welcome! Is there anything else I can help you with?"
OUT_OF_SCOPE = (
    "I can only help with IT and HR topics at Meridian Software, such as "
    "passwords, VPN, leave, payroll and onboarding. I can also create a support "
    "ticket or check one. Is there something like that I can help with?"
)
CLARIFY = (
    "I'm not sure what you need yet. Would you like to ask an IT or HR question, "
    "create a support ticket, or check the status of a ticket? A few more "
    "details will help me."
)
EMPTY_INPUT = "Please type your question or request."
TOO_LONG = "That message is a bit long for me. Could you shorten it to a few sentences?"
GENERIC_ERROR = "Sorry, something went wrong on my side. Please try again in a moment."
SEARCH_TROUBLE = (
    "I'm having trouble reaching my knowledge base right now. You can try again "
    "in a moment, or I can create a support ticket so the team can help you. "
    "Would you like me to create a ticket?"
)
DECLINED_OFFER = "No problem, I won't create a ticket. Is there anything else I can help with?"
CANCELLED = "Okay, I've cancelled that. Is there anything else I can help with?"
ASK_PROBLEM = "Sure. What is the problem or request you'd like the ticket to be about?"
ASK_EMAIL_TICKET = "To create the ticket I need your work email address. What is it?"
ASK_EMAIL_STATUS = "I can check that for you. What is the work email address you used for the ticket?"
INVALID_EMAIL = "That doesn't look like a valid email address. Please type it like name@company.com, or say cancel."
CONFIRM_AGAIN = "Please reply yes to create the ticket, or no to cancel. You can also change the priority, category or email."
CHOOSE_AGAIN = "Sorry, I didn't catch which ticket you mean."
NO_TICKETS = (
    "I couldn't find any tickets for {email}. If you used a different email "
    "address, send it to me and I'll check again. Otherwise I can create a new "
    "ticket for you."
)
TICKET_READ_ERROR = "I couldn't read the ticket records right now. Please try again in a moment."
TICKET_SAVE_ERROR = (
    "I couldn't save the ticket right now. Your details are still here, so say "
    "yes to try again or no to cancel."
)
FOLLOW_UP = "Is there anything else I can help with?"

ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "latest": 0, "newest": 0, "recent": 0, "oldest": -1, "last": -1}
FILLER_WORDS = {"the", "and", "for", "with", "one", "that", "this", "about", "ticket", "tickets", "please", "show", "tell", "want", "need", "check", "details", "status"}


@dataclass
class Session:
    email: str = None
    state: str = IDLE
    problem: str = None
    last_unanswered: str = None
    wanted_id: str = None
    draft: dict = None
    choices: list = field(default_factory=list)
    history: list = field(default_factory=list)
    email_given: bool = False

    def add(self, role, text):
        self.history.append((role, text))
        self.history = self.history[-10:]

    def reset_flow(self):
        self.state = IDLE
        self.problem = None
        self.wanted_id = None
        self.draft = None
        self.choices = []


def ticket_link(ticket):
    if TICKET_URL_BASE:
        return f"\n  Link:     {TICKET_URL_BASE.rstrip('/')}/{ticket['id']}"
    return ""


def format_ticket(ticket):
    lines = [
        f"Ticket {ticket['id']}: {ticket['summary']}",
        f"  Status:   {ticket['status']}",
        f"  Priority: {ticket['priority']}  |  Category: {ticket['category']}",
        f"  Created:  {ticket['created_at']}",
    ]
    for comment in ticket["comments"]:
        lines.append(f"  Update ({comment['at']}): {comment['text']}")
    return "\n".join(lines) + ticket_link(ticket)


def format_choices(found, email):
    lines = [f"I found {len(found)} tickets for {email}:", ""]
    for number, ticket in enumerate(found, start=1):
        lines.append(f"{number}. {ticket['id']} | {ticket['status']} | {ticket['summary']}")
    lines += ["", "Which one would you like details on? Reply with the number or the ticket ID."]
    return "\n".join(lines)


def pick_ticket(text, choices):
    words = words_of(text)
    ticket_id = extract_ticket_id(text)
    if ticket_id:
        return next((t for t in choices if t["id"] == ticket_id), None)

    numbers = re.findall(r"\d+", text)
    if numbers:
        number = int(numbers[0])
        if 1 <= number <= len(choices):
            return choices[number - 1]
        return next((t for t in choices if t["id"].endswith(f"-{number}")), None)

    for word in words:
        if word in ORDINALS:
            index = ORDINALS[word]
            if -len(choices) <= index < len(choices):
                return choices[index]

    wanted = {w for w in words if len(w) >= 3 and w not in FILLER_WORDS}
    matches = [t for t in choices if wanted & set(words_of(t["summary"]))]
    return matches[0] if len(matches) == 1 else None


class Assistant:
    def __init__(self, chunks, vectors, client, tickets_path=None):
        self.chunks = chunks
        self.vectors = vectors
        self.client = client
        self.tickets_path = tickets_path
        self.session = Session()
        self.handlers = {
            OFFERED_TICKET: self.on_ticket_offer,
            AWAITING_PROBLEM: self.on_problem,
            AWAITING_EMAIL: self.on_email_for_ticket,
            AWAITING_CONFIRMATION: self.on_confirmation,
            STATUS_EMAIL: self.on_email_for_status,
            STATUS_RETRY: self.on_status_retry,
            AWAITING_CHOICE: self.on_ticket_choice,
        }

    def reply(self, text):
        text = (text or "").strip()
        session = self.session
        if not text:
            return EMPTY_INPUT
        if len(text) > MAX_INPUT_CHARS:
            return TOO_LONG

        match = EMAIL_FINDER.search(text)
        email = tickets.is_valid_email(match.group()) if match else False
        session.email_given = bool(email)
        if email:
            session.email = match.group().lower()

        session.add("user", text)
        try:
            message = self.route(text)
        except Exception:
            log.exception("Unexpected error while handling a message")
            session.reset_flow()
            message = GENERIC_ERROR
        session.add("assistant", message)
        return message

    def route(self, text):
        session = self.session
        handler = self.handlers.get(session.state)
        if handler:
            message = handler(text)
            if message is not None:
                return message
            session.reset_flow()
        return self.handle_new_request(text)

    def cancel(self, message=CANCELLED):
        self.session.reset_flow()
        return message

    def handle_new_request(self, text):
        session = self.session
        leftover = EMAIL_FINDER.sub("", text)
        if session.email_given and not words_of(leftover):
            return f"Thanks, I'll use {session.email} for your tickets. What can I help you with?"

        intent, has_details = detect_intent(self.client, text)
        if intent == "smalltalk":
            return THANKS if "thank" in text.lower() else GREETING
        if intent == "out_of_scope":
            return OUT_OF_SCOPE
        if intent == "ambiguous":
            return CLARIFY
        if intent == "ticket_status":
            return self.start_status(text)
        if intent == "create_ticket":
            return self.start_ticket(text, has_details)
        return self.handle_question(text)

    def handle_question(self, text):
        session = self.session
        try:
            result = with_retries(
                lambda: answer_question(text, self.chunks, self.vectors, self.client)
            )
        except Exception as error:
            log.error("The knowledge base search failed: %s", error)
            session.last_unanswered = text
            session.problem = text
            session.state = OFFERED_TICKET
            return SEARCH_TROUBLE

        if result["answered"]:
            return f"{result['reply']}\n\n(Notes consulted: {', '.join(result['sources'])})"

        session.last_unanswered = text
        session.problem = text
        session.state = OFFERED_TICKET
        return result["reply"]

    def on_ticket_offer(self, text):
        if wants_to_stop(text):
            return self.cancel(DECLINED_OFFER)
        if yes_no(text) == "yes":
            return self.next_ticket_step()
        return None

    def start_ticket(self, text, has_details):
        session = self.session
        prefix = ""
        if has_details:
            session.problem = text
        elif session.last_unanswered:
            session.problem = session.last_unanswered
            prefix = f'Sure, I\'ll base the ticket on your earlier question: "{session.problem}"\n\n'
        else:
            session.state = AWAITING_PROBLEM
            return ASK_PROBLEM
        return self.next_ticket_step(prefix)

    def on_problem(self, text):
        if wants_to_stop(text):
            return self.cancel()
        self.session.problem = text
        return self.next_ticket_step()

    def next_ticket_step(self, prefix=""):
        session = self.session
        if not session.email:
            session.state = AWAITING_EMAIL
            return prefix + ASK_EMAIL_TICKET
        return self.show_draft(prefix)

    def on_email_for_ticket(self, text):
        session = self.session
        if wants_to_stop(text):
            return self.cancel()
        if session.email_given:
            return self.show_draft()
        if "@" in text or len(words_of(text)) <= 3:
            return INVALID_EMAIL
        return None

    def show_draft(self, prefix=""):
        session = self.session
        session.draft = draft_ticket(self.client, session.problem, session.history)
        session.state = AWAITING_CONFIRMATION
        return prefix + format_draft(session.draft, session.email)

    def on_confirmation(self, text):
        session = self.session
        changes = apply_edit(session.draft, text)
        if session.email_given:
            changes.append(f"email to {session.email}")
        if changes:
            return f"Updated {' and '.join(changes)}.\n\n" + format_draft(session.draft, session.email)
        if wants_to_stop(text):
            return self.cancel()
        if yes_no(text) == "yes":
            return self.save_ticket()
        return CONFIRM_AGAIN

    def save_ticket(self):
        session = self.session
        draft = session.draft
        try:
            ticket = tickets.create_ticket(
                session.email,
                draft["summary"],
                draft["description"],
                draft["category"],
                draft["priority"],
                self.tickets_path,
            )
        except ValueError as error:
            return f"I couldn't create the ticket: {error} Please correct it, or say no to cancel."
        except Exception as error:
            log.error("Saving the ticket failed: %s", error)
            return TICKET_SAVE_ERROR

        session.reset_flow()
        session.last_unanswered = None
        return (
            "Your ticket has been created.\n\n"
            + format_ticket(ticket)
            + "\n\nThe support team will pick it up and update the status. "
            "You can ask me to check it at any time."
        )

    def start_status(self, text):
        session = self.session
        session.wanted_id = extract_ticket_id(text)
        if not session.email:
            session.state = STATUS_EMAIL
            return ASK_EMAIL_STATUS
        return self.lookup_status()

    def on_email_for_status(self, text):
        session = self.session
        if wants_to_stop(text):
            return self.cancel()
        if session.email_given:
            return self.lookup_status()
        if "@" in text or len(words_of(text)) <= 3:
            return INVALID_EMAIL
        return None

    def on_status_retry(self, text):
        if self.session.email_given:
            return self.lookup_status()
        return None

    def lookup_status(self):
        session = self.session
        wanted_id = session.wanted_id
        try:
            found = tickets.find_tickets(session.email, self.tickets_path)
        except Exception as error:
            log.error("Reading the tickets failed: %s", error)
            return self.cancel(TICKET_READ_ERROR)

        session.reset_flow()
        if not found:
            session.state = STATUS_RETRY
            return NO_TICKETS.format(email=session.email)

        note = ""
        if wanted_id:
            for ticket in found:
                if ticket["id"] == wanted_id:
                    return format_ticket(ticket) + "\n\n" + FOLLOW_UP
            note = f"I couldn't find ticket {wanted_id} under {session.email}.\n\n"

        if len(found) == 1:
            return note + format_ticket(found[0]) + "\n\n" + FOLLOW_UP

        session.choices = found
        session.state = AWAITING_CHOICE
        return note + format_choices(found, session.email)

    def on_ticket_choice(self, text):
        session = self.session
        if wants_to_stop(text):
            return self.cancel()
        if session.email_given:
            return self.lookup_status()

        words = words_of(text)
        if "all" in words and len(words) <= 3:
            shown = "\n\n".join(format_ticket(t) for t in session.choices)
            session.reset_flow()
            return shown + "\n\n" + FOLLOW_UP

        ticket = pick_ticket(text, session.choices)
        if ticket:
            session.reset_flow()
            return format_ticket(ticket) + "\n\n" + FOLLOW_UP
        if len(words) <= 3:
            return CHOOSE_AGAIN + "\n\n" + format_choices(session.choices, session.email)
        return None


def build_assistant(tickets_path=None):
    chunks, vectors = load_index()
    return Assistant(chunks, vectors, get_client(), tickets_path)


def chat():
    assistant = build_assistant()
    print(f"SmartDesk: {GREETING}\n")
    while True:
        try:
            text = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in ("quit", "exit"):
            break
        print(f"\nSmartDesk: {assistant.reply(text)}\n")


SCENARIOS = [
    (
        "Answers from the knowledge base",
        ["Hi", "How many sick days do I get?", "What day do we get paid?"],
    ),
    (
        "Not in the notes, so create a ticket (and remember the email)",
        [
            "My monitor keeps flickering",
            "yes",
            "pat.kim@meridian-software.example",
            "change priority to High",
            "yes",
            "What's the status of my ticket?",
        ],
    ),
    (
        "Check a ticket when there are several",
        [
            "Can you check my tickets? jane.doe@meridian-software.example",
            "the second one",
        ],
    ),
    (
        "No tickets found, then a corrected email",
        [
            "Where is my ticket?",
            "nobody@meridian-software.example",
            "jane.doe@meridian-software.example",
            "1",
        ],
    ),
    (
        "Out of scope, unclear and cancelled requests",
        [
            "What's the weather like today?",
            "help me",
            "Please raise a ticket",
            "never mind",
        ],
    ),
]


def run_scenarios():
    chunks, vectors = load_index()
    client = get_client()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "scenario_tickets.json"
        tickets.seed_demo_tickets(path)
        for number, (title, messages) in enumerate(SCENARIOS, start=1):
            print(f"\n=== {number}. {title} ===")
            assistant = Assistant(chunks, vectors, client, path)
            for message in messages:
                print(f"\nYou: {message}")
                print(f"SmartDesk: {assistant.reply(message)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    if "chat" in sys.argv:
        chat()
    else:
        run_scenarios()
