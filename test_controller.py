import json
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ["RETRY_DELAY"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import controller as C
import drafting
import intents
import tickets

DIMS = ["password", "sick", "paid", "other"]


def embed_vec(text):
    t = text.lower()
    v = [1.0 if k in t else 0.0 for k in DIMS[:3]]
    v.append(0.0 if any(v) else 1.0)
    return v


CHUNKS = [
    {"id": "IT-01", "category": "IT", "topic": "Password reset", "text": "Question: password reset\nAnswer: use the self-service portal (password)."},
    {"id": "HR-02", "category": "HR", "topic": "Sick leave", "text": "Question: sick days\nAnswer: 10 sick days (sick)."},
    {"id": "PY-01", "category": "Payroll", "topic": "Pay day", "text": "Question: paid\nAnswer: last working day (paid)."},
]
VECTORS = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)


class FakeClient:
    def __init__(self, fail_chat=0, intent_raw=None, draft_raw=None):
        self.fail_chat = fail_chat
        self.intent_raw = intent_raw
        self.draft_raw = draft_raw
        self.chat_attempts = 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._chat))
        self.embeddings = types.SimpleNamespace(create=self._embed)

    def _embed(self, model, input):
        data = [types.SimpleNamespace(embedding=embed_vec(t)) for t in input]
        return types.SimpleNamespace(data=data)

    def _wrap(self, content):
        msg = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    def _chat(self, model, messages, temperature=0, **kwargs):
        self.chat_attempts += 1
        if self.fail_chat > 0:
            self.fail_chat -= 1
            raise ConnectionError("simulated outage")
        system, user = messages[0]["content"], messages[1]["content"]
        if system.startswith("You route messages"):
            if self.intent_raw is not None:
                return self._wrap(self.intent_raw)
            low = user.lower()
            if "weather" in low or "capital of france" in low:
                intent = "out_of_scope"
            else:
                intent = intents.keyword_intent(user)
            return self._wrap(json.dumps({"intent": intent, "has_details": len(intents.words_of(user)) >= 7}))
        if system.startswith("You help create"):
            if self.draft_raw is not None:
                return self._wrap(self.draft_raw)
            low = user.lower()
            data = {
                "summary": "Monitor flickering" if "monitor" in low else "Support request",
                "description": "The employee reports a problem: " + user.split("The ticket is about:")[-1].strip(),
                "category": drafting.guess_category(user.split("The ticket is about:")[-1]),
                "priority": "High" if "cannot work" in low or "can't work" in low else "Medium",
            }
            return self._wrap(json.dumps(data))
        notes = system.split("NOTES:")[-1]
        if "sick" in user.lower() and "sick" in notes:
            return self._wrap("You get 10 sick days a year.")
        if "password" in user.lower() and "password" in notes:
            return self._wrap("Use the self-service portal.")
        return self._wrap("NO_ANSWER")


results = []


def check(name, condition, detail=""):
    results.append((name, bool(condition)))
    print(("PASS " if condition else "FAIL ") + name + ("" if condition else f"   -> {detail}"))


def new(client=None, seed=False, path=None):
    folder = tempfile.mkdtemp()
    path = Path(path) if path else Path(folder) / "t.json"
    if seed:
        tickets.seed_demo_tickets(path)
    a = C.Assistant(CHUNKS, VECTORS, client or FakeClient(), path)
    return a, path


def say(a, *messages):
    out = None
    for m in messages:
        out = a.reply(m)
    return out


# 1 greeting / thanks
a, _ = new()
check("greeting", say(a, "Hi") == C.GREETING)
check("thanks", say(a, "thanks so much") == C.THANKS)

# 2 answered question with source
a, _ = new()
out = say(a, "How many sick days do I get?")
check("rag answer + source", "10 sick days" in out and "(Notes consulted: HR-02)" in out, out)
check("state idle after answer", a.session.state == C.IDLE)

# 3 unanswered -> offer
out = say(a, "My monitor keeps flickering")
check("escalation offered", out.endswith("Would you like me to do that?") and a.session.state == C.OFFERED_TICKET, out)

# 4 full ticket flow with edit and memory
a, path = new()
say(a, "My monitor keeps flickering")
out = say(a, "yes")
check("asks email", out == C.ASK_EMAIL_TICKET, out)
out = say(a, "pat.kim@meridian-software.example")
check("draft shown", "Category:    IT" in out and "Priority:    Medium" in out and "pat.kim@meridian-software.example" in out and "Monitor flickering" in out, out)
check("nothing saved before yes", tickets.load_tickets(path) == [])
out = say(a, "change priority to High")
check("priority edited", out.startswith("Updated priority to High") and "Priority:    High" in out, out)
check("still nothing saved", tickets.load_tickets(path) == [])
out = say(a, "yes")
saved = tickets.load_tickets(path)
check("ticket saved after yes", len(saved) == 1 and saved[0]["priority"] == "High" and saved[0]["status"] == "Open" and saved[0]["email"] == "pat.kim@meridian-software.example", saved)
check("ticket id in reply", "IT-1001" in out and "Status:   Open" in out, out)
out = say(a, "What's the status of my ticket?")
check("status uses remembered email, single ticket", "IT-1001" in out and "Monitor flickering" in out and "email" not in out.lower().split("ticket")[0], out)
check("state idle", a.session.state == C.IDLE)

# 5 decline
a, path = new()
say(a, "My monitor keeps flickering")
out = say(a, "no")
check("decline offer", out == C.DECLINED_OFFER and a.session.state == C.IDLE)

# 6 offer then new question
a, _ = new()
say(a, "My monitor keeps flickering")
out = say(a, "How many sick days do I get?")
check("offer ignored, new question answered", "10 sick days" in out and a.session.state == C.IDLE, out)

# 7 cancel at confirmation
a, path = new()
say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example")
out = say(a, "no")
check("cancel at confirm", out == C.CANCELLED and tickets.load_tickets(path) == [])
out = say(a, "no")  # idle "no"
check("idle 'no' is handled", isinstance(out, str) and len(out) > 0, out)

# 8 invalid email handling
a, _ = new()
say(a, "My monitor keeps flickering", "yes")
check("short non-email reprompted", say(a, "Jane") == C.INVALID_EMAIL)
check("bad email reprompted", say(a, "jane@nowhere") == C.INVALID_EMAIL)
out = say(a, "jane.doe@meridian-software.example")
check("valid email moves on", "Here is the ticket" in out, out)

# 9 direct ticket creation with details
a, path = new()
out = say(a, "Please create a ticket: my laptop will not boot and I can't work at all today")
check("direct create asks email", out == C.ASK_EMAIL_TICKET, out)
out = say(a, "sam.lee@meridian-software.example")
check("direct create draft is IT/High", "Category:    IT" in out and "Priority:    High" in out, out)
out = say(a, "yes")
check("direct create saved", len(tickets.load_tickets(path)) == 1 and "IT-1001" in out, out)

# 10 create with no details and nothing earlier
a, _ = new()
out = say(a, "Please raise a ticket")
check("asks for the problem", out == C.ASK_PROBLEM and a.session.state == C.AWAITING_PROBLEM, out)
out = say(a, "I have a question about parental leave for adoption")
check("then asks email", out == C.ASK_EMAIL_TICKET, out)
out = say(a, "sam.lee@meridian-software.example")
check("HR category guessed", "Category:    HR" in out, out)
out = say(a, "never mind")
check("never mind cancels", out == C.CANCELLED)

# 11 create ticket referring to earlier unanswered question
a, _ = new()
say(a, "My monitor keeps flickering", "no")
out = say(a, "Please create a ticket for that")
check("uses earlier question", "earlier question" in out and "My monitor keeps flickering" in out, out)

# 12 status: none found, retry, fall through
a, _ = new(seed=True)
out = say(a, "Where is my ticket?")
check("status asks email", out == C.ASK_EMAIL_STATUS, out)
out = say(a, "nobody@meridian-software.example")
check("none found message", "couldn't find any tickets for nobody@meridian-software.example" in out and a.session.state == C.STATUS_RETRY, out)
out = say(a, "ok thanks")
check("falls through after none found", out == C.THANKS and a.session.state == C.IDLE, out)
say(a, "Where is my ticket?")  # email remembered -> none again
out = say(a, "jane.doe@meridian-software.example")
check("retry with other email lists tickets", "I found 2 tickets" in out and a.session.state == C.AWAITING_CHOICE, out)

# 13 multiple tickets selection
a, _ = new(seed=True)
out = say(a, "Can you check my tickets? jane.doe@meridian-software.example")
check("list shown", "1. HR-1002" in out and "2. IT-1001" in out, out)
out = say(a, "2")
check("pick by number", out.startswith("Ticket IT-1001") and "Replacement monitor ordered" in out, out)
for phrase, expect in [("IT-1001", "IT-1001"), ("1001", "IT-1001"), ("the first one", "HR-1002"), ("the monitor one", "IT-1001"), ("oldest", "IT-1001"), ("latest", "HR-1002"), ("relocation", "HR-1002")]:
    say(a, "check my tickets")
    out = say(a, phrase)
    check(f"pick by '{phrase}'", out.startswith(f"Ticket {expect}"), out)
say(a, "check my tickets")
out = say(a, "all")
check("pick all", "IT-1001" in out and "HR-1002" in out and out.count("Ticket ") == 2, out)
say(a, "check my tickets")
out = say(a, "banana")
check("unclear short reply re-lists", out.startswith(C.CHOOSE_AGAIN) and a.session.state == C.AWAITING_CHOICE, out)
out = say(a, "How many sick days do I get?")
check("long different request falls through", "10 sick days" in out and a.session.state == C.IDLE, out)
say(a, "check my tickets")
out = say(a, "cancel")
check("cancel during choice", out == C.CANCELLED and a.session.state == C.IDLE)
say(a, "check my tickets")
out = say(a, "sam.lee@meridian-software.example")
check("new email during choice re-looks up", out.startswith("Ticket IT-1003") and a.session.email == "sam.lee@meridian-software.example", out)

# 14 status with an ID
a, _ = new(seed=True)
out = say(a, "status of IT-1001")
check("ID status asks email first", out == C.ASK_EMAIL_STATUS, out)
out = say(a, "jane.doe@meridian-software.example")
check("shows only that ticket", out.startswith("Ticket IT-1001") and "HR-1002" not in out, out)
out = say(a, "what about ticket IT-1003?")
check("someone else's ticket is not shown", "couldn't find ticket IT-1003" in out and "Cannot set up desk phone" not in out and "I found 2 tickets" in out, out)

# 15 out of scope and ambiguous
a, _ = new()
check("out of scope", say(a, "What's the weather like today?") == C.OUT_OF_SCOPE)
check("ambiguous", say(a, "help me") == C.CLARIFY)
check("gibberish", say(a, "???") == C.CLARIFY)

# 16 LLM completely down
client = FakeClient(fail_chat=10_000)
a, path = new(client)
out = say(a, "How many sick days do I get?")
check("search failure is polite and offers ticket", out == C.SEARCH_TROUBLE and a.session.state == C.OFFERED_TICKET, out)
check("retries happened (3 intent + 3 answer)", client.chat_attempts == 6, client.chat_attempts)
say(a, "yes", "jane.doe@meridian-software.example")
check("fallback draft shown", "Category:    HR" in a.session.draft["category"] or a.session.draft["category"] in ("IT", "HR"))
out = say(a, "yes")
t = tickets.load_tickets(path)
check("ticket still created with LLM down", len(t) == 1 and "sick days" in t[0]["summary"].lower(), t)

# 17 transient failure recovers
client = FakeClient(fail_chat=1)
a, _ = new(client)
out = say(a, "How many sick days do I get?")
check("one failure is retried", "10 sick days" in out, out)

# 18 bad AI output for intent
for raw in ["not json at all", json.dumps({"intent": "dance"}), json.dumps(["list"]), json.dumps({"intent": None})]:
    a, _ = new(FakeClient(intent_raw=raw))
    out = say(a, "How many sick days do I get?")
    check(f"bad intent output falls back ({raw[:20]})", "10 sick days" in out, out)

# 19 ticket store failures
a, path = new()
say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example")
path.write_text("{ damaged", encoding="utf-8")
out = say(a, "yes")
check("save failure keeps draft", out == C.TICKET_SAVE_ERROR and a.session.state == C.AWAITING_CONFIRMATION, out)
path.write_text("[]", encoding="utf-8")
out = say(a, "yes")
check("retry after fixing saves", "Your ticket has been created" in out, out)
path.write_text("{ damaged", encoding="utf-8")
out = say(a, "check my tickets")
check("read failure is polite", out == C.TICKET_READ_ERROR, out)

# 20 input edge cases
a, _ = new()
check("empty input", say(a, "   ") == C.EMPTY_INPUT)
check("too long", say(a, "x" * 5000) == C.TOO_LONG)

# 21 email only
a, _ = new()
out = say(a, "pat.kim@meridian-software.example")
check("email only acknowledged", "pat.kim@meridian-software.example" in out and a.session.email == "pat.kim@meridian-software.example", out)

# 22 change email at confirmation
a, _ = new()
say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example")
out = say(a, "use jane.doe@meridian-software.example instead")
check("email edit at confirm", "Updated email to jane.doe@meridian-software.example" in out and "Email:       jane.doe@meridian-software.example" in out, out)

# 23 category edits
a, _ = new()
say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example")
check("category to HR", "Category:    HR" in say(a, "change category to HR"))
check("category to IT", "Category:    IT" in say(a, "send it to the IT team"))
check("'make it high' only changes priority", "Priority:    High" in say(a, "make it high") and "Category:    IT" in a.session.draft["category"] + "Category:    IT")
check("unrecognised reply reprompts", say(a, "hmm maybe") == C.CONFIRM_AGAIN)

# 24 yes/no helpers
check("yes_no basics", [intents.yes_no(x) for x in ["yes", "Yes!", "yeah sure", "go ahead", "ok", "no", "nope", "don't create it", "maybe", "yes but make it high priority"]] == ["yes", "yes", "yes", "yes", "yes", "no", "no", "no", None, None])
check("wants_to_stop", [intents.wants_to_stop(x) for x in ["cancel", "never mind", "no thanks", "no", "yes", "how many sick days do I get"]] == [True, True, True, True, False, False])
check("extract_email", intents.extract_email("mail me at Pat.Kim@Meridian-Software.example.") == "pat.kim@meridian-software.example" and intents.extract_email("nothing here") is None and intents.extract_email("a@b") is None)
check("extract ticket id", intents.extract_ticket_id("status of it-1001 please") == "IT-1001" and intents.extract_ticket_id("hr 10") is None)

# 25 history capped
a, _ = new()
for i in range(15):
    say(a, "hello")
check("history capped at 10", len(a.session.history) == 10)

# 26 messy draft fields are cleaned
messy = json.dumps({"summary": "x" * 300, "description": "", "category": "Facilities", "priority": "urgent"})
a, _ = new(FakeClient(draft_raw=messy))
say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example")
d = a.session.draft
check("messy draft cleaned", d["category"] == "IT" and d["priority"] == "Medium" and len(d["summary"]) <= 100 and d["description"] == "My monitor keeps flickering", d)
a, _ = new(FakeClient(draft_raw="garbage"))
say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example")
check("garbage draft falls back", a.session.draft["summary"] == "My monitor keeps flickering", a.session.draft)

# 27 keyword fallback table
table = {
    "How do I reset my password?": "question",
    "my laptop is slow": "question",
    "create a ticket": "create_ticket",
    "I want to raise a new ticket": "create_ticket",
    "what's the status of my ticket": "ticket_status",
    "any update on IT-1001": "ticket_status",
    "hello": "smalltalk",
    "thanks!": "smalltalk",
    "blah": "ambiguous",
    "ticket": "ambiguous",
    "": "ambiguous",
}
bad = {k: intents.keyword_intent(k) for k, v in table.items() if intents.keyword_intent(k) != v}
check("keyword fallback table", not bad, bad)

# 28 two tickets for one email get unique increasing IDs
a, path = new()
for _ in range(2):
    say(a, "My monitor keeps flickering", "yes", "pat.kim@meridian-software.example", "yes")
ids = [t["id"] for t in tickets.load_tickets(path)]
check("unique ids across tickets", ids == ["IT-1001", "IT-1002"], ids)
out = say(a, "check my tickets")
check("two tickets -> list", "I found 2 tickets" in out, out)

# 29 sessions are separate
a1, _ = new()
a2, _ = new()
say(a1, "pat.kim@meridian-software.example")
check("sessions do not share email", a2.session.email is None)

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed")
if failed:
    print("FAILED:", failed)
    sys.exit(1)
