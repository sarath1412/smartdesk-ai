from intents import words_of
from llm_utils import ask_json, log
from tickets import CATEGORIES, PRIORITIES

DRAFT_PROMPT = (
    "You help create IT and HR support tickets for employees of Meridian "
    "Software. Using the conversation, write the ticket as JSON with exactly "
    "these keys:\n"
    '"summary": a short title of at most 10 words\n'
    '"description": one to three sentences describing the employee\'s problem or '
    "request, using only what they said. Do not invent details.\n"
    '"category": "IT" for technology issues (computers, devices, accounts, '
    'passwords, VPN, software, network) or "HR" for people topics (leave, pay, '
    "benefits, policies, onboarding, workplace conduct)\n"
    '"priority": one of "Low", "Medium", "High", "Critical". Use "Medium" unless '
    'the employee clearly says otherwise. "High" means they cannot do their '
    'work. "Critical" means a security incident, a company-wide outage or a '
    'safety issue. "Low" means a general request with no urgency.\n'
    "Reply with the JSON only."
)

HR_WORDS = {
    "leave", "vacation", "holiday", "payroll", "salary", "pay", "payslip", "bonus",
    "benefit", "benefits", "insurance", "policy", "hr", "manager", "harassment",
    "harassed", "onboarding", "probation", "maternity", "paternity", "parental",
    "stock", "options", "401k", "expense", "expenses", "reimbursement", "relocation",
}


def shorten(text, limit):
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def guess_category(text):
    return "HR" if set(words_of(text)) & HR_WORDS else "IT"


def fallback_draft(problem):
    return {
        "summary": shorten(problem, 70),
        "description": " ".join(problem.split()),
        "category": guess_category(problem),
        "priority": "Medium",
    }


def clean_draft(data, problem):
    fallback = fallback_draft(problem)
    summary = shorten(str(data.get("summary") or ""), 100) or fallback["summary"]
    description = " ".join(str(data.get("description") or "").split()) or fallback["description"]
    category = str(data.get("category") or "").strip().upper()
    if category not in CATEGORIES:
        category = fallback["category"]
    priority = str(data.get("priority") or "").strip().capitalize()
    if priority not in PRIORITIES:
        priority = "Medium"
    return {
        "summary": summary,
        "description": description,
        "category": category,
        "priority": priority,
    }


def format_history(history, limit=6):
    lines = []
    for role, text in history[-limit:]:
        speaker = "Employee" if role == "user" else "SmartDesk"
        lines.append(f"{speaker}: {text[:300]}")
    return "\n".join(lines)


def draft_ticket(client, problem, history):
    request = f"Conversation so far:\n{format_history(history)}\n\nThe ticket is about: {problem}"
    try:
        return clean_draft(ask_json(client, DRAFT_PROMPT, request), problem)
    except Exception as error:
        log.warning("Ticket drafting fell back to a simple draft: %s", error)
        return fallback_draft(problem)


def apply_edit(draft, text):
    words = words_of(text)
    changes = []
    if len(words) > 10:
        return changes

    for priority in PRIORITIES:
        if priority.lower() in words and draft["priority"] != priority:
            draft["priority"] = priority
            changes.append(f"priority to {priority}")
            break

    new_category = None
    if "hr" in words:
        new_category = "HR"
    elif "it" in words and set(words) & {"category", "department", "team"}:
        new_category = "IT"
    if new_category and draft["category"] != new_category:
        draft["category"] = new_category
        changes.append(f"category to {new_category}")
    return changes


def format_draft(draft, email):
    return (
        "Here is the ticket I'm about to create:\n\n"
        f"  Email:       {email}\n"
        f"  Category:    {draft['category']}\n"
        f"  Priority:    {draft['priority']}\n"
        f"  Summary:     {draft['summary']}\n"
        f"  Description: {draft['description']}\n\n"
        "Shall I create it? Reply yes to confirm or no to cancel. You can also "
        "change the priority, category or email, for example: \"change priority "
        "to High\"."
    )
