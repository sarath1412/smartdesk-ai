import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

TICKETS_FILE = os.environ.get("TICKETS_FILE", "tickets.json")
CATEGORIES = ("IT", "HR")
PRIORITIES = ("Low", "Medium", "High", "Critical")
STATUSES = ("Open", "In Progress", "Resolved", "Closed")
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def now_text():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def is_valid_email(email):
    return bool(email) and bool(EMAIL_PATTERN.match(email.strip()))


def load_tickets(path=None):
    path = Path(path or TICKETS_FILE)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"The ticket file {path} is damaged and could not be read."
        ) from error


def save_tickets(tickets, path=None):
    path = Path(path or TICKETS_FILE)
    path.write_text(json.dumps(tickets, indent=2), encoding="utf-8")


def next_ticket_number(tickets):
    numbers = [int(ticket["id"].split("-")[1]) for ticket in tickets]
    return max(numbers, default=1000) + 1


def create_ticket(email, summary, description, category, priority="Medium", path=None):
    email = (email or "").strip()
    summary = (summary or "").strip()
    description = (description or "").strip()
    category = (category or "").strip().upper()
    priority = (priority or "Medium").strip().capitalize()

    if not is_valid_email(email):
        raise ValueError("Please provide a valid email address.")
    if not summary:
        raise ValueError("A ticket needs a short summary.")
    if not description:
        raise ValueError("A ticket needs a description.")
    if category not in CATEGORIES:
        raise ValueError("Category must be IT or HR.")
    if priority not in PRIORITIES:
        raise ValueError("Priority must be Low, Medium, High or Critical.")

    tickets = load_tickets(path)
    ticket = {
        "id": f"{category}-{next_ticket_number(tickets)}",
        "email": email.lower(),
        "summary": summary,
        "description": description,
        "category": category,
        "priority": priority,
        "status": "Open",
        "created_at": now_text(),
        "comments": [],
    }
    tickets.append(ticket)
    save_tickets(tickets, path)
    return ticket


def find_tickets(email, path=None):
    email = (email or "").strip().lower()
    matches = [t for t in load_tickets(path) if t["email"] == email]
    return sorted(matches, key=lambda t: int(t["id"].split("-")[1]), reverse=True)


def get_ticket(ticket_id, path=None):
    ticket_id = (ticket_id or "").strip().upper()
    for ticket in load_tickets(path):
        if ticket["id"] == ticket_id:
            return ticket
    return None


def update_status(ticket_id, status, comment=None, path=None):
    canonical = {name.lower(): name for name in STATUSES}
    status_key = (status or "").strip().lower()
    if status_key not in canonical:
        raise ValueError("Status must be Open, In Progress, Resolved or Closed.")

    ticket_id = (ticket_id or "").strip().upper()
    tickets = load_tickets(path)
    for ticket in tickets:
        if ticket["id"] == ticket_id:
            ticket["status"] = canonical[status_key]
            if comment:
                ticket["comments"].append({"text": comment.strip(), "at": now_text()})
            save_tickets(tickets, path)
            return ticket
    raise ValueError(f"Ticket {ticket_id} was not found.")


def seed_demo_tickets(path=None):
    if load_tickets(path):
        return False

    first = create_ticket(
        "jane.doe@meridian-software.example",
        "Monitor flickering",
        "Employee reports the monitor has been flickering for two days.",
        "IT",
        "Medium",
        path,
    )
    update_status(first["id"], "In Progress", "Replacement monitor ordered, delivery by Thursday.", path)

    create_ticket(
        "jane.doe@meridian-software.example",
        "Question about relocation support",
        "Employee asks whether the company offers help with relocating to a new city.",
        "HR",
        "Low",
        path,
    )

    third = create_ticket(
        "sam.lee@meridian-software.example",
        "Cannot set up desk phone",
        "Employee needs help setting up a desk phone at their new desk.",
        "IT",
        "Low",
        path,
    )
    update_status(third["id"], "Resolved", "Phone installed and tested.", path)
    return True


def show(ticket):
    print(f"{ticket['id']} | {ticket['status']} | {ticket['priority']} | {ticket['summary']}")
    for comment in ticket["comments"]:
        print(f"    update ({comment['at']}): {comment['text']}")


def demo():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "demo_tickets.json"
        print("Creating two tickets for the same email...")
        a = create_ticket("Jane.Doe@Meridian-Software.example", "VPN keeps dropping", "VPN disconnects every few minutes at home.", "it", "high", path)
        b = create_ticket("jane.doe@meridian-software.example", "Parental leave question", "Needs details on parental leave for adoption.", "HR", None, path)
        print("Created:", a["id"], "and", b["id"])

        print("\nUpdating the first ticket...")
        update_status(a["id"], "in progress", "Network team is investigating.", path)

        print("\nAll tickets for jane.doe@meridian-software.example (newest first):")
        for ticket in find_tickets("JANE.DOE@meridian-software.example", path):
            show(ticket)

        print("\nTickets for an unknown email:", find_tickets("nobody@meridian-software.example", path))

        print("\nTrying to create a ticket with a bad email...")
        try:
            create_ticket("not-an-email", "Test", "Test", "IT", None, path)
        except ValueError as error:
            print("Rejected:", error)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "seed":
        if seed_demo_tickets():
            print(f"Added 3 demo tickets to {TICKETS_FILE}.")
        else:
            print(f"{TICKETS_FILE} already has tickets, so nothing was added.")
    else:
        demo()
