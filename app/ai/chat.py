"""Chat assistant: context building and the built-in rule-based replies.

The chat can answer two kinds of question:

* how to use the tracker ("how do I add an application?")
* questions about the user's own saved applications ("how many interviews?")

The context sent to the model holds only company, role, status and dates
(never notes or links), and at most MAX_APPLICATIONS of the newest entries.
Exact counts per status are always included.
"""

import re
from datetime import date

MAX_APPLICATIONS = 40
FOLLOW_UP_DAYS = 14

STATUS_ORDER = ("Applied", "Interview", "Assessment", "Offer", "Rejected")


# ------------------------------------------------------------- context

def make_context(rows: list[dict], today: date, by_status: dict | None = None) -> dict:
    """Build the compact context from application rows.

    ``rows`` are dicts with company, role, status and applied_on (a date).
    ``by_status`` may carry the exact counts when ``rows`` is only the newest
    part of a longer list; otherwise it is counted from ``rows``.
    """
    ordered = sorted(
        rows, key=lambda row: (row["applied_on"], row.get("id", 0)), reverse=True
    )
    shown = ordered[:MAX_APPLICATIONS]

    counts = dict(by_status) if by_status else {name: 0 for name in STATUS_ORDER}
    if not by_status:
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1

    return {
        "today": today.isoformat(),
        "total": sum(counts.values()),
        "by_status": counts,
        "shown": len(shown),
        "applications": [
            {
                "company": row["company"],
                "role": row["role"],
                "status": row["status"],
                "applied_on": row["applied_on"].isoformat(),
                "days_ago": (today - row["applied_on"]).days,
            }
            for row in shown
        ],
    }


def build_context(db, today: date | None = None) -> dict:
    """Read the saved applications (read-only) and build the context."""
    from sqlalchemy import func

    from app import models

    today = today or date.today()
    newest = (
        db.query(models.JobApplication)
        .order_by(
            models.JobApplication.applied_on.desc(),
            models.JobApplication.id.desc(),
        )
        .limit(MAX_APPLICATIONS)
        .all()
    )
    counts = {name: 0 for name in STATUS_ORDER}
    for status_name, number in (
        db.query(models.JobApplication.status, func.count())
        .group_by(models.JobApplication.status)
        .all()
    ):
        counts[status_name] = number

    rows = [
        {
            "id": item.id, "company": item.company, "role": item.role,
            "status": item.status, "applied_on": item.applied_on,
        }
        for item in newest
    ]
    return make_context(rows, today, counts)


# ------------------------------------------------------- rule-based chat

HELP_TOPICS = [
    (
        r"\b(add|create|new|log|save)\b.*\b(application|job)\b|\badd\b",
        "To add an application, fill in the form on the dashboard (company, "
        "role, status, date, notes) and press Save. To fill it faster, open "
        "the AI Assistant panel at the bottom, paste a job posting and use "
        "auto-fill.",
    ),
    (
        r"\b(edit|update|change|move)\b",
        "Use the Edit button on an application's card to change its details. "
        "To move it to a new stage (for example Applied to Interview), change "
        "its status there and save.",
    ),
    (
        r"\b(delete|remove)\b",
        "Use the Delete button on an application's card. Deleting cannot be "
        "undone.",
    ),
    (
        r"\b(search|find|filter|sort|order)\b",
        "Use the toolbar above the list: type in the search box to match a "
        "company or role, pick a status to filter, and choose a sort order "
        "(newest, oldest or company A to Z).",
    ),
    (
        r"\b(resume|cv)\b",
        "Open the AI Assistant panel and use Resume match: paste your resume "
        "and a job description to see matched and missing skills. Your "
        "resume is not stored.",
    ),
    (
        r"\b(email|recruiter|mail)\b",
        "In the AI Assistant panel, paste a recruiter email into the email "
        "box. It suggests a status (for example Interview or Rejected) and "
        "any dates. It only suggests: nothing changes until you save.",
    ),
    (
        r"\b(draft|cover letter|follow.?up (email|message)|message)\b",
        "In the AI Assistant panel, use Write draft to create a cover letter, "
        "follow-up or recruiter message. You can edit it and copy it.",
    ),
    (
        r"\b(ai|assistant|auto.?fill|ollama|model)\b",
        "The AI Assistant panel (sidebar link, bottom of the page) can fill "
        "the form from a job posting, read recruiter emails, match your "
        "resume and write drafts. It uses a built-in rule-based engine, or a "
        "real model on your PC if Ollama is turned on.",
    ),
    (
        r"\b(status|stage|statuses|stages)\b.*\b(mean|are|available|types?)\b"
        r"|\bwhat (are|is) .*status",
        "Statuses are Applied, Interview, Assessment, Offer and Rejected.",
    ),
    (
        r"\b(privacy|private|secure|data|stored)\b",
        "Your applications stay in your own database. The chat only reads "
        "company, role, status and dates (not notes or links). With the "
        "rule-based engine or Ollama nothing leaves your computer.",
    ),
]

SUGGESTIONS_DEFAULT = [
    "How many applications do I have?",
    "Which ones need a follow-up?",
    "How do I add an application?",
]


def _has(text: str, pattern: str) -> bool:
    return re.search(pattern, text) is not None


def _label(app: dict) -> str:
    return f"{app['company']} ({app['role']})"


def _list(apps: list[dict], limit: int = 8) -> str:
    items = [f"- {_label(app)}" for app in apps[:limit]]
    if len(apps) > limit:
        items.append(f"- and {len(apps) - limit} more")
    return "\n".join(items)


def _reply(text: str, suggestions: list[str] | None = None) -> dict:
    return {"reply": text, "suggestions": (suggestions or [])[:4]}


def _help_reply(message: str) -> dict | None:
    for pattern, answer in HELP_TOPICS:
        if _has(message, pattern):
            return _reply(answer, ["How many applications do I have?"])
    return None


def chat_reply(payload: dict) -> dict:
    original = payload["message"].strip()
    message = original.lower()
    context = payload["context"]
    apps = context["applications"]
    counts = context["by_status"]
    total = context["total"]
    capped = total > len(apps)
    note = (
        f"\n(Lists show your {len(apps)} newest applications; counts cover all "
        f"{total}.)" if capped else ""
    )

    # --- greetings and thanks
    if _has(message, r"^(hi|hello|hey|hii|good (morning|afternoon|evening))\b"):
        return _reply(
            "Hi! I'm the CareerTrack assistant. I can answer questions about "
            "your applications and explain how to use the tracker.",
            SUGGESTIONS_DEFAULT,
        )
    if _has(message, r"\b(thanks|thank you|thx)\b"):
        return _reply("You're welcome! Ask me anything else about your applications.")
    if _has(message, r"^(bye|goodbye|see you)\b"):
        return _reply("Good luck with your applications!")

    # --- "how do I..." questions are about the app, not the data
    if _has(
        message,
        r"\bhow (do|can|to|would)\b|\bwhere (do|can)\b|\bwhat can you\b"
        r"|\bhelp\b",
    ):
        if _has(message, r"\bwhat can you\b|^help\b|\bhelp me\b$"):
            return _reply(
                "I can tell you how many applications you have at each stage, "
                "which ones need a follow-up, your latest or oldest "
                "applications, and look up a company. I can also explain how "
                "to add, edit, search or filter applications and use the AI "
                "tools.",
                SUGGESTIONS_DEFAULT,
            )
        found = _help_reply(message)
        if found:
            return found

    if total == 0:
        return _help_reply(message) or _reply(
            "You haven't added any applications yet. Use the form on the "
            "dashboard to add your first one, then ask me about it.",
            ["How do I add an application?"],
        )

    # --- a specific company
    matched = [
        app for app in apps
        if len(app["company"]) >= 3 and app["company"].lower() in message
    ]
    if matched:
        lines = [
            f"- {app['company']} ({app['role']}): {app['status']}, applied on "
            f"{app['applied_on']} ({app['days_ago']} days ago)"
            for app in matched[:6]
        ]
        return _reply(
            "Here is what I found:\n" + "\n".join(lines),
            ["Which ones need a follow-up?"],
        )

    # --- asked about a company that is not saved
    unknown = re.search(
        r"\b(?:status|update|news) (?:of|on|for|about|at|with)\s+(?:my\s+)?"
        r"(?:the\s+)?([a-z0-9][a-z0-9&.' -]{1,40})",
        original,
        re.IGNORECASE,
    )
    if unknown:
        name = unknown.group(1).strip(" ?.!")
        return _reply(
            f"I couldn't find an application for '{name}' in your tracker. "
            "Check the spelling, or add it with the form on the dashboard.",
            ["How many applications do I have?"],
        )

    # --- follow-up (Applied for a while with no answer)
    if _has(
        message,
        r"follow.?up|no (reply|response)|haven'?t heard|not heard|chase|nudge",
    ):
        waiting = [
            app for app in apps
            if app["status"] == "Applied" and app["days_ago"] >= FOLLOW_UP_DAYS
        ]
        waiting.sort(key=lambda app: -app["days_ago"])
        if not waiting:
            return _reply(
                f"Nothing needs a follow-up right now. No application has been "
                f"in Applied for {FOLLOW_UP_DAYS} days or more.{note}",
                ["How many applications do I have?"],
            )
        lines = [
            f"- {_label(app)}: applied {app['days_ago']} days ago"
            for app in waiting[:8]
        ]
        return _reply(
            f"{len(waiting)} application(s) have been in Applied for "
            f"{FOLLOW_UP_DAYS}+ days, so a polite follow-up could help:\n"
            + "\n".join(lines) + note,
            ["How do I write a follow-up message?"],
        )

    # --- rates
    if _has(message, r"response rate|offer rate|success rate|conversion"):
        if total == 0:
            return _reply("There is no data yet.")
        responded = total - counts.get("Applied", 0)
        rate = round(responded * 100 / total)
        offers = round(counts.get("Offer", 0) * 100 / total)
        return _reply(
            f"Your response rate is {rate}% ({responded} of {total} applications "
            f"have moved past Applied). Your offer rate is {offers}%.",
            ["Which ones need a follow-up?"],
        )

    # --- one status
    status_patterns = [
        ("Interview", r"interview"),
        ("Assessment", r"assessment|online test|coding test|\btests?\b"),
        ("Offer", r"\boffers?\b"),
        ("Rejected", r"reject|turned down|declined"),
        ("Applied", r"pending|still waiting|awaiting|only applied|status applied"),
    ]
    for status_name, pattern in status_patterns:
        if _has(message, pattern):
            of_status = [app for app in apps if app["status"] == status_name]
            number = counts.get(status_name, 0)
            if number == 0:
                return _reply(
                    f"You have no applications in {status_name} right now.",
                    ["How many applications do I have?"],
                )
            return _reply(
                f"You have {number} application(s) in {status_name}:\n"
                + _list(of_status) + note,
                ["Which ones need a follow-up?"],
            )

    # --- latest / oldest
    if _has(message, r"latest|most recent|newest|last (one|application)|recent"):
        newest = apps[:3]
        lines = [
            f"- {_label(app)}: {app['status']}, applied {app['applied_on']}"
            for app in newest
        ]
        return _reply("Your latest applications:\n" + "\n".join(lines))
    if _has(message, r"oldest|earliest|first application|longest"):
        oldest = sorted(apps, key=lambda app: -app["days_ago"])[:3]
        lines = [
            f"- {_label(app)}: {app['status']}, applied {app['applied_on']}"
            for app in oldest
        ]
        return _reply("Your oldest applications:\n" + "\n".join(lines) + note)

    # --- totals and overview
    if _has(
        message,
        r"how many|total|overview|summary|summarise|summarize|stats|progress"
        r"|status",
    ):
        parts = ", ".join(
            f"{counts.get(name, 0)} {name}" for name in STATUS_ORDER
            if counts.get(name, 0)
        )
        return _reply(
            f"You have {total} application(s): {parts}.",
            ["Which ones need a follow-up?", "Show my latest applications"],
        )

    # --- help topics without "how do I"
    found = _help_reply(message)
    if found:
        return found

    return _reply(
        "I'm not sure about that one. I can tell you how many applications "
        "you have at each stage, which need a follow-up, your latest or "
        "oldest applications, or look up a company. I can also explain how to "
        "use the tracker.",
        SUGGESTIONS_DEFAULT,
    )
