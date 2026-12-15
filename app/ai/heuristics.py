"""Rule-based logic behind the built-in mock provider.

These functions are deterministic and need no API key, no network and no
cost. They are intentionally simple keyword and pattern rules, so they are
less capable than a real language model. They exist so the whole AI
pipeline (prompts, validation, caching, usage logging, tests, CI) can be
built and verified before a real model is plugged in.
"""

import re
from datetime import date

# Canonical skill name -> accepted spellings in text.
SKILLS: dict[str, list[str]] = {
    "Python": ["Python"],
    "FastAPI": ["FastAPI"],
    "Django": ["Django"],
    "Flask": ["Flask"],
    "SQL": ["SQL"],
    "PostgreSQL": ["PostgreSQL", "Postgres"],
    "MySQL": ["MySQL"],
    "MongoDB": ["MongoDB"],
    "Docker": ["Docker"],
    "Kubernetes": ["Kubernetes", "K8s"],
    "AWS": ["AWS", "Amazon Web Services"],
    "Azure": ["Azure"],
    "GCP": ["GCP", "Google Cloud"],
    "Linux": ["Linux"],
    "Git": ["Git"],
    "GitHub Actions": ["GitHub Actions"],
    "CI/CD": ["CI/CD", "CI CD"],
    "Terraform": ["Terraform"],
    "JavaScript": ["JavaScript"],
    "TypeScript": ["TypeScript"],
    "React": ["React"],
    "Node.js": ["Node.js", "NodeJS"],
    "Java": ["Java"],
    "C": ["C"],
    "C++": ["C++"],
    "Embedded C": ["Embedded C"],
    "Arduino": ["Arduino"],
    "ESP32": ["ESP32"],
    "Raspberry Pi": ["Raspberry Pi"],
    "IoT": ["IoT", "Internet of Things"],
    "RTOS": ["RTOS", "FreeRTOS"],
    "MQTT": ["MQTT"],
    "UART": ["UART"],
    "I2C": ["I2C"],
    "SPI": ["SPI"],
    "Verilog": ["Verilog"],
    "VHDL": ["VHDL"],
    "MATLAB": ["MATLAB"],
    "REST APIs": ["REST API", "REST APIs", "RESTful"],
    "Machine Learning": ["Machine Learning"],
    "Pandas": ["Pandas"],
    "NumPy": ["NumPy"],
    "Data Structures": ["Data Structures", "DSA"],
    "HTML": ["HTML"],
    "CSS": ["CSS"],
}

# Single-letter names must match exactly, so "c" in prose is not a skill.
CASE_SENSITIVE = {"C", "Go"}

_SKILL_PATTERNS: dict[str, re.Pattern[str]] = {}
for _skill, _aliases in SKILLS.items():
    _body = "|".join(re.escape(alias) for alias in _aliases)
    _flags = 0 if _skill in CASE_SENSITIVE else re.IGNORECASE
    _SKILL_PATTERNS[_skill] = re.compile(
        rf"(?<![A-Za-z0-9+#])(?:{_body})(?![A-Za-z0-9+#])", _flags
    )


def find_skills(text: str) -> list[str]:
    # "Embedded C" should not also count as a separate "C" skill.
    without_embedded_c = _SKILL_PATTERNS["Embedded C"].sub(" ", text)

    found = []
    for skill, pattern in _SKILL_PATTERNS.items():
        haystack = without_embedded_c if skill == "C" else text
        if pattern.search(haystack):
            found.append(skill)

    return found


# ---------- job extraction ----------

def _labelled(text: str, labels: str) -> str | None:
    match = re.search(
        rf"^\s*(?:{labels})\s*[:\-]\s*(.+?)\s*$",
        text,
        re.IGNORECASE | re.MULTILINE
    )
    return match.group(1).strip()[:100] if match else None


def extract_job(text: str) -> dict:
    company = _labelled(text, "company|employer|organization|organisation")
    role = _labelled(text, "role|job title|title|position")
    location = _labelled(text, "location|work location|based in")

    if role is None or company is None:
        first_line = next(
            (line.strip() for line in text.splitlines() if line.strip()), ""
        )
        match = re.match(
            r"^(?P<role>[^@\n]{3,80}?)\s+(?:at|@)\s+(?P<company>.{2,60})$",
            first_line,
            re.IGNORECASE
        )
        if match:
            role = role or match.group("role").strip()
            company = company or match.group("company").strip(" .")
        elif role is None and 3 <= len(first_line) <= 80:
            role = first_line

    if location is None and re.search(r"\bremote(ly)?\b", text, re.IGNORECASE):
        location = "Remote"

    lowered = text.lower()
    if re.search(r"\bintern(ship)?\b", lowered):
        level = "Internship"
    elif re.search(r"\b(freshers?|entry[- ]level|graduates?)\b", lowered):
        level = "Entry level"
    elif re.search(r"\bsenior\b", lowered):
        level = "Senior"
    else:
        level = None

    url = re.search(r"https?://[^\s)>\]]+", text)

    return {
        "company": company,
        "role": role,
        "location": location,
        "skills": find_skills(text),
        "experience_level": level,
        "job_url": url.group(0).rstrip(".,") if url else None,
    }


# ---------- email analysis ----------

REJECTION = [
    "unfortunately", "regret to inform", "not moving forward",
    "will not be proceeding", "not been selected", "not be moving forward",
    "decided to move forward with other", "unable to offer you",
]
OFFER = [
    "pleased to offer", "happy to offer", "offer letter",
    "offer of employment", "extend an offer", "we would like to offer",
]
ASSESSMENT = [
    "assessment", "coding test", "online test", "hackerrank",
    "coding challenge", "take-home", "aptitude test",
]
INTERVIEW = [
    "interview", "schedule a call", "technical round", "hr round",
    "phone screen", "meet with our team",
]

_MONTH = (
    r"(?P<mon>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
)
_MONTH_INDEX = {
    name: index for index, name in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun",
         "jul", "aug", "sep", "oct", "nov", "dec"], start=1
    )
}
_DATE_PATTERNS = [
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b"),
    re.compile(
        rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH},?\s+"
        r"(?P<y>\d{4})\b",
        re.IGNORECASE
    ),
    re.compile(
        rf"\b{_MONTH}\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})\b",
        re.IGNORECASE
    ),
]


def find_dates(text: str) -> list[str]:
    found: set[str] = set()

    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            groups = match.groupdict()
            month = (
                int(groups["m"]) if "m" in groups and groups["m"]
                else _MONTH_INDEX[groups["mon"].lower()[:3]]
            )
            try:
                found.add(
                    date(int(groups["y"]), month, int(groups["d"])).isoformat()
                )
            except ValueError:
                continue  # for example 31 February

    return sorted(found)


def _hits(text: str, phrases: list[str]) -> list[str]:
    return [phrase for phrase in phrases if phrase in text]


def analyse_email(text: str) -> dict:
    lowered = text.lower()

    # Order matters: "unfortunately ... unable to offer" must be a rejection.
    for status, phrases in (
        ("Rejected", REJECTION),
        ("Offer", OFFER),
        ("Assessment", ASSESSMENT),
        ("Interview", INTERVIEW),
    ):
        hits = _hits(lowered, phrases)
        if hits:
            confidence = "high" if len(hits) >= 2 or status in (
                "Offer", "Rejected"
            ) else "medium"
            break
    else:
        status, hits, confidence = None, [], "low"

    first_sentence = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))[0]

    return {
        "suggested_status": status,
        "confidence": confidence,
        "reasons": hits,
        "dates": find_dates(text),
        "summary": first_sentence[:200],
    }


# ---------- resume match ----------

def match_resume(resume_text: str, job_text: str) -> dict:
    required = find_skills(job_text)
    have = set(find_skills(resume_text))

    matched = [skill for skill in required if skill in have]
    missing = [skill for skill in required if skill not in have]
    percent = round(len(matched) * 100 / len(required)) if required else 0

    suggestions = [
        f"If you have real experience with {skill}, add it to your resume "
        "with a project or result that shows it."
        for skill in missing[:3]
    ]
    if required and percent < 50:
        suggestions.append(
            "Many required skills are missing. Consider whether this role "
            "fits now, or build a small project that covers them."
        )
    if not required:
        suggestions.append(
            "No known skills were found in the job description, so no match "
            "score could be calculated."
        )

    return {
        "match_percent": percent,
        "matched_skills": matched,
        "missing_skills": missing,
        "suggestions": suggestions,
        "note": (
            "Keyword-based estimate from a fixed skill list. It does not "
            "judge the quality of your experience."
        ),
    }


# ---------- drafts ----------

def draft_message(payload: dict) -> dict:
    name = payload.get("candidate_name") or "[Your Name]"
    company = payload["company"]
    role = payload["role"]
    tone = payload.get("tone", "formal")
    kind = payload["kind"]

    shared: list[str] = []
    if payload.get("resume_text") and payload.get("job_text"):
        shared = match_resume(payload["resume_text"], payload["job_text"])[
            "matched_skills"
        ][:3]
    skills_line = (
        f" My background includes {', '.join(shared)}, which matches what "
        "you are looking for."
        if shared else ""
    )

    greeting = {
        "formal": "Dear Hiring Manager,",
        "friendly": "Hi there,",
        "concise": "Hello,",
    }[tone]
    closing = {
        "formal": f"Yours sincerely,\n{name}",
        "friendly": f"Thanks so much,\n{name}",
        "concise": f"Regards,\n{name}",
    }[tone]

    if kind == "cover_letter":
        subject = f"Application for {role}"
        body = (
            f"{greeting}\n\nI am writing to apply for the {role} position at "
            f"{company}.{skills_line} I would welcome the chance to discuss "
            f"how I can contribute to your team.\n\n{closing}"
        )
    elif kind == "follow_up":
        subject = f"Following up on my {role} application"
        body = (
            f"{greeting}\n\nI applied for the {role} role at {company} and "
            "wanted to check on the status of my application. I remain very "
            "interested and am happy to share any further information.\n\n"
            f"{closing}"
        )
    else:
        subject = None
        body = (
            f"{greeting}\n\nI came across the {role} opening at {company} and "
            f"would love to connect.{skills_line} Could we find a few minutes "
            f"to talk?\n\n{closing}"
        )

    return {"subject": subject, "body": body}
