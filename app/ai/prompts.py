"""Versioned prompt loading.

Prompts live in app/ai/prompts/<task>_<version>.txt. To change a prompt,
add a new file (for example extract_job_v2.txt) and bump the version below.
The version is returned with every AI response and written to the usage
log, so results can always be traced back to the prompt that produced them.
"""

from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

PROMPT_VERSIONS: dict[str, str] = {
    "extract_job": "v1",
    "parse_email": "v1",
    "match_resume": "v1",
    "draft": "v1",
    "chat": "v1",
}


@lru_cache
def load_prompt(task: str) -> tuple[str, str]:
    """Return (version, prompt_text) for a task."""
    version = PROMPT_VERSIONS[task]
    path = PROMPT_DIR / f"{task}_{version}.txt"
    return version, path.read_text(encoding="utf-8")
