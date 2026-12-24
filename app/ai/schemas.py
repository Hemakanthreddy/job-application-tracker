from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas import ApplicationStatus

MAX_TEXT_CHARS = 20_000


class AIMeta(BaseModel):
    prompt_version: str
    provider: str
    cached: bool


# ---------- job extraction ----------

class TextInput(BaseModel):
    text: str = Field(min_length=20, max_length=MAX_TEXT_CHARS)


class JobExtraction(BaseModel):
    company: str | None = None
    role: str | None = None
    location: str | None = None
    skills: list[str] = Field(default_factory=list)
    experience_level: str | None = None
    job_url: str | None = None


class JobExtractionResponse(BaseModel):
    result: JobExtraction
    meta: AIMeta


# ---------- email parsing ----------

class EmailAnalysis(BaseModel):
    suggested_status: ApplicationStatus | None = None
    confidence: Literal["high", "medium", "low"] = "low"
    reasons: list[str] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)
    summary: str = ""


class EmailAnalysisResponse(BaseModel):
    result: EmailAnalysis
    meta: AIMeta


# ---------- resume match ----------

class ResumeMatchInput(BaseModel):
    resume_text: str = Field(min_length=20, max_length=MAX_TEXT_CHARS)
    job_text: str = Field(min_length=20, max_length=MAX_TEXT_CHARS)


class ResumeMatch(BaseModel):
    match_percent: int = Field(ge=0, le=100)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)
    note: str = ""


class ResumeMatchResponse(BaseModel):
    result: ResumeMatch
    meta: AIMeta


# ---------- drafts ----------

class DraftInput(BaseModel):
    kind: Literal["cover_letter", "follow_up", "recruiter_message"]
    company: str = Field(min_length=1, max_length=100)
    role: str = Field(min_length=1, max_length=100)
    tone: Literal["formal", "friendly", "concise"] = "formal"
    candidate_name: str | None = Field(default=None, max_length=100)
    resume_text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    job_text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)


class Draft(BaseModel):
    subject: str | None = None
    body: str = Field(min_length=1)


class DraftResponse(BaseModel):
    result: Draft
    meta: AIMeta


# ---------- status ----------

class EmailModelStatus(BaseModel):
    active: bool
    version: str | None = None
    message: str


class AIStatus(BaseModel):
    provider: str
    engine: Literal["rule-based", "language model"]
    model: str | None = None
    reachable: bool | None = Field(
        default=None, description="Only set when ?check=true was used."
    )
    model_available: bool | None = Field(
        default=None, description="Only set when ?check=true was used."
    )
    email_model: EmailModelStatus | None = Field(
        default=None,
        description="Trained email classifier (only used by the rule-based engine).",
    )
    message: str


# ---------- usage ----------

def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class UsageEvent(BaseModel):
    at: str = Field(default_factory=_now)
    task: str
    prompt_version: str
    provider: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cached: bool
    success: bool


class UsageGroup(BaseModel):
    """Usage for one task or one provider."""

    name: str
    calls: int
    cache_hits: int
    failures: int
    avg_live_latency_ms: float
    input_tokens: int
    output_tokens: int


class UsageSummary(BaseModel):
    total_calls: int
    cache_hits: int
    failures: int
    avg_latency_ms: float
    input_tokens: int
    output_tokens: int
    calls_by_task: dict[str, int]
    recent: list[UsageEvent]
    # "Live" calls actually reached the AI engine: not served from the
    # cache and not failed. Cached answers take ~0 ms, so mixing them in
    # would hide how slow the engine really is.
    live_calls: int = 0
    cache_hit_rate: float = 0.0  # percent of all calls
    failure_rate: float = 0.0  # percent of all calls
    avg_live_latency_ms: float = 0.0
    p95_live_latency_ms: float = 0.0
    max_live_latency_ms: float = 0.0
    history_limit: int = 0
    since: str = ""
    by_task: list[UsageGroup] = Field(default_factory=list)
    by_provider: list[UsageGroup] = Field(default_factory=list)


# ---------- feedback ----------

class FeedbackInput(BaseModel):
    rating: Literal["up", "down"]
    message: str = Field(min_length=1, max_length=500)
    reply: str = Field(min_length=1, max_length=2000)
    provider: str = Field(default="", max_length=100)
    prompt_version: str = Field(default="", max_length=20)
    comment: str | None = Field(default=None, max_length=300)


class FeedbackSaved(BaseModel):
    status: Literal["saved"] = "saved"


class FeedbackSummary(BaseModel):
    total: int
    helpful: int
    not_helpful: int
    helpful_rate: float  # percent of ratings that were helpful


# ---------- chat ----------

class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=1000)


class ChatInput(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    history: list[ChatTurn] = Field(default_factory=list, max_length=6)

    @model_validator(mode="after")
    def message_cannot_be_blank(self):
        if not self.message.strip():
            raise ValueError("message cannot be blank")
        return self


class ChatReply(BaseModel):
    reply: str = Field(min_length=1, max_length=2000)
    suggestions: list[str] = Field(default_factory=list, max_length=4)


class ChatResponse(BaseModel):
    result: ChatReply
    meta: AIMeta
