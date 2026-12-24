from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.ai import email_model, schemas
from app.ai.chat import build_context
from app.ai.feedback import feedback_store
from app.ai.providers import ProviderError, get_provider
from app.ai.service import AIOutputError, run_task, usage_log
from app.database import get_db

router = APIRouter(prefix="/ai", tags=["ai"])


def _run(task: str, payload: dict, schema):
    try:
        return run_task(task, payload, schema)
    except ProviderError as error:
        # The message is written for users: "Could not connect to Ollama..."
        raise HTTPException(status_code=503, detail=str(error)) from error
    except AIOutputError as error:
        raise HTTPException(
            status_code=502,
            detail="The AI provider returned an invalid response. "
                   "Please try again."
        ) from error


@router.post("/extract-job", response_model=schemas.JobExtractionResponse)
def extract_job(body: schemas.TextInput):
    """Pull company, role, location and skills out of a job posting.

    The result is a suggestion for the form. Nothing is saved.
    """
    result, meta = _run("extract_job", {"text": body.text}, schemas.JobExtraction)
    return {"result": result, "meta": meta}


@router.post("/parse-email", response_model=schemas.EmailAnalysisResponse)
def parse_email(body: schemas.TextInput):
    """Suggest a status and dates from a recruiter email.

    The result is a suggestion. Nothing is saved or changed automatically.
    """
    result, meta = _run("parse_email", {"text": body.text}, schemas.EmailAnalysis)
    return {"result": result, "meta": meta}


@router.post("/match-resume", response_model=schemas.ResumeMatchResponse)
def match_resume(body: schemas.ResumeMatchInput):
    """Compare resume text with a job description (resume is not stored)."""
    result, meta = _run(
        "match_resume", body.model_dump(), schemas.ResumeMatch
    )
    return {"result": result, "meta": meta}


@router.post("/draft", response_model=schemas.DraftResponse)
def draft_message(body: schemas.DraftInput):
    """Generate an editable cover letter, follow-up or recruiter message."""
    result, meta = _run("draft", body.model_dump(), schemas.Draft)
    return {"result": result, "meta": meta}


@router.post("/chat", response_model=schemas.ChatResponse)
def chat(body: schemas.ChatInput, db: Session = Depends(get_db)):
    """Chat box: answers questions about the app and your saved applications.

    Read-only. Only company, role, status and dates are given to the AI
    engine (never notes or links).
    """
    payload = {
        "message": body.message.strip(),
        "history": [turn.model_dump() for turn in body.history],
        "context": build_context(db),
    }
    result, meta = _run("chat", payload, schemas.ChatReply)
    return {"result": result, "meta": meta}


@router.get("/status", response_model=schemas.AIStatus)
def ai_status(check: bool = False):
    """Which AI engine is in use.

    Add ?check=true to also test the connection, for example whether Ollama
    is running and the chosen model has been downloaded.
    """
    try:
        provider = get_provider()
    except ProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    engine = getattr(provider, "kind", "language model")
    model = getattr(provider, "model", None)
    email_state = None
    if engine == "rule-based":
        found_model = email_model.get_state()
        email_state = {
            "active": found_model.active,
            "version": found_model.version,
            "message": found_model.message,
        }

    if check and hasattr(provider, "check"):
        found = provider.check()
        return schemas.AIStatus(
            provider=found.provider, engine=engine, model=found.model,
            reachable=found.reachable, model_available=found.model_available,
            email_model=email_state, message=found.message,
        )

    return schemas.AIStatus(
        provider=provider.name, engine=engine, model=model,
        email_model=email_state,
        message=f"Using {provider.name}. Add ?check=true to test the connection.",
    )


@router.post("/feedback", response_model=schemas.FeedbackSaved, status_code=201)
def save_feedback(body: schemas.FeedbackInput):
    """Record a thumbs up / down on a chat reply (only when the user clicks)."""
    try:
        feedback_store.add("chat", body)
    except OSError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not save your feedback because the feedback file "
                   "is not writable.",
        ) from error
    return {"status": "saved"}


@router.get("/feedback/summary", response_model=schemas.FeedbackSummary)
def feedback_summary():
    """How many replies were rated helpful and not helpful."""
    return feedback_store.summary()


@router.get("/usage", response_model=schemas.UsageSummary)
def usage(recent: int = Query(default=20, ge=0, le=100)):
    """Call counts, cache hits, failures, latency and token estimates.

    Latency figures cover "live" calls only (answered by the AI engine, not
    from the cache). Input text is never recorded here.
    """
    return usage_log.summary(recent=recent)
