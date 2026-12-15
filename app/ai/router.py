from fastapi import APIRouter, HTTPException

from app.ai import schemas
from app.ai.providers import ProviderNotConfiguredError
from app.ai.service import AIOutputError, run_task, usage_log

router = APIRouter(prefix="/ai", tags=["ai"])


def _run(task: str, payload: dict, schema):
    try:
        return run_task(task, payload, schema)
    except ProviderNotConfiguredError as error:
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


@router.get("/usage", response_model=schemas.UsageSummary)
def usage():
    """Call counts, cache hits, latency and token estimates.

    Input text is never recorded here.
    """
    return usage_log.summary()
