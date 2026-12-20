from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_, text
from sqlalchemy.orm import Session

from app import models
from app.ai.router import router as ai_router
from app.database import Base, engine, get_db
from app.schemas import (
    STATUSES,
    ApplicationCreate,
    ApplicationPatch,
    ApplicationResponse,
    ApplicationStats,
    ApplicationStatus,
    ApplicationUpdate,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="Job Application Tracker API",
    description="API to manage job applications",
    version="1.1.0",
    lifespan=lifespan
)


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app.include_router(ai_router)

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static"
)


def get_application_or_404(
    db: Session,
    application_id: int
) -> models.JobApplication:
    application = db.get(models.JobApplication, application_id)

    if application is None:
        raise HTTPException(
            status_code=404,
            detail="Job application not found"
        )

    return application


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/monitoring")
def monitoring_page():
    """Page that shows how the AI features are being used."""
    return FileResponse(FRONTEND_DIR / "monitoring.html")


@app.get("/health", tags=["system"])
def health_check(db: Session = Depends(get_db)):
    """Report whether the API is running and the database is reachable."""
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "database": "unreachable"}
        )

    return {"status": "ok", "database": "connected"}


@app.post(
    "/applications",
    response_model=ApplicationResponse,
    status_code=status.HTTP_201_CREATED
)
def create_application(
    application: ApplicationCreate,
    db: Session = Depends(get_db)
):
    new_application = models.JobApplication(**application.model_dump())

    db.add(new_application)
    db.commit()
    db.refresh(new_application)

    return new_application


@app.get(
    "/applications",
    response_model=list[ApplicationResponse]
)
def get_applications(
    q: str | None = Query(
        default=None,
        max_length=100,
        description="Search company, role or notes (case-insensitive)."
    ),
    status_filter: ApplicationStatus | None = Query(
        default=None,
        alias="status"
    ),
    sort: Literal["newest", "oldest", "company"] = "newest",
    limit: int = Query(default=500, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):
    query = db.query(models.JobApplication)

    if q:
        pattern = f"%{q.strip()}%"
        query = query.filter(
            or_(
                models.JobApplication.company.ilike(pattern),
                models.JobApplication.role.ilike(pattern),
                models.JobApplication.notes.ilike(pattern)
            )
        )

    if status_filter:
        query = query.filter(models.JobApplication.status == status_filter)

    if sort == "oldest":
        query = query.order_by(
            models.JobApplication.applied_on.asc(),
            models.JobApplication.id.asc()
        )
    elif sort == "company":
        query = query.order_by(
            func.lower(models.JobApplication.company).asc(),
            models.JobApplication.id.desc()
        )
    else:
        query = query.order_by(
            models.JobApplication.applied_on.desc(),
            models.JobApplication.id.desc()
        )

    return query.offset(offset).limit(limit).all()


# Declared before /applications/{application_id} so "stats" is not parsed
# as an application id.
@app.get(
    "/applications/stats",
    response_model=ApplicationStats
)
def get_application_stats(db: Session = Depends(get_db)):
    rows = (
        db.query(models.JobApplication.status, func.count())
        .group_by(models.JobApplication.status)
        .all()
    )

    by_status = {name: 0 for name in STATUSES}
    for status_name, count in rows:
        by_status[status_name] = count

    total = sum(by_status.values())

    def percent(part: int) -> float:
        return round(part * 100 / total, 1) if total else 0.0

    return ApplicationStats(
        total=total,
        by_status=by_status,
        response_rate=percent(total - by_status["Applied"]),
        offer_rate=percent(by_status["Offer"])
    )


@app.get(
    "/applications/{application_id}",
    response_model=ApplicationResponse
)
def get_application(
    application_id: int,
    db: Session = Depends(get_db)
):
    return get_application_or_404(db, application_id)


@app.put(
    "/applications/{application_id}",
    response_model=ApplicationResponse
)
def update_application(
    application_id: int,
    updated_data: ApplicationUpdate,
    db: Session = Depends(get_db)
):
    application = get_application_or_404(db, application_id)

    for field, value in updated_data.model_dump().items():
        setattr(application, field, value)

    db.commit()
    db.refresh(application)

    return application


@app.patch(
    "/applications/{application_id}",
    response_model=ApplicationResponse
)
def patch_application(
    application_id: int,
    changes: ApplicationPatch,
    db: Session = Depends(get_db)
):
    application = get_application_or_404(db, application_id)

    for field, value in changes.model_dump(exclude_unset=True).items():
        setattr(application, field, value)

    db.commit()
    db.refresh(application)

    return application


@app.delete(
    "/applications/{application_id}",
    status_code=status.HTTP_204_NO_CONTENT
)
def delete_application(
    application_id: int,
    db: Session = Depends(get_db)
):
    application = get_application_or_404(db, application_id)

    db.delete(application)
    db.commit()
