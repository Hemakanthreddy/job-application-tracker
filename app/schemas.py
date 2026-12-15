from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ApplicationStatus = Literal[
    "Applied",
    "Interview",
    "Assessment",
    "Offer",
    "Rejected"
]

STATUSES: tuple[str, ...] = (
    "Applied",
    "Interview",
    "Assessment",
    "Offer",
    "Rejected"
)


class ApplicationCreate(BaseModel):
    company: str = Field(min_length=1, max_length=100)
    role: str = Field(min_length=1, max_length=100)
    job_url: str | None = Field(default=None, max_length=500)
    status: ApplicationStatus = "Applied"
    applied_on: date = Field(default_factory=date.today)
    notes: str | None = None


class ApplicationUpdate(ApplicationCreate):
    pass


class ApplicationPatch(BaseModel):
    """Partial update: only the fields that are sent are changed."""

    company: str | None = Field(default=None, min_length=1, max_length=100)
    role: str | None = Field(default=None, min_length=1, max_length=100)
    job_url: str | None = Field(default=None, max_length=500)
    status: ApplicationStatus | None = None
    applied_on: date | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def required_fields_cannot_be_null(self):
        for name in ("company", "role", "status", "applied_on"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be null")
        return self


class ApplicationResponse(ApplicationCreate):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime


class ApplicationStats(BaseModel):
    total: int
    by_status: dict[str, int]
    response_rate: float = Field(
        description="Percent of applications that moved beyond 'Applied'."
    )
    offer_rate: float = Field(
        description="Percent of applications that ended in an offer."
    )
