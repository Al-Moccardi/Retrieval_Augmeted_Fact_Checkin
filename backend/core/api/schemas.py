from __future__ import annotations

from pydantic import BaseModel, Field


class CreateCaseRequest(BaseModel):
    case_id: str | None = ""
    customer_name: str = Field(min_length=1, max_length=180)
    practice_date: str | None = ""
    officer_name: str | None = ""
    bank_name: str | None = ""


class SaveCaseRequest(BaseModel):
    status: str = Field(default="Salvata", min_length=1, max_length=80)


class FactcheckStartRequest(BaseModel):
    min_score_1_10: int | None = 6
    fast_mode: bool | None = None
    qual_batch_size: int | None = None
    qual_max_concurrency: int | None = None
    weights: dict | None = None


class ReportReviewRequest(BaseModel):
    report_kind: str = Field(default="fact_checking", min_length=1, max_length=60)
    rating_1_10: int | None = Field(default=None, ge=1, le=10)
    judgement: str = ""
    feedback: str = ""
