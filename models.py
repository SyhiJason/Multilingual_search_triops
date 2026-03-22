from __future__ import annotations

from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, field_validator


class TripletState(TypedDict):
    seed_id: str
    context_positive: str
    source_language: Literal["id", "en", "id-en-mix"]
    query: Optional[str]
    context_hard_negative: Optional[str]
    critic_fluency_score: Optional[float]
    critic_nli_pass: Optional[bool]
    critic_nli_fail_reason: Optional[str]
    generator_retries: int
    adversarial_retries: int
    status: Literal["in_progress", "passed", "failed"]
    fail_stage: Optional[str]
    error_message: Optional[str]


class SeedDocument(BaseModel):
    id: str
    text: str
    source_url: Optional[str] = None
    language: Literal["id", "en", "mixed"]

    @field_validator("text")
    @classmethod
    def validate_length(cls, value: str) -> str:
        words = value.split()
        if not 80 <= len(words) <= 1200:
            raise ValueError(f"word count {len(words)} must be in range [80, 1200]")
        return value
