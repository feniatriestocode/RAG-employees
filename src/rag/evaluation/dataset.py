"""Gold evaluation cases (see data/eval/questions.json)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from rag.agent.schemas import ResponseStatus


class EvalCase(BaseModel):
    id: str
    category: str
    question: str
    history: list[str] = Field(
        default_factory=list, description="Earlier messages of the same session, asked first."
    )
    expected_status: list[ResponseStatus]
    expected_versions: list[str] = Field(
        default_factory=list, description="Version labels the answer must be based on."
    )
    expect_exact: bool | None = Field(
        default=None, description="If set, whether the version must match the year exactly."
    )
    facts: list[str] = Field(
        default_factory=list, description="Regexes that must all appear in the answer points."
    )
    forbidden: list[str] = Field(
        default_factory=list, description="Regexes that must not appear in the answer points."
    )

    @field_validator("facts", "forbidden")
    @classmethod
    def _valid_regex(cls, patterns: list[str]) -> list[str]:
        for p in patterns:
            re.compile(p)
        return patterns


class EvalSet(BaseModel):
    description: str = ""
    version_prefix: str = Field(description="Prepended to labels to form version ids.")
    cases: list[EvalCase]

    def version_id(self, label: str) -> str:
        return f"{self.version_prefix}{label}"


def load_eval_set(path: Path) -> EvalSet:
    data = EvalSet.model_validate(json.loads(path.read_text(encoding="utf-8")))
    ids = [c.id for c in data.cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids in evaluation set")
    return data
