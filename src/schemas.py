"""Pydantic models used as structured auditor outputs.

Reviewer assessments are validated against these classes. Field
descriptions are part of the schema the model sees, so they stay
with the fields.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AuditFinding(BaseModel):
    """One material deficiency in an auditor's assigned domain."""

    report_section: str = Field(
        description="Section of the underwriting report affected.",
    )
    deficiency_type: Literal[
        "analytical_error",
        "analytical_omission",
        "unsupported_assumption",
        "information_deficiency",
    ]
    original_conclusion: str | None = Field(
        description=(
            "Original conclusion or assumption being challenged. "
            "None if the finding concerns an omitted consideration."
        ),
    )
    deficiency: str = Field(
        description=(
            "Specific qualitative deficiency. Do not include a "
            "recomputed figure."
        ),
    )
    rationale: str = Field(
        description=(
            "Economic reasoning explaining the deficiency. "
            "Do not include a recomputed figure."
        ),
    )
    supporting_evidence: list[str] = Field(
        description=(
            "Relevant evidence from the report or underlying data."
        ),
    )
    materiality: Literal["low", "medium", "high", "critical"]
    recommended_analysis: str = Field(
        description=(
            "Qualitative correction, or the question to verify. "
            "Do not include a calculated result."
        ),
    )
    additional_data_required: list[str] = Field(
        description="Additional information needed, if any.",
    )
    resolution_type: Literal[
        "revise_interpretation",
        "perform_additional_calculation",
        "obtain_additional_data",
        "verify_existing_calculation",
    ]


class ComputationNote(BaseModel):
    """A printed calculation that appears wrong.

    The note quotes the report. It does not contain a corrected figure.
    """

    report_section: str = Field(
        description="Section of the report that contains the calculation.",
    )
    reported_figure: str = Field(
        description=(
            "The figure as the report states it. Quote it. "
            "Do not recompute it."
        ),
    )
    concern: str = Field(
        description=(
            "Why the printed calculation appears wrong. "
            "Do not supply a corrected number or a new metric."
        ),
    )


class UnderwritingAudit(BaseModel):
    """One auditor's score, qualitative findings, and calculation notes."""

    adequacy_score: int = Field(
        ge=1,
        le=5,
        description=(
            "Overall adequacy of the qualitative analysis in the "
            "assigned domain."
        ),
    )
    score_rationale: str = Field(
        description=(
            "Justification for the overall adequacy score. "
            "Do not include a recomputed figure."
        ),
    )
    findings: list[AuditFinding] = Field(
        description=(
            "Material qualitative deficiencies requiring attention."
        ),
    )
    computation_notes: list[ComputationNote] = Field(
        default_factory=list,
        description=(
            "Printed calculations that appear wrong. Leave empty "
            "when none appear wrong. Do not compute a replacement."
        ),
    )


class BoardOpinion(BaseModel):
    """One claim about the preliminary report, argued from expertise."""

    section: str = Field(description="Section of the preliminary report.")
    claim: str = Field(
        description="The conclusion or analysis being discussed.",
    )
    argument: str = Field(
        description=(
            "The reason, from this agent's expertise. "
            "Do not recompute a figure."
        ),
    )


class BoardComment(BaseModel):
    """One comment on another agent's board post."""

    reply_to: str = Field(
        description="Key of the post on the board, such as market_1.",
    )
    stance: Literal["agree", "disagree", "qualify"]
    rationale: str = Field(
        description=(
            "Why this stance follows from this agent's expertise. "
            "Do not recompute a figure."
        ),
    )


class OpeningTurn(BaseModel):
    """Opening opinions and the audit that goes with them."""

    opinions: list[BoardOpinion] = Field(
        description=(
            "Claims about any part of the preliminary report. "
            "Argue from this agent's expertise."
        ),
    )
    audit: UnderwritingAudit


class CommentTurn(BaseModel):
    """Comments on other posts and the agent's revised audit."""

    comments: list[BoardComment] = Field(
        description=(
            "Comments on posts by the other agents. "
            "Do not comment on this agent's own posts."
        ),
    )
    audit: UnderwritingAudit
