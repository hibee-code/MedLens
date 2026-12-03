from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import ConfigDict, Field, JsonValue, StringConstraints, model_validator

from medlens.core.identifiers import NigerianState
from medlens.core.schemas import BatchNumber, InputModel, NafdacNumber, ReadModel, SafeText
from medlens.modules.products.models import (
    ImageSide,
    ReferenceStatus,
    RegistrationStatus,
    ReviewStatus,
    WithdrawalKind,
)

_PRODUCT_EXAMPLE: dict[str, JsonValue] = {
    "nafdac_number": "04-0005",
    "brand_name": "Panadol Extra Caplet",
    "generic_name": "Paracetamol, Caffeine",
    "strength": "500 mg/65 mg",
    "dosage_form": "Tablet",
    "pack_size": "1 x 10",
    "manufacturer_name": "GlaxoSmithKline Consumer Nigeria PLC (GSK)",
    "registration_status": "active",
    "registration_inactive": False,
    "registration_date": "2024-01-31",
    "registration_expires_on": "2029-01-31",
    "active_ingredients": [
        {"name": "paracetamol", "strength_value": 500.0, "strength_unit": "mg"},
        {"name": "caffeine", "strength_value": 65.0, "strength_unit": "mg"},
    ],
    "source_url": "https://greenbook.nafdac.gov.ng/",
    "retrieved_on": "2026-11-03",
    "manufacturer_onboarded": True,
    "match_score": None,
}


INACTIVE_REGISTRATION = (
    "The registration is suspended or revoked: its batches and reference images are kept, "
    "but flagged."
)


class IngredientRead(ReadModel):
    name: str = Field(description="Normalised active ingredient (salt and spelling removed).")
    strength_value: float | None
    strength_unit: str | None = Field(description='mg, IU, %, "mg/5 mL", "mg/dose"...')


class ProductRead(ReadModel):
    model_config = ConfigDict(json_schema_extra={"examples": [_PRODUCT_EXAMPLE]})

    nafdac_number: str
    brand_name: str
    generic_name: str
    strength: str | None
    dosage_form: str | None
    pack_size: str | None
    manufacturer_name: str | None = Field(description="Registration holder, as in the register.")
    registration_status: RegistrationStatus
    registration_inactive: bool = Field(description=INACTIVE_REGISTRATION)
    registration_date: date | None
    registration_expires_on: date | None
    active_ingredients: list[IngredientRead] = Field(
        description="Parsed from the register's ingredient and strength text."
    )
    source_url: str | None = Field(description="The NAFDAC Greenbook page the entry was read from.")
    retrieved_on: date | None = Field(description="When the register entry was read.")
    gtins: list[str] = Field(
        default_factory=list,
        description="The product's barcodes (GS1 GTINs, 14 digits), as its holder declared them.",
    )
    manufacturer_onboarded: bool = Field(
        description="The registration holder uses MedLens and declares batches for this product."
    )
    match_score: float | None = Field(
        default=None,
        description="For searches: name similarity 0-1 (1 for an exact NAFDAC number).",
    )


# ------------------------------------------------------------------ batches
_BATCH_FIELDS: dict[str, JsonValue] = {
    "manufactured_on": "2025-01-15",
    "expires_on": "2027-12-31",
    "quantity": 120000,
    "distribution_states": ["NG-LA", "NG-OG"],
}


class BatchWrite(InputModel):
    model_config = ConfigDict(json_schema_extra={"examples": [dict(_BATCH_FIELDS)]})

    manufactured_on: date | None = None
    expires_on: date
    quantity: Annotated[int, Field(ge=0)] | None = None
    distribution_states: list[NigerianState] = Field(
        default_factory=list,
        max_length=37,
        description="States the batch was shipped to (ISO codes or names). Empty: unknown.",
    )

    @model_validator(mode="after")
    def _dates(self) -> "BatchWrite":
        if self.manufactured_on and self.expires_on <= self.manufactured_on:
            raise ValueError("expires_on must be after manufactured_on")
        return self


class BatchRead(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"batch_number": "B2309-14", **_BATCH_FIELDS, "created_at": "2026-11-03T09:00:00Z"}
            ]
        }
    )

    batch_number: str
    manufactured_on: date | None
    expires_on: date
    quantity: int | None
    distribution_states: list[str]
    created_at: datetime
    registration_inactive: bool = Field(default=False, description=INACTIVE_REGISTRATION)


class BatchImportResult(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"rows": 250, "created": 240, "updated": 10}]}
    )

    rows: int
    created: int
    updated: int


# ------------------------------------------------------------------ reference images
class ReferenceImageRead(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e40",
                    "nafdac_number": "04-0005",
                    "side": "front",
                    "status": "pending",
                    "created_at": "2026-11-03T09:00:00Z",
                    "reviewed_at": None,
                    "pack_design_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e70",
                    "retake_reasons": [],
                    "withdrawn_at": None,
                    "withdrawal_kind": None,
                }
            ]
        }
    )

    id: UUID
    nafdac_number: str
    side: ImageSide
    status: ReferenceStatus = Field(
        description=(
            "pending (being checked, then awaiting a regulator), needs_retake (failed the "
            "automatic check: see retake_reasons), approved, rejected or withdrawn."
        )
    )
    created_at: datetime
    reviewed_at: datetime | None
    registration_inactive: bool = Field(default=False, description=INACTIVE_REGISTRATION)
    pack_design_id: UUID | None = None
    retake_reasons: list[str] = Field(
        default_factory=list,
        description=(
            "Why the automatic check sent the photo back: a quality-gate reason (BLURRY, "
            "TOO_DARK, TOO_BRIGHT, TOO_SMALL), no_pack_detected or near_duplicate (vary the angle "
            "or lighting)."
        ),
    )
    withdrawn_at: datetime | None = None
    withdrawal_kind: WithdrawalKind | None = None


class ReviewDecision(InputModel):
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"decision": "approve", "note": "Matches the dossier."}]}
    )

    decision: Literal["approve", "reject"]
    note: SafeText | None = None

    @property
    def status(self) -> ReviewStatus:
        """For product claims."""
        return ReviewStatus.APPROVED if self.decision == "approve" else ReviewStatus.REJECTED

    @property
    def reference_status(self) -> ReferenceStatus:
        """For reference images."""
        return ReferenceStatus.APPROVED if self.decision == "approve" else ReferenceStatus.REJECTED


class WithdrawRequest(InputModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"reason": "Photo shows the old carton; uploaded by mistake."},
                {"reason": "Image file corrupted after upload.", "urgency": "technical"},
            ]
        }
    )

    reason: Annotated[SafeText, StringConstraints(min_length=3, max_length=500)]
    urgency: Literal["technical", "obvious_mistake"] | None = Field(
        default=None,
        description=(
            "Platform admins withdraw only urgently and must say why: a technical reason or an "
            "obvious mistake."
        ),
    )


class ShadowRescoreRead(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "scan_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e90",
                    "scanned_at": "2026-11-20T10:15:00Z",
                    "status": "done",
                    "was_verdict": "LIKELY_GENUINE",
                    "would_be_verdict": "SUSPICIOUS",
                    "would_be_risk": 0.42,
                    "changed": True,
                    "created_at": "2026-11-30T08:00:00Z",
                }
            ]
        }
    )

    scan_id: UUID
    scanned_at: datetime
    status: Literal["pending", "done", "failed"]
    was_verdict: str | None = Field(description="The verdict clients see now.")
    would_be_verdict: str | None = Field(
        description="The verdict today's data gives (no model calls); nothing changes it."
    )
    would_be_risk: float | None
    changed: bool
    created_at: datetime


# ------------------------------------------------------------------ pack designs
class PackDesignCreate(InputModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"label": "2024 carton", "sold_loose": True},
                {
                    "label": "2026 carton",
                    "replaces_design_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e70",
                    "last_old_batch": "EMZ2411",
                },
            ]
        }
    )

    label: Annotated[SafeText, StringConstraints(min_length=1, max_length=120)]
    sold_loose: bool = Field(
        default=True,
        description=(
            "Sold out of the box (blisters, bottles, sachets): an inner-pack photo is part of "
            "the minimum reference set."
        ),
    )
    replaces_design_id: UUID | None = Field(
        default=None, description="For a redesign: the design this one replaces."
    )
    switch_date: date | None = Field(
        default=None, description="First manufacture date in the new design."
    )
    last_old_batch: BatchNumber | None = Field(
        default=None,
        description=(
            "Or: the last batch made in the old design (declared with its manufacture date). "
            "Neither: the old design stays matchable for 36 months."
        ),
    )

    @model_validator(mode="after")
    def _one_switch(self) -> "PackDesignCreate":
        if self.switch_date is not None and self.last_old_batch is not None:
            raise ValueError("give switch_date or last_old_batch, not both")
        if self.replaces_design_id is None and (self.switch_date or self.last_old_batch):
            raise ValueError("a switch needs replaces_design_id")
        return self


class PackDesignRead(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e71",
                    "nafdac_number": "04-0289",
                    "label": "2026 carton",
                    "sold_loose": True,
                    "manufactured_from": "2026-01-01",
                    "manufactured_until": None,
                    "matchable_until": None,
                    "replaces_design_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e70",
                    "visual_ready": False,
                    "missing_photos": {"front": 2, "back": 2, "inner": 1},
                    "created_at": "2026-11-30T08:00:00Z",
                }
            ]
        }
    )

    id: UUID
    nafdac_number: str
    label: str
    sold_loose: bool
    manufactured_from: date | None
    manufactured_until: date | None
    matchable_until: datetime | None
    replaces_design_id: UUID | None
    visual_ready: bool = Field(
        description="Its approved reference set is complete: visual matching uses this design."
    )
    missing_photos: dict[str, int] = Field(
        description="Approved photos the minimum set still lacks, by part (front, back, inner)."
    )
    created_at: datetime


# ------------------------------------------------------------------ product claims
class ClaimCreate(InputModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "nafdac_number": "04-0005",
                    "note": "We hold this registration; certificate no. 12345.",
                }
            ]
        }
    )

    nafdac_number: NafdacNumber
    note: SafeText | None = None


class ClaimRead(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e50",
                    "organization_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e12",
                    "nafdac_number": "04-0005",
                    "status": "pending",
                    "note": "We hold this registration; certificate no. 12345.",
                    "review_note": None,
                    "created_at": "2026-11-03T09:00:00Z",
                    "reviewed_at": None,
                }
            ]
        }
    )

    id: UUID
    organization_id: UUID
    nafdac_number: str
    status: ReviewStatus
    note: str | None
    review_note: str | None
    created_at: datetime
    reviewed_at: datetime | None


# ------------------------------------------------------------------ authorisations
class AuthorizationCreate(InputModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "organization_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e55",
                    "note": "Holder's letter of 2026-11-01 appointing the contract manufacturer.",
                }
            ]
        }
    )

    organization_id: UUID = Field(description="A verified organisation (not the holder).")
    note: SafeText | None = Field(
        default=None, max_length=1000, description="The holder's authorisation, as evidence."
    )


class AuthorizationRead(ReadModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e60",
                    "nafdac_number": "04-0005",
                    "organization_id": "0190a8d4-6f5e-7c3a-9b1e-2f4d6a8c0e55",
                    "note": "Holder's letter of 2026-11-01 appointing the contract manufacturer.",
                    "active": True,
                    "created_at": "2026-11-12T09:00:00Z",
                    "revoked_at": None,
                }
            ]
        }
    )

    id: UUID
    nafdac_number: str
    organization_id: UUID
    note: str | None
    active: bool
    created_at: datetime
    revoked_at: datetime | None
