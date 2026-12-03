from datetime import date, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    CheckConstraint,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from medlens.db.base import Entity, SoftDelete
from medlens.db.types import states_array_check, str_enum


class RegistrationStatus(StrEnum):
    ACTIVE = "active"
    EXPIRED = "expired"
    SUSPENDED = "suspended"
    REVOKED = "revoked"


# Registrations whose batches and reference images are kept but flagged in listings and reports.
INACTIVE_REGISTRATIONS = frozenset({RegistrationStatus.SUSPENDED, RegistrationStatus.REVOKED})


class RegisterSource(StrEnum):
    """Where a product's register entry came from: a checksum-verified Greenbook snapshot (and
    the committed sample of one), or the hand-typed register file. A snapshot import updates
    snapshot rows only; a hand-typed row is never overwritten or removed by a snapshot."""

    SNAPSHOT = "snapshot"
    MANUAL = "manual"


class GtinSource(StrEnum):
    """Where a GTIN-to-product mapping came from: the register (an official listing) or the
    registration holder's own declaration. Shown to regulators with the cloned-barcode check."""

    REGISTER = "register"
    MANUFACTURER = "manufacturer"


class ReviewStatus(StrEnum):
    """Human review of something a manufacturer submitted (CLAUDE.md §5)."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class ImageSide(StrEnum):
    FRONT = "front"
    BACK = "back"
    BLISTER = "blister"
    LEAFLET = "leaflet"
    SIDE = "side"  # a side panel: recommended where it carries the NAFDAC number or batch
    BOTTLE = "bottle"
    SACHET = "sachet"


# The inner pack a product sold loose is handed over in (owner, 2026-11-30).
INNER_PACK_SIDES = frozenset({ImageSide.BLISTER, ImageSide.BOTTLE, ImageSide.SACHET})


class ReferenceStatus(StrEnum):
    """A reference image's life (decision log, "Manufacturer reference images"): quality-checked
    by the worker, then approved or rejected by a regulator; withdrawable at any time."""

    PENDING = "pending"  # awaiting the worker's quality check, then a regulator
    NEEDS_RETAKE = "needs_retake"  # failed the quality check: never usable
    APPROVED = "approved"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"  # taken out of use; scans that used it are re-scored in shadow


class WithdrawalKind(StrEnum):
    HOLDER = "holder"  # the registration holder (or an authorised organisation)
    REVIEWER = "reviewer"  # a regulator
    URGENT_TECHNICAL = "urgent_technical"  # platform admins: urgent withdrawals only
    URGENT_MISTAKE = "urgent_mistake"


class Product(Entity):
    """A registered product: a local copy of its NAFDAC Greenbook entry.

    Register fields: brand_name (product name); active_ingredients (normalised list of
    {name, strength_value, strength_unit}, products/register.py) with the register's own text in
    generic_name and strength; dosage_form; nafdac_number (registration number, unique);
    manufacturer_name (registration holder as named in the register) and manufacturer_org_id
    (the holder's organisation, linked only by an approved product claim); registration_date;
    registration_expires_on; registration_status; source_url and retrieved_on (where and when
    the entry was read)."""

    __tablename__ = "products"
    __table_args__ = (
        # Trigram indexes for fuzzy lookup that absorbs OCR errors ("Panad0l Extr").
        Index(
            "ix_products_brand_name_trgm",
            "brand_name",
            postgresql_using="gin",
            postgresql_ops={"brand_name": "gin_trgm_ops"},
        ),
        Index(
            "ix_products_generic_name_trgm",
            "generic_name",
            postgresql_using="gin",
            postgresql_ops={"generic_name": "gin_trgm_ops"},
        ),
        Index(
            "ix_products_nafdac_number_trgm",
            "nafdac_number",
            postgresql_using="gin",
            postgresql_ops={"nafdac_number": "gin_trgm_ops"},
        ),
        Index("ix_products_manufacturer_org_id", "manufacturer_org_id"),
        CheckConstraint(
            "jsonb_typeof(active_ingredients) = 'array'", name="active_ingredients_is_list"
        ),
        CheckConstraint(
            "registration_date IS NULL OR registration_expires_on IS NULL "
            "OR registration_date <= registration_expires_on",
            name="registration_dates_in_order",
        ),
    )

    nafdac_number: Mapped[str] = mapped_column(String(32), unique=True)
    brand_name: Mapped[str] = mapped_column(Text)
    generic_name: Mapped[str] = mapped_column(Text)
    strength: Mapped[str | None] = mapped_column(Text)
    dosage_form: Mapped[str | None] = mapped_column(Text)
    pack_size: Mapped[str | None] = mapped_column(Text)
    # Registration holder as named in the register; kept even when no organization is linked.
    manufacturer_name: Mapped[str | None] = mapped_column(Text)
    # Set once the manufacturer onboards and its claim to the product is approved.
    manufacturer_org_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="SET NULL")
    )
    registration_status: Mapped[RegistrationStatus] = mapped_column(
        str_enum(RegistrationStatus, "registration_status")
    )
    registration_expires_on: Mapped[date | None]
    # Parsed from generic_name and strength on import (products/register.py).
    active_ingredients: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb")
    )
    registration_date: Mapped[date | None]
    source_url: Mapped[str | None] = mapped_column(Text)
    retrieved_on: Mapped[date | None]
    register_source: Mapped[RegisterSource] = mapped_column(
        str_enum(RegisterSource, "register_source"), server_default=RegisterSource.SNAPSHOT.value
    )


class ProductGtin(Entity):
    """A barcode (GS1 GTIN, 14 digits) of a registered product, with where the mapping came from.
    A GTIN belongs to one product: the cloned-barcode check (verification/register_check.py)."""

    __tablename__ = "product_gtins"
    __table_args__ = (
        UniqueConstraint("gtin"),
        Index("ix_product_gtins_product_id", "product_id"),
        CheckConstraint("gtin ~ '^[0-9]{14}$'", name="gtin_is_14_digits"),
    )

    gtin: Mapped[str] = mapped_column(String(14))
    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    source: Mapped[GtinSource] = mapped_column(str_enum(GtinSource, "gtin_source"))


class Batch(Entity):
    __tablename__ = "batches"
    __table_args__ = (
        UniqueConstraint("product_id", "batch_number"),
        CheckConstraint(
            "manufactured_on IS NULL OR expires_on > manufactured_on",
            name="expiry_after_manufacture",
        ),
        CheckConstraint("quantity IS NULL OR quantity >= 0", name="quantity_non_negative"),
        states_array_check("distribution_states", "distribution_states"),
    )

    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    batch_number: Mapped[str] = mapped_column(String(64))
    manufactured_on: Mapped[date | None]
    expires_on: Mapped[date]
    quantity: Mapped[int | None]
    distribution_states: Mapped[list[str]] = mapped_column(
        ARRAY(String(5)), default=list, server_default=text("'{}'")
    )
    declared_by_org_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="SET NULL")
    )


class PackDesign(Entity):
    """One design of a product's pack, with the manufacture dates it was used for. A redesign
    replaces a design: the holder declares the switch date or the last old-design batch, and
    each design then matches the batches made in its own window. Unknown switch: the old design
    stays matchable until ``matchable_until`` (36 months by default). Visual matching uses a
    design only once its approved reference images meet the minimum set (``visual_ready``)."""

    __tablename__ = "pack_designs"
    __table_args__ = (
        Index("ix_pack_designs_product_id", "product_id"),
        CheckConstraint(
            "manufactured_from IS NULL OR manufactured_until IS NULL "
            "OR manufactured_until >= manufactured_from",
            name="manufacture_window",
        ),
    )

    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    label: Mapped[str] = mapped_column(Text)
    # Sold loose (blisters, bottles, sachets handed out of the box): an inner-pack photo is
    # part of the minimum set.
    sold_loose: Mapped[bool] = mapped_column(default=True, server_default=text("true"))
    manufactured_from: Mapped[date | None]  # None: from the product's first batch
    manufactured_until: Mapped[date | None]  # None: still made in this design
    matchable_until: Mapped[datetime | None]  # unknown switch date: old stock's grace period
    replaces_design_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("pack_designs.id", ondelete="SET NULL")
    )
    declared_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    organization_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="SET NULL")
    )
    visual_ready: Mapped[bool] = mapped_column(default=False, server_default=text("false"))


class ReferenceImage(Entity, SoftDelete):
    """A verified photo of a genuine pack, used for visual matching."""

    __tablename__ = "reference_images"
    __table_args__ = (
        Index("ix_reference_images_product_id", "product_id"),
        Index("ix_reference_images_pack_design_id", "pack_design_id"),
        Index(
            "ix_reference_images_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    # Only approved images are used for visual matching.
    status: Mapped[ReferenceStatus] = mapped_column(
        str_enum(ReferenceStatus, "review_status"),
        default=ReferenceStatus.PENDING,
        server_default="pending",
    )
    pack_design_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("pack_designs.id", ondelete="CASCADE")
    )
    quality_checked_at: Mapped[datetime | None]  # by the worker; review waits for it
    retake_reasons: Mapped[list[str]] = mapped_column(
        ARRAY(String(32)), default=list, server_default=text("'{}'")
    )
    withdrawn_at: Mapped[datetime | None]
    withdrawn_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    withdrawal_kind: Mapped[WithdrawalKind | None] = mapped_column(
        str_enum(WithdrawalKind, "withdrawal_kind")
    )
    withdrawal_reason: Mapped[str | None] = mapped_column(Text)
    uploaded_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    organization_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("organizations.id", ondelete="SET NULL")
    )
    reviewed_at: Mapped[datetime | None]
    side: Mapped[ImageSide] = mapped_column(str_enum(ImageSide, "image_side"))
    s3_key: Mapped[str] = mapped_column(Text, unique=True)
    phash: Mapped[int | None] = mapped_column(BigInteger)  # 64-bit perceptual hash
    # The column is vector(N) with N = MEDLENS_EMBEDDINGS__IMAGE_DIMENSION at migration time.
    embedding: Mapped[list[float] | None] = mapped_column(Vector())
    embedding_model_version: Mapped[str | None] = mapped_column(String(64))
    verified_by: Mapped[UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL")
    )  # the reviewer, whether they approved or rejected


class ProductClaim(Entity):
    """A manufacturer's request to be linked to a registered product, reviewed by a regulator
    or platform admin. Approval sets ``products.manufacturer_org_id``."""

    __tablename__ = "product_claims"
    __table_args__ = (
        Index(
            "uq_product_claims_open",
            "organization_id",
            "product_id",
            unique=True,
            postgresql_where=text("status = 'pending'"),
        ),
        Index("ix_product_claims_status_created_at", "status", "created_at"),
    )

    organization_id: Mapped[UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE")
    )
    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    status: Mapped[ReviewStatus] = mapped_column(
        str_enum(ReviewStatus, "review_status"),
        default=ReviewStatus.PENDING,
        server_default="pending",
    )
    note: Mapped[str | None] = mapped_column(Text)  # the claimant's evidence
    requested_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    reviewed_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    reviewed_at: Mapped[datetime | None]
    review_note: Mapped[str | None] = mapped_column(Text)


class ProductAuthorization(Entity):
    """An organisation the registration holder authorises to declare batches and upload
    reference images for one product (a contract manufacturer, an importer), recorded by a
    platform admin. Revoking keeps the row (revoked_at)."""

    __tablename__ = "product_authorizations"
    __table_args__ = (
        Index(
            "uq_product_authorizations_active",
            "product_id",
            "organization_id",
            unique=True,
            postgresql_where=text("revoked_at IS NULL"),
        ),
        Index("ix_product_authorizations_organization_id", "organization_id"),
    )

    product_id: Mapped[UUID] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    organization_id: Mapped[UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE")
    )
    note: Mapped[str | None] = mapped_column(Text)  # the holder's authorisation, as evidence
    authorized_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    revoked_at: Mapped[datetime | None]
    revoked_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
