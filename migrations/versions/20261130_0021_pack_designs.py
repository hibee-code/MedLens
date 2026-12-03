"""Pack designs and manufacturer reference images: designs with manufacture windows, the new
pack sides (side panel, bottle, sachet), the reference-image life cycle (quality check, needs
retake, withdrawal) and shadow re-scores of scans after a withdrawal.

Existing reference images move to one "Original design" per product; those already reviewed
count as quality-checked. Downgrade deletes images of the new sides and turns needs_retake and
withdrawn images into rejected ones.

Revision ID: 0021
Revises: 0020
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from migrations.helpers import created_at, enum, id_column, updated_at

revision: str = "0021"
down_revision: str | Sequence[str] | None = "0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_SIDES = ("front", "back", "blister", "leaflet")
SIDES = (*OLD_SIDES, "side", "bottle", "sachet")
OLD_STATUSES = ("pending", "approved", "rejected")
STATUSES = ("pending", "needs_retake", "approved", "rejected", "withdrawn")
VERDICTS = ("LIKELY_GENUINE", "SUSPICIOUS", "UNREGISTERED", "INCONCLUSIVE")


def _in(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


def upgrade() -> None:
    op.create_table(
        "pack_designs",
        id_column(),
        created_at(),
        updated_at(),
        sa.Column(
            "product_id",
            sa.Uuid(),
            sa.ForeignKey("products.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("sold_loose", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column("manufactured_from", sa.Date(), nullable=True),
        sa.Column("manufactured_until", sa.Date(), nullable=True),
        sa.Column("matchable_until", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "replaces_design_id",
            sa.Uuid(),
            sa.ForeignKey("pack_designs.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "declared_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
        ),
        sa.Column(
            "organization_id",
            sa.Uuid(),
            sa.ForeignKey("organizations.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("visual_ready", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.CheckConstraint(
            "manufactured_from IS NULL OR manufactured_until IS NULL "
            "OR manufactured_until >= manufactured_from",
            name="manufacture_window",
        ),
    )
    op.create_index("ix_pack_designs_product_id", "pack_designs", ["product_id"])

    op.add_column(
        "reference_images",
        sa.Column(
            "pack_design_id",
            sa.Uuid(),
            sa.ForeignKey("pack_designs.id", ondelete="CASCADE"),
            nullable=True,
        ),
    )
    op.add_column(
        "reference_images",
        sa.Column("quality_checked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "reference_images",
        sa.Column(
            "retake_reasons",
            sa.ARRAY(sa.String(32)),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
    )
    op.add_column(
        "reference_images", sa.Column("withdrawn_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column(
        "reference_images",
        sa.Column(
            "withdrawn_by", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True
        ),
    )
    op.add_column(
        "reference_images",
        sa.Column(
            "withdrawal_kind",
            enum("withdrawal_kind", "holder", "reviewer", "urgent_technical", "urgent_mistake"),
            nullable=True,
        ),
    )
    op.add_column("reference_images", sa.Column("withdrawal_reason", sa.Text(), nullable=True))
    op.create_index("ix_reference_images_pack_design_id", "reference_images", ["pack_design_id"])

    # The life cycle's new statuses and the new pack sides.
    op.drop_constraint("review_status", "reference_images", type_="check")
    op.alter_column(
        "reference_images",
        "status",
        existing_type=sa.String(8),
        type_=sa.String(12),
        existing_nullable=False,
        existing_server_default="pending",
    )
    op.create_check_constraint("review_status", "reference_images", _in("status", STATUSES))
    op.drop_constraint("image_side", "reference_images", type_="check")
    op.create_check_constraint("image_side", "reference_images", _in("side", SIDES))

    # Existing images: one "Original design" per product; reviewed ones count as checked.
    op.execute(
        """
        INSERT INTO pack_designs (id, product_id, label)
        SELECT gen_random_uuid(), product_id, 'Original design'
        FROM reference_images GROUP BY product_id
        """
    )
    op.execute(
        """
        UPDATE reference_images AS image SET pack_design_id = design.id
        FROM pack_designs AS design WHERE design.product_id = image.product_id
        """
    )
    op.execute(
        "UPDATE reference_images SET quality_checked_at = created_at WHERE status <> 'pending'"
    )

    op.create_table(
        "shadow_rescores",
        id_column(),
        created_at(),
        updated_at(),
        sa.Column("scan_id", sa.Uuid(), nullable=False),
        sa.Column("scan_created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "reference_image_id",
            sa.Uuid(),
            sa.ForeignKey("reference_images.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "product_id",
            sa.Uuid(),
            sa.ForeignKey("products.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "status",
            enum("shadow_status", "pending", "done", "failed"),
            server_default="pending",
            nullable=False,
        ),
        sa.Column("was_verdict", enum("was_verdict", *VERDICTS), nullable=True),
        sa.Column("would_be_verdict", enum("would_be_verdict", *VERDICTS), nullable=True),
        sa.Column("would_be_risk", sa.Float(), nullable=True),
        sa.Column("would_be_scorer_version", sa.String(64), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("priority", sa.SmallInteger(), server_default=sa.text("3"), nullable=False),
        sa.UniqueConstraint("scan_id", "reference_image_id"),
    )
    op.create_index(
        "ix_shadow_rescores_listing",
        "shadow_rescores",
        ["reference_image_id", "priority", "created_at", "id"],
    )


def downgrade() -> None:
    op.drop_index("ix_shadow_rescores_listing", "shadow_rescores")
    op.drop_table("shadow_rescores")

    op.execute("DELETE FROM reference_images WHERE side IN ('side', 'bottle', 'sachet')")
    op.execute(
        "UPDATE reference_images SET status = 'rejected' "
        "WHERE status IN ('needs_retake', 'withdrawn')"
    )
    op.drop_constraint("image_side", "reference_images", type_="check")
    op.create_check_constraint("image_side", "reference_images", _in("side", OLD_SIDES))
    op.drop_constraint("review_status", "reference_images", type_="check")
    op.alter_column(
        "reference_images",
        "status",
        existing_type=sa.String(12),
        type_=sa.String(8),
        existing_nullable=False,
        existing_server_default="pending",
    )
    op.create_check_constraint("review_status", "reference_images", _in("status", OLD_STATUSES))

    op.drop_index("ix_reference_images_pack_design_id", "reference_images")
    for column in (
        "withdrawal_reason",
        "withdrawal_kind",
        "withdrawn_by",
        "withdrawn_at",
        "retake_reasons",
        "quality_checked_at",
        "pack_design_id",
    ):
        op.drop_column("reference_images", column)
    op.drop_index("ix_pack_designs_product_id", "pack_designs")
    op.drop_table("pack_designs")
