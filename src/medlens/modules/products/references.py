"""Reference images of genuine packs, and the pack designs they belong to (decision log,
"Manufacturer reference images through product claims").

* Uploads come from the registration holder (linked by an approved product claim) or an
  organisation it authorised; platform admins may upload for testing. Each image belongs to one
  pack design (default: the product's latest; an "Original design" is created when there is
  none).
* The worker checks every upload (quality gate, pack detection, near-duplicates of the same
  design and side: varied angles and lighting) before anyone may review it.
* Regulators approve or reject; platform admins never do, and nobody reviews an image from their
  own organisation or that they uploaded. Each approval or withdrawal updates whether the design's
  reference set is complete enough for visual matching.
* Withdrawal is immediate: by the holder, a regulator, or a platform admin for an urgent
  technical reason or an obvious mistake. Scans that used an approved image are re-scored in
  shadow for regulators; their verdicts change only through review.
"""

import calendar
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from medlens.core.errors import Conflict, Forbidden, NotFound, ValidationFailed
from medlens.core.identifiers import normalize_batch_number
from medlens.core.ids import uuid7
from medlens.core.pagination import PageParams
from medlens.core.request_meta import RequestMeta
from medlens.core.uploads import ValidatedImage
from medlens.db.session import UnitOfWork
from medlens.modules.audit.service import AuditService
from medlens.modules.organizations.models import OrganizationType
from medlens.modules.products.models import (
    ImageSide,
    PackDesign,
    Product,
    ReferenceImage,
    ReferenceStatus,
    WithdrawalKind,
)
from medlens.modules.products.pack_designs import ReferenceMinimums, meets_minimum, missing_photos
from medlens.modules.products.repository import (
    BatchRepository,
    PackDesignRepository,
    ReferenceImageRepository,
    ShadowRescoreRepository,
)
from medlens.modules.products.service import (
    PRODUCT_NOT_FOUND,
    ProductLabel,
    _authorized,
    _org_id,
    _product,
    _warn_without_holder,
)
from medlens.modules.rbac import policies
from medlens.modules.rbac.access import Actor
from medlens.modules.scans.models import ShadowRescore
from medlens.ports.storage import StoragePort
from medlens.queue import outbox

IMAGE_NOT_FOUND = "Reference image not found."
SELF_APPROVAL = (
    "You uploaded this image: another reviewer must approve it. You may still reject it."
)
REGULATORS_REVIEW = "Reference images are approved or rejected by regulators (product:review)."
PLATFORM_ADMIN_REVIEW = (
    "Platform admins never approve or reject reference images; they may withdraw one urgently."
)
OWN_ORGANISATION = "Images from your own organisation are reviewed by another organisation."
ORIGINAL_DESIGN = "Original design"
Urgency = Literal["technical", "obvious_mistake"]


def _now() -> datetime:
    return datetime.now(UTC)


def add_months(moment: datetime, months: int) -> datetime:
    index = moment.month - 1 + months
    year, month = moment.year + index // 12, index % 12 + 1
    day = min(moment.day, calendar.monthrange(year, month)[1])
    return moment.replace(year=year, month=month, day=day)


def is_regulator_reviewer(actor: Actor) -> bool:
    """A person of a regulator organisation holding product:review (platform admins never)."""
    organization = actor.organization
    return (
        policies.can_review_products(actor)
        and not actor.is_platform_admin
        and organization is not None
        and organization.type is OrganizationType.REGULATOR
    )


async def refresh_readiness(
    session: AsyncSession, design_id: UUID | None, minimums: ReferenceMinimums
) -> None:
    """Whether the design's approved reference set is complete enough for visual matching."""
    if design_id is None:
        return
    design = await session.get(PackDesign, design_id, with_for_update=True)
    if design is None:
        return
    sides = await ReferenceImageRepository(session).approved_sides(design_id)
    design.visual_ready = meets_minimum(sides, sold_loose=design.sold_loose, minimums=minimums)


@dataclass(frozen=True, slots=True)
class DesignDeclaration:
    label: str
    sold_loose: bool = True
    replaces_design_id: UUID | None = None
    switch_date: date | None = None  # the first manufacture date in the new design
    last_old_batch: str | None = None  # or: the last batch made in the old design


@dataclass(frozen=True, slots=True)
class DesignView:
    design: PackDesign
    missing: dict[str, int]  # what the minimum set still lacks (empty: complete)


class ReferenceImageService:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        storage: StoragePort,
        *,
        allow_self_approval: bool = False,
        minimums: ReferenceMinimums | None = None,
    ) -> None:
        self._sessions = sessions
        self._storage = storage
        # Local and test only (settings refuse it elsewhere): the uploader may approve.
        self._allow_self_approval = allow_self_approval
        self._minimums = minimums or ReferenceMinimums()

    # ------------------------------------------------------------------ upload
    async def upload(
        self,
        actor: Actor,
        nafdac_number: str,
        image: ValidatedImage,
        side: ImageSide,
        meta: RequestMeta,
        pack_design_id: UUID | None = None,
    ) -> tuple[ReferenceImage, ProductLabel]:
        async with UnitOfWork(self._sessions) as uow:
            session = uow.session
            product = await _product(session, nafdac_number)
            authorized = await _authorized(session, product)
            if not policies.can_upload_reference_images(actor, product, authorized):
                raise Forbidden(
                    "Only the product's registration holder, or an organisation it authorised, "
                    "can upload reference images."
                )
            _warn_without_holder(product, "reference_image_upload")
            design = await self._design_for_upload(session, actor, product, pack_design_id)
            product_id, number, label = product.id, product.nafdac_number, ProductLabel.of(product)
            design_id = design.id
            await uow.commit()
        image_id = uuid7()
        key = f"reference-images/{product_id}/{image_id}.jpg"
        # Stored first: a crash before the commit leaves an unreferenced object (swept by the
        # bucket lifecycle), never a row pointing at nothing.
        await self._storage.put(key, image.jpeg, content_type="image/jpeg")
        async with UnitOfWork(self._sessions) as uow:
            reference = ReferenceImage(
                id=image_id,
                product_id=product_id,
                pack_design_id=design_id,
                side=side,
                s3_key=key,
                uploaded_by=actor.user_id,
                organization_id=_org_id(actor),
            )
            uow.session.add(reference)
            # The worker checks it (quality, pack detection, near-duplicates) and embeds it.
            await outbox.emit(
                uow.session,
                outbox.REFERENCE_IMAGE_UPLOADED,
                aggregate_type="reference_image",
                aggregate_id=image_id,
            )
            await AuditService(uow.session).record(
                "reference_image.uploaded",
                actor_user_id=actor.user_id,
                actor_org_id=_org_id(actor),
                resource_type="reference_image",
                resource_id=image_id,
                meta=meta,
                details={
                    "nafdac_number": number,
                    "side": side.value,
                    "pack_design_id": str(design_id),
                },
            )
            await uow.commit()
        return reference, label

    @staticmethod
    async def _design_for_upload(
        session: AsyncSession, actor: Actor, product: Product, design_id: UUID | None
    ) -> PackDesign:
        repo = PackDesignRepository(session)
        if design_id is not None:
            design = await repo.get(design_id)
            if design is None or design.product_id != product.id:
                raise NotFound("No pack design with this id for this product.")
            return design
        design = await repo.latest(product.id)
        if design is None:
            design = PackDesign(
                product_id=product.id,
                label=ORIGINAL_DESIGN,
                declared_by=actor.user_id,
                organization_id=_org_id(actor),
            )
            session.add(design)
            await session.flush()
        return design

    # ------------------------------------------------------------------ listing
    async def list_page(
        self, actor: Actor, nafdac_number: str, params: PageParams
    ) -> tuple[list[ReferenceImage], ProductLabel]:
        async with UnitOfWork(self._sessions) as uow:
            product = await _product(uow.session, nafdac_number)
            authorized = await _authorized(uow.session, product)
            if not policies.can_read_reference_images(actor, product, authorized):
                raise NotFound(PRODUCT_NOT_FOUND)
            images = await ReferenceImageRepository(uow.session).list_page(
                params, ReferenceImage.product_id == product.id
            )
            return images, ProductLabel.of(product)

    # ------------------------------------------------------------------ review
    async def review(
        self,
        actor: Actor,
        image_id: UUID,
        status: ReferenceStatus,
        note: str | None,
        meta: RequestMeta,
    ) -> tuple[ReferenceImage, ProductLabel]:
        if actor.is_platform_admin:
            raise Forbidden(PLATFORM_ADMIN_REVIEW)
        if not is_regulator_reviewer(actor):
            raise Forbidden(REGULATORS_REVIEW)
        async with UnitOfWork(self._sessions) as uow:
            session = uow.session
            reference = await ReferenceImageRepository(session).for_update(image_id)
            if reference is None:
                raise NotFound(IMAGE_NOT_FOUND)
            if reference.status is not ReferenceStatus.PENDING:
                raise Conflict(f"This image is {reference.status.value.replace('_', ' ')}.")
            if reference.quality_checked_at is None:
                raise Conflict("This image is still being checked. Try again in a moment.")
            audit = AuditService(session)
            approving = status is ReferenceStatus.APPROVED
            own_upload = reference.uploaded_by is not None and reference.uploaded_by == (
                actor.user_id
            )
            refusal = None
            if approving and own_upload and not self._allow_self_approval:
                refusal = SELF_APPROVAL  # second-person rule
            elif approving and reference.organization_id == _org_id(actor):
                refusal = OWN_ORGANISATION
            if refusal is not None:
                await audit.record(
                    "reference_image.self_approval_refused",
                    actor_user_id=actor.user_id,
                    actor_org_id=_org_id(actor),
                    resource_type="reference_image",
                    resource_id=image_id,
                    meta=meta,
                )
                await uow.commit()
                raise Forbidden(refusal)
            reference.status = status
            reference.verified_by = actor.user_id
            reference.reviewed_at = _now()
            await refresh_readiness(session, reference.pack_design_id, self._minimums)
            product = await session.get(Product, reference.product_id)
            details: dict[str, object] = {"uploaded_by": str(reference.uploaded_by)}
            if note:
                details["note"] = note
            if own_upload:
                details["own_upload"] = True
            await audit.record(
                f"reference_image.{status.value}",
                actor_user_id=actor.user_id,
                actor_org_id=_org_id(actor),
                resource_type="reference_image",
                resource_id=image_id,
                meta=meta,
                details=details,
            )
            if product is None:
                raise NotFound(PRODUCT_NOT_FOUND)
            label = ProductLabel.of(product)
            await uow.commit()
        return reference, label

    # ------------------------------------------------------------------ withdrawal
    async def withdraw(
        self,
        actor: Actor,
        image_id: UUID,
        reason: str,
        urgency: Urgency | None,
        meta: RequestMeta,
    ) -> tuple[ReferenceImage, ProductLabel]:
        """Takes an image out of use at once. Scans that used an approved image are re-scored in
        shadow by the worker (outbox event); their verdicts change only through review."""
        async with UnitOfWork(self._sessions) as uow:
            session = uow.session
            reference = await ReferenceImageRepository(session).for_update(image_id)
            if reference is None:
                raise NotFound(IMAGE_NOT_FOUND)
            product = await session.get(Product, reference.product_id)
            if product is None:
                raise NotFound(PRODUCT_NOT_FOUND)
            authorized = await _authorized(session, product)
            kind = self._withdrawal_kind(actor, product, authorized, urgency)
            if reference.status in {ReferenceStatus.WITHDRAWN, ReferenceStatus.REJECTED}:
                raise Conflict(f"This image is already {reference.status.value}.")
            was_approved = reference.status is ReferenceStatus.APPROVED
            approved_at = reference.reviewed_at
            now = _now()
            reference.status = ReferenceStatus.WITHDRAWN
            reference.withdrawn_at = now
            reference.withdrawn_by = actor.user_id
            reference.withdrawal_kind = kind
            reference.withdrawal_reason = reason
            await refresh_readiness(session, reference.pack_design_id, self._minimums)
            if was_approved:
                await outbox.emit(
                    session,
                    outbox.REFERENCE_IMAGE_WITHDRAWN,
                    aggregate_type="reference_image",
                    aggregate_id=image_id,
                    payload={
                        "approved_at": approved_at.isoformat() if approved_at else None,
                        "withdrawn_at": now.isoformat(),
                    },
                )
            await AuditService(session).record(
                "reference_image.withdrawn",
                actor_user_id=actor.user_id,
                actor_org_id=_org_id(actor),
                resource_type="reference_image",
                resource_id=image_id,
                meta=meta,
                details={"kind": kind.value, "reason": reason, "was_approved": was_approved},
            )
            label = ProductLabel.of(product)
            await uow.commit()
        return reference, label

    @staticmethod
    def _withdrawal_kind(
        actor: Actor, product: Product, authorized: frozenset[UUID], urgency: Urgency | None
    ) -> WithdrawalKind:
        if actor.is_platform_admin:
            if urgency is None:
                raise ValidationFailed(
                    "Platform admins withdraw only urgently: give the urgency (technical or "
                    "obvious_mistake).",
                    errors=[{"loc": ["body", "urgency"], "msg": "required", "type": "missing"}],
                )
            return (
                WithdrawalKind.URGENT_TECHNICAL
                if urgency == "technical"
                else WithdrawalKind.URGENT_MISTAKE
            )
        if is_regulator_reviewer(actor):
            return WithdrawalKind.REVIEWER
        if policies.can_upload_reference_images(actor, product, authorized):
            return WithdrawalKind.HOLDER
        raise NotFound(IMAGE_NOT_FOUND)

    # ------------------------------------------------------------------ shadow re-scores
    async def rescores_page(
        self, actor: Actor, image_id: UUID, params: PageParams
    ) -> list[ShadowRescore]:
        """Scans re-scored after the image was withdrawn, most urgent first: regulators and
        platform admins."""
        if not (is_regulator_reviewer(actor) or actor.is_platform_admin):
            raise NotFound(IMAGE_NOT_FOUND)
        async with UnitOfWork(self._sessions) as uow:
            if await ReferenceImageRepository(uow.session).get(image_id) is None:
                raise NotFound(IMAGE_NOT_FOUND)
            return await ShadowRescoreRepository(uow.session).page_for_image(image_id, params)


class PackDesignService:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        *,
        minimums: ReferenceMinimums | None = None,
        grace_months: int = 36,
    ) -> None:
        self._sessions = sessions
        self._minimums = minimums or ReferenceMinimums()
        self._grace_months = grace_months

    async def declare(
        self, actor: Actor, nafdac_number: str, body: DesignDeclaration, meta: RequestMeta
    ) -> tuple[DesignView, ProductLabel]:
        """A new pack design. A redesign names the design it replaces and when the switch
        happened (a date, or the last batch made in the old design); without either the old
        design stays matchable for the grace period."""
        async with UnitOfWork(self._sessions) as uow:
            session = uow.session
            product = await _product(session, nafdac_number)
            authorized = await _authorized(session, product)
            if not policies.can_upload_reference_images(actor, product, authorized):
                raise Forbidden(
                    "Pack designs are declared by the product's registration holder or an "
                    "organisation it authorised."
                )
            design = PackDesign(
                product_id=product.id,
                label=body.label,
                sold_loose=body.sold_loose,
                declared_by=actor.user_id,
                organization_id=_org_id(actor),
            )
            switch = None
            if body.replaces_design_id is not None:
                switch = await self._redesign(session, product, design, body)
            session.add(design)
            await session.flush()
            await AuditService(session).record(
                "pack_design.declared",
                actor_user_id=actor.user_id,
                actor_org_id=_org_id(actor),
                resource_type="pack_design",
                resource_id=design.id,
                meta=meta,
                details={
                    "nafdac_number": product.nafdac_number,
                    "replaces": str(body.replaces_design_id) if body.replaces_design_id else None,
                    "switch": switch,
                },
            )
            view = DesignView(design, self._missing(design, []))
            label = ProductLabel.of(product)
            await uow.commit()
        return view, label

    async def _redesign(
        self,
        session: AsyncSession,
        product: Product,
        design: PackDesign,
        body: DesignDeclaration,
    ) -> str:
        repo = PackDesignRepository(session)
        assert body.replaces_design_id is not None  # noqa: S101 - the caller checked
        old = await repo.for_update(body.replaces_design_id)
        if old is None or old.product_id != product.id:
            raise NotFound("The design to replace is not one of this product's designs.")
        if await repo.replaced(old.id):
            raise Conflict("Another design already replaces this one.")
        design.replaces_design_id = old.id
        if body.switch_date is not None:
            first_new = body.switch_date
        elif body.last_old_batch is not None:
            batch = await BatchRepository(session).by_number(
                product.id, normalize_batch_number(body.last_old_batch)
            )
            if batch is None or batch.manufactured_on is None:
                raise ValidationFailed(
                    "That batch is not declared with a manufacture date: declare it first, or "
                    "give the switch date.",
                    errors=[{"loc": ["body", "last_old_batch"], "msg": "unknown", "type": "value"}],
                )
            first_new = batch.manufactured_on + timedelta(days=1)
        else:
            old.matchable_until = add_months(_now(), self._grace_months)
            return f"unknown: old design matchable until {old.matchable_until.date()}"
        last_old = first_new - timedelta(days=1)
        if old.manufactured_from is not None and last_old < old.manufactured_from:
            raise ValidationFailed(
                "The switch is before the old design's first manufacture date.",
                errors=[{"loc": ["body"], "msg": "switch before the old design", "type": "value"}],
            )
        old.manufactured_until = last_old
        design.manufactured_from = first_new
        return f"new design from {first_new}"

    async def list_page(
        self, actor: Actor, nafdac_number: str, params: PageParams
    ) -> tuple[list[DesignView], ProductLabel]:
        async with UnitOfWork(self._sessions) as uow:
            session = uow.session
            product = await _product(session, nafdac_number)
            authorized = await _authorized(session, product)
            if not policies.can_read_reference_images(actor, product, authorized):
                raise NotFound(PRODUCT_NOT_FOUND)
            designs = await PackDesignRepository(session).list_page(
                params, PackDesign.product_id == product.id
            )
            images = ReferenceImageRepository(session)
            views = [
                DesignView(design, self._missing(design, await images.approved_sides(design.id)))
                for design in designs
            ]
            return views, ProductLabel.of(product)

    def _missing(self, design: PackDesign, sides: list[ImageSide]) -> dict[str, int]:
        return missing_photos(sides, sold_loose=design.sold_loose, minimums=self._minimums)
