"""Worker side of reference images (decision log, "Manufacturer reference images through
product claims"): the automatic check of each upload, the readiness of each pack design's
reference set, and the shadow re-scores of scans after an image is withdrawn.

Plain functions over a sync session, so the Celery tasks (workers/tasks.py) stay thin and the
rules can be tested directly.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

import structlog
from sqlalchemy import Text, case, cast, or_, select
from sqlalchemy.orm import Session

from medlens.core.config import Settings
from medlens.modules.products.models import PackDesign, ReferenceImage, ReferenceStatus
from medlens.modules.products.pack_designs import ReferenceMinimums, meets_minimum
from medlens.modules.scans.models import Scan, ShadowRescore, ShadowStatus, Verdict
from medlens.modules.verification.pack_crop import crop_pack, visual_embedding, visual_model_version
from medlens.modules.verification.pipeline import quality_reasons
from medlens.modules.verification.repository import hamming
from medlens.modules.verification.scoring import Score
from medlens.modules.verification.service import pipeline_config
from medlens.ports.embedding import EmbeddingPort
from medlens.ports.image_analysis import ImageAnalysisPort
from medlens.ports.storage import ObjectNotFoundError, SyncStoragePort
from medlens.queue import outbox

log = structlog.stdlib.get_logger(__name__)

CheckOutcome = Literal["missing", "skipped", "needs_retake", "checked", "embedded"]
NO_PACK = "no_pack_detected"
NEAR_DUPLICATE = "near_duplicate"
MAX_RESCORES = 1000  # per batch; the rest run in the next batches (owner, 2026-12-02)
# Listing priority (ShadowRescore.priority): most urgent first.
FLAGGED = frozenset({Verdict.SUSPICIOUS, Verdict.UNREGISTERED})


def minimums(settings: Settings) -> ReferenceMinimums:
    verification = settings.verification
    return ReferenceMinimums(
        front=verification.reference_min_front,
        back=verification.reference_min_back,
        inner=verification.reference_min_inner,
    )


# ------------------------------------------------------------------------- upload check
def check_and_embed(
    session: Session,
    storage: SyncStoragePort,
    analyzer: ImageAnalysisPort,
    embedder: EmbeddingPort | None,
    settings: Settings,
    image_id: UUID,
) -> CheckOutcome:
    """The automatic check of a pending upload (quality gate, pack detection, near-duplicates
    of the same design and side), then the embedding for visual matching. A failed check makes
    the image needs_retake with its reasons; nobody can approve it."""
    image = session.get(ReferenceImage, image_id, with_for_update=True)
    if image is None or image.deleted_at is not None:
        return "missing"
    verification = settings.verification
    crop = verification.pack_crop
    version = visual_model_version(embedder, crop=crop) if embedder is not None else None
    to_check = image.quality_checked_at is None and image.status is ReferenceStatus.PENDING
    to_embed = (
        embedder is not None
        and image.status not in {ReferenceStatus.NEEDS_RETAKE, ReferenceStatus.WITHDRAWN}
        and (image.embedding is None or image.embedding_model_version != version)
    )
    if not (to_check or to_embed):
        return "skipped"
    try:
        data = storage.get(image.s3_key)
    except ObjectNotFoundError:
        log.warning("reference_image.missing", reference_image_id=str(image_id))
        return "missing"
    assessment = analyzer.assess(data)
    image.phash = assessment.phash
    if to_check:
        reasons = [
            reason.value for reason in quality_reasons(assessment, pipeline_config(settings))
        ]
        if crop and not crop_pack(data).detected:
            reasons.append(NO_PACK)
        if _near_duplicate(session, image, verification.reference_distinct_bits):
            reasons.append(NEAR_DUPLICATE)
        image.quality_checked_at = datetime.now(image.created_at.tzinfo)
        if reasons:
            image.status = ReferenceStatus.NEEDS_RETAKE
            image.retake_reasons = reasons
            log.info(
                "reference_image.needs_retake", reference_image_id=str(image_id), reasons=reasons
            )
            return "needs_retake"
    if not to_embed or embedder is None:
        return "checked"
    image.embedding, cropped = visual_embedding(embedder, data, crop=crop)
    image.embedding_model_version = version
    if cropped is not None and not cropped.detected:
        log.warning(
            "reference_image.no_pack_detected",
            reference_image_id=str(image_id),
            reason=cropped.reason,
        )
    return "embedded"


def _near_duplicate(session: Session, image: ReferenceImage, distinct_bits: int) -> bool:
    """Another usable photo of the same design and side is perceptually the same shot: the
    reference set must vary angle and lighting."""
    others = session.scalars(
        select(ReferenceImage.phash).where(
            ReferenceImage.pack_design_id == image.pack_design_id,
            ReferenceImage.side == image.side,
            ReferenceImage.id != image.id,
            ReferenceImage.deleted_at.is_(None),
            ReferenceImage.phash.is_not(None),
            ReferenceImage.status.in_([ReferenceStatus.PENDING, ReferenceStatus.APPROVED]),
        )
    )
    return any(hamming(image.phash or 0, other or 0) <= distinct_bits for other in others)


# ------------------------------------------------------------------------- readiness
def refresh_readiness(session: Session, design: PackDesign, required: ReferenceMinimums) -> bool:
    sides = session.scalars(
        select(ReferenceImage.side).where(
            ReferenceImage.pack_design_id == design.id,
            ReferenceImage.status == ReferenceStatus.APPROVED,
            ReferenceImage.deleted_at.is_(None),
        )
    ).all()
    ready = meets_minimum(sides, sold_loose=design.sold_loose, minimums=required)
    changed = design.visual_ready != ready
    design.visual_ready = ready
    return changed


def refresh_all_readiness(session: Session, required: ReferenceMinimums) -> int:
    """After a change of the configured minimum set: every design re-evaluated (hourly)."""
    designs = session.scalars(select(PackDesign).with_for_update(skip_locked=True)).all()
    changed = sum(refresh_readiness(session, design, required) for design in designs)
    if changed:
        log.info("pack_design.readiness_changed", designs=changed)
    return changed


# ------------------------------------------------------------------------- shadow re-scores
@dataclass(frozen=True, slots=True)
class Affected:
    scan_id: UUID
    created_at: datetime
    verdict: Verdict | None


def affected_scans(
    session: Session,
    image: ReferenceImage,
    approved_at: datetime | None,
    withdrawn_at: datetime,
    limit: int = MAX_RESCORES,
) -> tuple[list[Affected], bool]:
    """The next batch of scans to re-score for a withdrawn image, and whether more remain.
    Scans of the product made while the image was approved whose visual check used it (those
    that record it as their closest reference, and, from before that was recorded, those
    compared with the product's references at all), not yet re-scored for this image;
    LIKELY_GENUINE scans first (the verdicts that may have let a counterfeit pass)."""
    visual = Scan.signals["visual_check"]
    used_it = cast(visual["reference_image_id"].astext, Text) == str(image.id)
    unrecorded = visual["reference_image_id"].astext.is_(None) & visual["similarity"].astext.is_not(
        None
    )
    already = (
        select(ShadowRescore.scan_id)
        .where(ShadowRescore.reference_image_id == image.id)
        .scalar_subquery()
    )
    genuine_first = case((Scan.final_verdict == Verdict.LIKELY_GENUINE, 0), else_=1)
    statement = (
        select(Scan.id, Scan.created_at, Scan.final_verdict)
        .where(
            Scan.matched_product_id == image.product_id,
            Scan.created_at <= withdrawn_at,
            or_(used_it, unrecorded),
            Scan.id.not_in(already),
        )
        .order_by(genuine_first, Scan.created_at, Scan.id)
        .limit(limit + 1)
    )
    if approved_at is not None:
        statement = statement.where(Scan.created_at >= approved_at)
    rows = session.execute(statement).all()
    return [Affected(row[0], row[1], row[2]) for row in rows[:limit]], len(rows) > limit


def priority(was: Verdict | None, would_be: Verdict | None) -> int:
    """0: was LIKELY_GENUINE, would now be flagged; 1: another change; 2: unchanged."""
    if was is Verdict.LIKELY_GENUINE and would_be in FLAGGED:
        return 0
    return 1 if was != would_be else 2


def shadow_rescore(
    session: Session,
    image_id: UUID,
    approved_at: datetime | None,
    withdrawn_at: datetime,
    score: Callable[[UUID], Score | None],
    limit: int = MAX_RESCORES,
) -> int:
    """Re-score, in shadow, one batch of the scans that used the withdrawn image: rows in
    shadow_rescores for regulators ("was X, would now be Y"); the scans themselves never
    change. When more remain, the same outbox event is emitted again in this transaction, so the
    next batch runs until every affected scan has been re-scored."""
    image = session.get(ReferenceImage, image_id)
    if image is None:
        return 0
    batch, more = affected_scans(session, image, approved_at, withdrawn_at, limit)
    done = 0
    for scan in batch:
        row = ShadowRescore(
            scan_id=scan.scan_id,
            scan_created_at=scan.created_at,
            reference_image_id=image_id,
            product_id=image.product_id,
            was_verdict=scan.verdict,
        )
        session.add(row)
        try:
            result = score(scan.scan_id)
        except Exception as exc:  # noqa: BLE001 - one scan's failure must not stop the others
            row.status, row.error = ShadowStatus.FAILED, type(exc).__name__
            log.warning(
                "reference_image.rescore_failed", scan_id=str(scan.scan_id), error=row.error
            )
            continue
        if result is None:
            row.status, row.error = ShadowStatus.FAILED, "scan_unavailable"
            continue
        row.status = ShadowStatus.DONE
        row.would_be_verdict = result.verdict
        row.would_be_risk = result.risk_score
        row.would_be_scorer_version = result.scorer_version
        row.priority = priority(row.was_verdict, result.verdict)
        done += 1
    if more:
        outbox.emit_sync(
            session,
            outbox.REFERENCE_IMAGE_WITHDRAWN,
            aggregate_type="reference_image",
            aggregate_id=image_id,
            payload={
                "approved_at": approved_at.isoformat() if approved_at else None,
                "withdrawn_at": withdrawn_at.isoformat(),
            },
        )
    log.info("reference_image.rescored", reference_image_id=str(image_id), scans=done, more=more)
    return done
