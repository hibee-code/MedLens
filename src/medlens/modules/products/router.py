from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Form, Path, Query, Response, status

from medlens.core.config import Settings
from medlens.core.openapi import problem_responses
from medlens.core.pagination import Cursor, Page, PageParams, build_page, page_params
from medlens.core.routing import api_v1_router
from medlens.core.uploads import CsvUpload, ValidatedImage, read_csv_upload, validate_image_upload
from medlens.modules.auth.deps import Meta as RequestMetaDep
from medlens.modules.products.models import (
    INACTIVE_REGISTRATIONS,
    ImageSide,
    Product,
    ProductAuthorization,
    ProductClaim,
    ReferenceImage,
    ReviewStatus,
)
from medlens.modules.products.pack_designs import ReferenceMinimums
from medlens.modules.products.references import (
    DesignDeclaration,
    DesignView,
    PackDesignService,
    ReferenceImageService,
)
from medlens.modules.products.schemas import (
    AuthorizationCreate,
    AuthorizationRead,
    BatchImportResult,
    BatchRead,
    BatchWrite,
    ClaimCreate,
    ClaimRead,
    IngredientRead,
    PackDesignCreate,
    PackDesignRead,
    ProductRead,
    ReferenceImageRead,
    ReviewDecision,
    ShadowRescoreRead,
    WithdrawRequest,
)
from medlens.modules.products.service import (
    BatchService,
    ProductAuthorizationService,
    ProductClaimService,
    ProductLabel,
    ProductService,
)
from medlens.modules.rbac.access import Actor
from medlens.modules.rbac.deps import CurrentActor, require_permissions
from medlens.modules.rbac.permissions import Permission
from medlens.modules.scans.models import ShadowRescore, ShadowStatus
from medlens.ports.storage import StoragePort
from medlens.ratelimit.deps import limit_public_reads
from medlens.resources import Resources, get_app_settings, get_resources, get_storage

router = api_v1_router("/products", tags=["products"])
reference_images_router = api_v1_router("/reference-images", tags=["products"])
claims_router = api_v1_router("/product-claims", tags=["products"])

ResourcesDep = Annotated[Resources, Depends(get_resources)]
StorageDep = Annotated[StoragePort, Depends(get_storage)]
Params = Annotated[PageParams, Depends(page_params)]
BatchWriter = Annotated[Actor, Depends(require_permissions(Permission.BATCH_WRITE))]
ImageWriter = Annotated[Actor, Depends(require_permissions(Permission.REFERENCE_IMAGE_WRITE))]
Reviewer = Annotated[Actor, Depends(require_permissions(Permission.PRODUCT_REVIEW, fresh=True))]
Claimant = Annotated[Actor, Depends(require_permissions(Permission.ORG_MANAGE))]
SettingsDep = Annotated[Settings, Depends(get_app_settings)]
_BATCH_CREATED: dict[int | str, dict[str, Any]] = {
    201: {"description": "Batch created.", "model": BatchRead}
}
NafdacPath = Annotated[
    str,
    Path(max_length=32, description="NAFDAC number, e.g. 04-0005 (case and separators are free)."),
]


def _product(
    product: Product, gtins: dict[UUID, list[str]], score: float | None = None
) -> ProductRead:
    return ProductRead(
        nafdac_number=product.nafdac_number,
        brand_name=product.brand_name,
        generic_name=product.generic_name,
        strength=product.strength,
        dosage_form=product.dosage_form,
        pack_size=product.pack_size,
        manufacturer_name=product.manufacturer_name,
        registration_status=product.registration_status,
        registration_inactive=product.registration_status in INACTIVE_REGISTRATIONS,
        registration_date=product.registration_date,
        registration_expires_on=product.registration_expires_on,
        active_ingredients=[
            IngredientRead.model_validate(item) for item in product.active_ingredients or []
        ],
        source_url=product.source_url,
        retrieved_on=product.retrieved_on,
        gtins=gtins.get(product.id, []),
        manufacturer_onboarded=product.manufacturer_org_id is not None,
        match_score=score,
    )


def _reference(image: ReferenceImage, label: ProductLabel) -> ReferenceImageRead:
    return ReferenceImageRead(
        id=image.id,
        nafdac_number=label.nafdac_number,
        side=image.side,
        status=image.status,
        created_at=image.created_at,
        reviewed_at=image.reviewed_at,
        registration_inactive=label.registration_inactive,
        pack_design_id=image.pack_design_id,
        retake_reasons=list(image.retake_reasons or []),
        withdrawn_at=image.withdrawn_at,
        withdrawal_kind=image.withdrawal_kind,
    )


def _minimums(settings: Settings) -> ReferenceMinimums:
    verification = settings.verification
    return ReferenceMinimums(
        front=verification.reference_min_front,
        back=verification.reference_min_back,
        inner=verification.reference_min_inner,
    )


def _references(
    resources: Resources, storage: StoragePort, settings: Settings
) -> ReferenceImageService:
    return ReferenceImageService(
        resources.session_factory,
        storage,
        allow_self_approval=settings.verification.reference_image_self_approval,
        minimums=_minimums(settings),
    )


def _design(view: DesignView, label: ProductLabel) -> PackDesignRead:
    design = view.design
    return PackDesignRead(
        id=design.id,
        nafdac_number=label.nafdac_number,
        label=design.label,
        sold_loose=design.sold_loose,
        manufactured_from=design.manufactured_from,
        manufactured_until=design.manufactured_until,
        matchable_until=design.matchable_until,
        replaces_design_id=design.replaces_design_id,
        visual_ready=design.visual_ready,
        missing_photos=view.missing,
        created_at=design.created_at,
    )


_UNCHANGED_PRIORITY = 2


def _rescore(row: ShadowRescore) -> ShadowRescoreRead:
    return ShadowRescoreRead(
        scan_id=row.scan_id,
        scanned_at=row.scan_created_at,
        status=row.status.value,
        was_verdict=row.was_verdict.value if row.was_verdict else None,
        would_be_verdict=row.would_be_verdict.value if row.would_be_verdict else None,
        would_be_risk=row.would_be_risk,
        changed=row.status is ShadowStatus.DONE and row.priority < _UNCHANGED_PRIORITY,
        created_at=row.created_at,
    )


def _batch(batch: Any, label: ProductLabel) -> BatchRead:
    read = BatchRead.model_validate(batch)
    return read.model_copy(update={"registration_inactive": label.registration_inactive})


def _cursor(row: Product | ReferenceImage) -> Cursor:
    return Cursor(created_at=row.created_at, id=row.id)


# ------------------------------------------------------------------ public product lookup
@router.get(
    "",
    response_model=Page[ProductRead],
    summary="Search registered products",
    description=(
        "With `query`: an exact NAFDAC number match first, otherwise products whose brand or "
        "generic name is similar (trigram similarity, best first), at most `limit` results and "
        "no further pages. Without `query`: every product, newest first, cursor paginated. "
        "Public: no authentication needed. Rate-limited per client IP."
    ),
    responses=problem_responses(422, 429),
    dependencies=[Depends(limit_public_reads)],
)
async def list_products(
    resources: ResourcesDep,
    params: Params,
    query: Annotated[
        str | None,
        Query(min_length=2, max_length=100, description="NAFDAC number or (part of) a name."),
    ] = None,
) -> Page[ProductRead]:
    service = ProductService(resources.session_factory)
    if query is not None:
        hits = await service.search(query, params.limit)
        gtins = await service.gtins([hit.product for hit in hits])
        return Page(
            items=[_product(hit.product, gtins, hit.score) for hit in hits],
            next_cursor=None,
            has_more=False,
        )
    rows = await service.list_page(params)
    gtins = await service.gtins(rows)
    return build_page(
        rows, limit=params.limit, cursor_of=_cursor, to_item=lambda row: _product(row, gtins)
    )


@router.get(
    "/{nafdac_number}",
    response_model=ProductRead,
    summary="Look up a product by NAFDAC number",
    description=(
        "The registration record. Public: no authentication needed. Rate-limited per client IP."
    ),
    responses=problem_responses(404, 429),
    dependencies=[Depends(limit_public_reads)],
)
async def get_product(nafdac_number: NafdacPath, resources: ResourcesDep) -> ProductRead:
    service = ProductService(resources.session_factory)
    product = await service.get(nafdac_number)
    return _product(product, await service.gtins([product]))


# ------------------------------------------------------------------ batches
@router.get(
    "/{nafdac_number}/batches",
    response_model=Page[BatchRead],
    summary="List a product's declared batches",
    description=(
        "Batches its manufacturer declared, newest first. Visible to the manufacturer, "
        "regulators and platform admins only (batch numbers would help counterfeiters)."
    ),
    responses=problem_responses(401, 403, 404, 422),
)
async def list_batches(
    nafdac_number: NafdacPath, actor: CurrentActor, resources: ResourcesDep, params: Params
) -> Page[BatchRead]:
    service = BatchService(resources.session_factory)
    rows, label = await service.list_page(actor, nafdac_number, params)
    return build_page(
        rows,
        limit=params.limit,
        cursor_of=lambda batch: Cursor(created_at=batch.created_at, id=batch.id),
        to_item=lambda batch: _batch(batch, label),
    )


@router.put(
    "/{nafdac_number}/batches/{batch_number}",
    response_model=BatchRead,
    summary="Declare or update a batch",
    description=(
        "Creates the batch (201) or replaces its details (200). Only the product's registration "
        "holder (linked by an approved product claim) or an organisation it authorised "
        "(recorded by a platform admin) can declare its batches."
    ),
    responses=_BATCH_CREATED | problem_responses(401, 403, 404, 422),
)
async def put_batch(
    nafdac_number: NafdacPath,
    batch_number: str,
    body: BatchWrite,
    actor: BatchWriter,
    resources: ResourcesDep,
    meta: RequestMetaDep,
    response: Response,
) -> BatchRead:
    batch, created, label = await BatchService(resources.session_factory).put(
        actor, nafdac_number, batch_number, body, meta
    )
    if created:
        response.status_code = status.HTTP_201_CREATED
    return _batch(batch, label)


@router.post(
    "/{nafdac_number}/batches/import",
    response_model=BatchImportResult,
    summary="Import batches from a CSV file",
    description=(
        "UTF-8 CSV with the header `batch_number,expires_on[,manufactured_on][,quantity]"
        "[,distribution_states]`; dates as YYYY-MM-DD, states as ISO codes or names separated "
        "by `;`. Up to 5,000 rows and 2 MB. All or nothing: if any row is invalid nothing is "
        "imported and the 422 response lists every problem, with `loc` "
        '`["body", "file", <row>, <column>]` (row 1 is the header).'
    ),
    responses=problem_responses(401, 403, 404, 413, 422),
)
async def import_batches(
    nafdac_number: NafdacPath,
    upload: Annotated[CsvUpload, Depends(read_csv_upload)],
    actor: BatchWriter,
    resources: ResourcesDep,
    meta: RequestMetaDep,
) -> BatchImportResult:
    result = await BatchService(resources.session_factory).import_csv(
        actor, nafdac_number, upload.data, meta
    )
    return BatchImportResult(rows=result.rows, created=result.created, updated=result.updated)


# ------------------------------------------------------------------ reference images
@router.get(
    "/{nafdac_number}/reference-images",
    response_model=Page[ReferenceImageRead],
    summary="List a product's reference images",
    description=(
        "Photos of the genuine pack, newest first, with their review status. Visible to the "
        "product's manufacturer and to reviewers (`product:review`)."
    ),
    responses=problem_responses(401, 403, 404, 422),
)
async def list_reference_images(
    nafdac_number: NafdacPath,
    actor: CurrentActor,
    resources: ResourcesDep,
    storage: StorageDep,
    params: Params,
    settings: SettingsDep,
) -> Page[ReferenceImageRead]:
    images, label = await _references(resources, storage, settings).list_page(
        actor, nafdac_number, params
    )
    return build_page(
        images,
        limit=params.limit,
        cursor_of=_cursor,
        to_item=lambda image: _reference(image, label),
    )


@router.post(
    "/{nafdac_number}/reference-images",
    status_code=status.HTTP_201_CREATED,
    response_model=ReferenceImageRead,
    summary="Upload a reference image of the genuine pack",
    description=(
        "Multipart upload (`image`, `side`, optional `pack_design_id`; default: the product's "
        "latest pack design) by the product's registration holder or an organisation it "
        "authorised. The image is validated and re-encoded like scan photos (metadata stripped). "
        "The worker then checks it like a scan photo (quality gate, pack detection, and "
        "near-duplicates of the same design and side: vary the angle and lighting); a failure "
        "turns it `needs_retake` with the reasons. A regulator then approves or rejects it. A "
        "design is used for visual matching once its approved photos meet the minimum set: 3 "
        "front, 2 back, and 1 inner pack (blister, bottle or sachet) when sold loose; side "
        "panels are recommended where they carry the NAFDAC number or batch."
    ),
    responses=problem_responses(401, 403, 404, 413, 415, 422, 503),
)
async def upload_reference_image(
    nafdac_number: NafdacPath,
    image: Annotated[ValidatedImage, Depends(validate_image_upload)],
    side: Annotated[ImageSide, Form(description="Which side of the pack the photo shows.")],
    actor: ImageWriter,
    resources: ResourcesDep,
    storage: StorageDep,
    settings: SettingsDep,
    meta: RequestMetaDep,
    pack_design_id: Annotated[
        UUID | None, Form(description="The pack design (default: the latest).")
    ] = None,
) -> ReferenceImageRead:
    reference, label = await _references(resources, storage, settings).upload(
        actor, nafdac_number, image, side, meta, pack_design_id
    )
    return _reference(reference, label)


@router.post(
    "/{nafdac_number}/pack-designs",
    status_code=status.HTTP_201_CREATED,
    response_model=PackDesignRead,
    summary="Declare a pack design",
    description=(
        "By the registration holder or an organisation it authorised. A redesign names the "
        "design it replaces and when the switch happened: `switch_date` (first manufacture date "
        "in the new design) or `last_old_batch` (a declared batch). The old design then matches "
        "batches made up to the switch, the new one those made after. Without either, the old "
        "design stays matchable for 36 months. Audited."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def declare_pack_design(
    nafdac_number: NafdacPath,
    body: PackDesignCreate,
    actor: ImageWriter,
    resources: ResourcesDep,
    settings: SettingsDep,
    meta: RequestMetaDep,
) -> PackDesignRead:
    service = PackDesignService(
        resources.session_factory,
        minimums=_minimums(settings),
        grace_months=settings.verification.pack_design_grace_months,
    )
    declaration = DesignDeclaration(
        label=body.label,
        sold_loose=body.sold_loose,
        replaces_design_id=body.replaces_design_id,
        switch_date=body.switch_date,
        last_old_batch=body.last_old_batch,
    )
    view, label = await service.declare(actor, nafdac_number, declaration, meta)
    return _design(view, label)


@router.get(
    "/{nafdac_number}/pack-designs",
    response_model=Page[PackDesignRead],
    summary="List a product's pack designs",
    description=(
        "Newest first, each with its manufacture window, whether its reference set is complete "
        "(`visual_ready`) and what it still lacks. Visible to the product's manufacturer and to "
        "reviewers."
    ),
    responses=problem_responses(401, 403, 404, 422),
)
async def list_pack_designs(
    nafdac_number: NafdacPath,
    actor: CurrentActor,
    resources: ResourcesDep,
    settings: SettingsDep,
    params: Params,
) -> Page[PackDesignRead]:
    service = PackDesignService(resources.session_factory, minimums=_minimums(settings))
    views, label = await service.list_page(actor, nafdac_number, params)
    return build_page(
        views,
        limit=params.limit,
        cursor_of=lambda view: Cursor(created_at=view.design.created_at, id=view.design.id),
        to_item=lambda view: _design(view, label),
    )


@reference_images_router.post(
    "/{image_id}/review",
    response_model=ReferenceImageRead,
    summary="Approve or reject a reference image",
    description=(
        "A regulator's decision (`product:review`); approved images count towards their pack "
        "design's reference set. Each image is reviewed once, after the automatic check "
        "(409 while it runs, or when the photo needs a retake). Platform admins never approve "
        "or reject, nobody approves an image they uploaded or one from their own organisation "
        "(403), and the uploader may still reject their own image."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def review_reference_image(
    image_id: UUID,
    body: ReviewDecision,
    actor: Reviewer,
    resources: ResourcesDep,
    storage: StorageDep,
    settings: SettingsDep,
    meta: RequestMetaDep,
) -> ReferenceImageRead:
    reference, label = await _references(resources, storage, settings).review(
        actor, image_id, body.reference_status, body.note, meta
    )
    return _reference(reference, label)


@reference_images_router.post(
    "/{image_id}/withdraw",
    response_model=ReferenceImageRead,
    summary="Withdraw a reference image",
    description=(
        "Takes the image out of use at once (a wrong photo): by the product's registration "
        "holder or an organisation it authorised, by a regulator, or by a platform admin for an "
        "urgent technical reason or an obvious mistake (`urgency`). Audited with the reason. "
        "Scans that used an approved image are re-scored in shadow (no model calls) and listed "
        "for regulators under `/reference-images/{id}/rescores`; their verdicts change only "
        "through review."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def withdraw_reference_image(
    image_id: UUID,
    body: WithdrawRequest,
    actor: CurrentActor,
    resources: ResourcesDep,
    storage: StorageDep,
    settings: SettingsDep,
    meta: RequestMetaDep,
) -> ReferenceImageRead:
    reference, label = await _references(resources, storage, settings).withdraw(
        actor, image_id, body.reason, body.urgency, meta
    )
    return _reference(reference, label)


@reference_images_router.get(
    "/{image_id}/rescores",
    response_model=Page[ShadowRescoreRead],
    summary="Scans re-scored after a withdrawal",
    description=(
        "For regulators and platform admins: each scan that used the withdrawn image, with the "
        "verdict clients see (`was_verdict`) and the one today's data gives "
        "(`would_be_verdict`). Scans that were LIKELY_GENUINE and would now be flagged come "
        "first, then other changes, then unchanged ones. Nothing here changes a verdict: that "
        "takes a review."
    ),
    responses=problem_responses(401, 403, 404, 422),
)
async def list_rescores(
    image_id: UUID,
    actor: CurrentActor,
    resources: ResourcesDep,
    storage: StorageDep,
    settings: SettingsDep,
    params: Params,
) -> Page[ShadowRescoreRead]:
    rows = await _references(resources, storage, settings).rescores_page(actor, image_id, params)
    return build_page(
        rows,
        limit=params.limit,
        cursor_of=lambda row: Cursor(created_at=row.created_at, id=row.id, rank=row.priority),
        to_item=_rescore,
    )


# ------------------------------------------------------------------ authorisations
def _authorization(row: ProductAuthorization, label: ProductLabel) -> AuthorizationRead:
    return AuthorizationRead(
        id=row.id,
        nafdac_number=label.nafdac_number,
        organization_id=row.organization_id,
        note=row.note,
        active=row.revoked_at is None,
        created_at=row.created_at,
        revoked_at=row.revoked_at,
    )


@router.post(
    "/{nafdac_number}/authorizations",
    status_code=status.HTTP_201_CREATED,
    response_model=AuthorizationRead,
    summary="Authorise another organisation for a product",
    description=(
        "A platform admin records that the registration holder authorises an organisation "
        "(a contract manufacturer, an importer) to declare batches and upload reference images "
        "for this product; the holder's evidence goes in `note`. The product must have a linked "
        "holder (an approved product claim). Audited."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def grant_authorization(
    nafdac_number: NafdacPath,
    body: AuthorizationCreate,
    actor: CurrentActor,
    resources: ResourcesDep,
    meta: RequestMetaDep,
) -> AuthorizationRead:
    service = ProductAuthorizationService(resources.session_factory)
    row, label = await service.grant(actor, nafdac_number, body.organization_id, body.note, meta)
    return _authorization(row, label)


@router.get(
    "/{nafdac_number}/authorizations",
    response_model=list[AuthorizationRead],
    summary="List a product's authorised organisations",
    description=(
        "Current and revoked authorisations, newest first. For platform admins and the "
        "registration holder."
    ),
    responses=problem_responses(401, 403, 404, 422),
)
async def list_authorizations(
    nafdac_number: NafdacPath, actor: CurrentActor, resources: ResourcesDep
) -> list[AuthorizationRead]:
    service = ProductAuthorizationService(resources.session_factory)
    rows, label = await service.list_for_product(actor, nafdac_number)
    return [_authorization(row, label) for row in rows]


@router.post(
    "/{nafdac_number}/authorizations/{authorization_id}/revoke",
    response_model=AuthorizationRead,
    summary="Revoke an authorisation",
    description=(
        "The organisation can no longer declare batches or upload reference images for the "
        "product; what it declared stays. Platform admins only; audited."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def revoke_authorization(
    nafdac_number: NafdacPath,
    authorization_id: UUID,
    actor: CurrentActor,
    resources: ResourcesDep,
    meta: RequestMetaDep,
) -> AuthorizationRead:
    service = ProductAuthorizationService(resources.session_factory)
    row, label = await service.revoke(actor, nafdac_number, authorization_id, meta)
    return _authorization(row, label)


# ------------------------------------------------------------------ product claims
def _claim(row: tuple[ProductClaim, str]) -> ClaimRead:
    claim, number = row
    return ClaimRead(
        id=claim.id,
        organization_id=claim.organization_id,
        nafdac_number=number,
        status=claim.status,
        note=claim.note,
        review_note=claim.review_note,
        created_at=claim.created_at,
        reviewed_at=claim.reviewed_at,
    )


@claims_router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=ClaimRead,
    summary="Claim a registered product for your organization",
    description=(
        "A verified manufacturer's administrator asks to be linked to a product, so it can "
        "declare batches and upload reference images. A regulator or platform admin reviews "
        "the claim."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def create_claim(
    body: ClaimCreate, actor: Claimant, resources: ResourcesDep, meta: RequestMetaDep
) -> ClaimRead:
    service = ProductClaimService(resources.session_factory)
    return _claim(await service.create(actor, body.nafdac_number, body.note, meta))


@claims_router.get(
    "",
    response_model=Page[ClaimRead],
    summary="List product claims",
    description=(
        "Reviewers see every claim; manufacturers see their own organization's. Newest first."
    ),
    responses=problem_responses(401, 403, 422),
)
async def list_claims(
    actor: CurrentActor,
    resources: ResourcesDep,
    params: Params,
    claim_status: Annotated[
        ReviewStatus | None, Query(alias="status", description="Only claims in this status.")
    ] = None,
) -> Page[ClaimRead]:
    rows = await ProductClaimService(resources.session_factory).list_page(
        actor, claim_status, params
    )
    return build_page(
        rows,
        limit=params.limit,
        cursor_of=lambda row: Cursor(created_at=row[0].created_at, id=row[0].id),
        to_item=_claim,
    )


@claims_router.post(
    "/{claim_id}/review",
    response_model=ClaimRead,
    summary="Approve or reject a product claim",
    description=(
        "A human decision (`product:review`). Approval links the product to the claiming "
        "manufacturer, replacing any earlier link (recorded in the audit log)."
    ),
    responses=problem_responses(401, 403, 404, 409, 422),
)
async def review_claim(
    claim_id: UUID,
    body: ReviewDecision,
    actor: Reviewer,
    resources: ResourcesDep,
    meta: RequestMetaDep,
) -> ClaimRead:
    service = ProductClaimService(resources.session_factory)
    return _claim(await service.review(actor, claim_id, body.status, body.note, meta))
