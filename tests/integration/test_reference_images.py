"""Manufacturer reference images (decision log, "Manufacturer reference images through product
claims"): who reviews, the second-person and own-organisation rules, withdrawal, pack designs
and their minimum sets, and the shadow re-scores listed for regulators. The photos are
placeholders (pack_photo), not real packs."""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from medlens.db.models import OutboxEvent
from medlens.modules.audit.models import AuditLog
from medlens.modules.organizations.models import Organization
from medlens.modules.products.models import PackDesign, Product, ReferenceImage
from medlens.modules.rbac.models import RoleName
from medlens.modules.scans.models import ShadowRescore, ShadowStatus, Verdict
from medlens.modules.users.models import User
from medlens.queue import outbox
from tests.integration.api_support import Api, pack_photo, photo

pytestmark = pytest.mark.integration


def mfa(api: Api, user: User, organization: Organization | None = None) -> dict[str, str]:
    return api.bearer(api.token(user, organization=organization, auth_methods=("pwd", "mfa")))


async def holder(api: Api) -> tuple[User, Organization, Product]:
    admin, organization = await api.user_with_role(RoleName.MANUFACTURER_ADMIN)
    assert organization is not None
    product = await api.create_product(manufacturer=organization)
    return admin, organization, product


async def regulator(api: Api) -> tuple[User, Organization]:
    user, organization = await api.user_with_role(RoleName.REGULATOR_ADMIN)
    assert organization is not None
    return user, organization


async def upload(
    api: Api,
    headers: dict[str, str],
    product: Product,
    side: str = "front",
    *,
    data: bytes | None = None,
    design: str | None = None,
    checked: bool = True,
) -> str:
    form = {"side": side, **({"pack_design_id": design} if design else {})}
    response = await api.client.post(
        f"/api/v1/products/{product.nafdac_number}/reference-images",
        files={
            "image": (f"{side}.jpg", data or pack_photo(len(api.storage.objects)), "image/jpeg")
        },
        data=form,
        headers=headers,
    )
    assert response.status_code == 201, response.text
    image_id: str = response.json()["id"]
    if checked:
        api.check_reference(image_id)
    return image_id


async def review(api: Api, headers: dict[str, str], image_id: str, decision: str) -> Any:
    return await api.client.post(
        f"/api/v1/reference-images/{image_id}/review",
        json={"decision": decision},
        headers=headers,
    )


async def withdraw(api: Api, headers: dict[str, str], image_id: str, **body: object) -> Any:
    return await api.client.post(
        f"/api/v1/reference-images/{image_id}/withdraw",
        json={"reason": "Wrong carton photographed.", **body},
        headers=headers,
    )


async def designs(api: Api, headers: dict[str, str], product: Product) -> list[dict[str, Any]]:
    response = await api.client.get(
        f"/api/v1/products/{product.nafdac_number}/pack-designs", headers=headers
    )
    assert response.status_code == 200, response.text
    items: list[dict[str, Any]] = response.json()["items"]
    return items


# ------------------------------------------------------------------------- review rules
async def test_platform_admins_never_approve_or_reject(api: Api) -> None:
    admin, organization, product = await holder(api)
    platform = await api.create_user(global_role=RoleName.PLATFORM_ADMIN)
    image_id = await upload(api, mfa(api, admin, organization), product)

    approve = await review(api, mfa(api, platform), image_id, "approve")
    reject = await review(api, mfa(api, platform), image_id, "reject")

    assert (approve.status_code, reject.status_code) == (403, 403)
    assert "never approve or reject" in approve.json()["detail"]


async def test_only_regulators_review(api: Api) -> None:
    admin, organization, product = await holder(api)
    pharmacist, pharmacy = await api.user_with_role(RoleName.PHARMACY_ADMIN)
    image_id = await upload(api, mfa(api, admin, organization), product)

    by_manufacturer = await review(api, mfa(api, admin, organization), image_id, "approve")
    by_pharmacist = await review(api, mfa(api, pharmacist, pharmacy), image_id, "approve")

    assert by_manufacturer.status_code == 403  # manufacturers never approve their own images
    assert by_pharmacist.status_code == 403


async def test_nobody_approves_an_image_they_uploaded(api: Api) -> None:
    """A person in both the holder's and a regulator's organisation: the upload in one role
    cannot be approved in the other; rejecting it is still allowed."""
    _, organization, product = await holder(api)
    _, regulator_org = await regulator(api)
    both = await api.create_user()
    await api.add_member(both, organization, RoleName.MANUFACTURER_STAFF)
    await api.add_member(both, regulator_org, RoleName.REGULATOR_ADMIN)
    image_id = await upload(api, mfa(api, both, organization), product)

    own = await review(api, mfa(api, both, regulator_org), image_id, "approve")
    still = await api.reload(ReferenceImage, image_id)
    status = still.status.value
    rejected_own = await review(api, mfa(api, both, regulator_org), image_id, "reject")

    assert own.status_code == 403
    assert "another reviewer" in own.json()["detail"]
    assert status == "pending"
    assert rejected_own.status_code == 200  # rejecting your own upload stays allowed
    assert "reference_image.self_approval_refused" in await api.audit_actions(both.id)


async def test_self_approval_only_with_the_local_flag(api: Api) -> None:
    from medlens.resources import get_app_settings

    settings = api.app.state.settings
    api.app.dependency_overrides[get_app_settings] = lambda: settings.model_copy(
        update={
            "verification": settings.verification.model_copy(
                update={"reference_image_self_approval": True}
            )
        }
    )
    _, organization, product = await holder(api)
    _, regulator_org = await regulator(api)
    both = await api.create_user()
    await api.add_member(both, organization, RoleName.MANUFACTURER_STAFF)
    await api.add_member(both, regulator_org, RoleName.REGULATOR_ADMIN)
    image_id = await upload(api, mfa(api, both, organization), product)

    approved = await review(api, mfa(api, both, regulator_org), image_id, "approve")

    assert approved.status_code == 200, approved.text


async def test_nobody_approves_an_image_from_their_own_organisation(api: Api) -> None:
    admin, organization, product = await holder(api)
    reviewer, reviewer_org = await regulator(api)
    image_id = await upload(api, mfa(api, admin, organization), product)
    with api.sync_sessions() as session, session.begin():
        stored = session.get(ReferenceImage, image_id)
        assert stored is not None
        stored.organization_id = reviewer_org.id  # as if uploaded by an authorised regulator

    response = await review(api, mfa(api, reviewer, reviewer_org), image_id, "approve")

    assert response.status_code == 403
    assert "own organisation" in response.json()["detail"]


async def test_a_photo_that_needs_a_retake_cannot_be_approved(api: Api) -> None:
    admin, organization, product = await holder(api)
    reviewer, reviewer_org = await regulator(api)
    headers = mfa(api, admin, organization)
    shot = pack_photo(91)
    await upload(api, headers, product, data=shot)
    noise = await upload(api, headers, product, data=photo((900, 700)))  # no pack in it
    same = await upload(api, headers, product, data=shot)  # the same shot again

    stored_noise = await api.reload(ReferenceImage, noise)
    stored_same = await api.reload(ReferenceImage, same)
    response = await review(api, mfa(api, reviewer, reviewer_org), noise, "approve")

    assert (stored_noise.status.value, stored_noise.retake_reasons) == (
        "needs_retake",
        ["no_pack_detected"],
    )
    assert stored_same.retake_reasons == ["near_duplicate"]  # vary the angle or lighting
    assert response.status_code == 409


# ------------------------------------------------------------------------- withdrawal
async def test_withdrawal_by_holder_regulator_and_urgent_platform_admin(api: Api) -> None:
    admin, organization, product = await holder(api)
    reviewer, reviewer_org = await regulator(api)
    platform = await api.create_user(global_role=RoleName.PLATFORM_ADMIN)
    rival, rival_org = await api.user_with_role(RoleName.MANUFACTURER_ADMIN)
    headers = mfa(api, admin, organization)
    pending = await upload(api, headers, product)
    approved = await upload(api, headers, product)
    third = await upload(api, headers, product)
    await review(api, mfa(api, reviewer, reviewer_org), approved, "approve")

    by_holder = await withdraw(api, headers, pending)
    again = await withdraw(api, headers, pending)
    approve_withdrawn = await review(api, mfa(api, reviewer, reviewer_org), pending, "approve")
    by_regulator = await withdraw(api, mfa(api, reviewer, reviewer_org), approved)
    not_urgent = await withdraw(api, mfa(api, platform), third)
    urgent = await withdraw(api, mfa(api, platform), third, urgency="technical")
    by_rival = await withdraw(api, mfa(api, rival, rival_org), approved)

    assert by_holder.status_code == 200, by_holder.text
    assert by_holder.json()["status"] == "withdrawn"
    assert by_holder.json()["withdrawal_kind"] == "holder"
    assert again.status_code == 409
    assert approve_withdrawn.status_code == 409
    assert by_regulator.json()["withdrawal_kind"] == "reviewer"
    assert not_urgent.status_code == 422  # platform admins withdraw only urgently
    assert urgent.json()["withdrawal_kind"] == "urgent_technical"
    assert by_rival.status_code in {404, 409}
    with api.sync_sessions() as session:
        events = list(
            session.scalars(
                select(OutboxEvent.aggregate_id).where(
                    OutboxEvent.event_type == outbox.REFERENCE_IMAGE_WITHDRAWN
                )
            )
        )
        audit = session.scalar(
            select(AuditLog.metadata_).where(
                AuditLog.action == "reference_image.withdrawn",
                AuditLog.resource_id == str(approved),
            )
        )
    # Only the approved image's withdrawal re-scores scans.
    assert str(approved) in [str(event) for event in events]
    assert str(pending) not in [str(event) for event in events]
    assert audit == {
        "kind": "reviewer",
        "reason": "Wrong carton photographed.",
        "was_approved": True,
    }


# ------------------------------------------------------------------------- pack designs
async def test_a_design_is_ready_once_its_minimum_set_is_approved(api: Api) -> None:
    admin, organization, product = await holder(api)
    reviewer, reviewer_org = await regulator(api)
    headers, regulator_headers = mfa(api, admin, organization), mfa(api, reviewer, reviewer_org)
    approved: list[str] = []
    for side in ("front", "front", "front", "back", "back"):
        image_id = await upload(api, headers, product, side)
        assert (await review(api, regulator_headers, image_id, "approve")).status_code == 200
        approved.append(image_id)

    before = (await designs(api, headers, product))[0]
    blister = await upload(api, headers, product, "blister")
    await review(api, regulator_headers, blister, "approve")
    ready = (await designs(api, headers, product))[0]
    await withdraw(api, regulator_headers, approved[0])
    after = (await designs(api, headers, product))[0]

    assert before["visual_ready"] is False
    assert before["missing_photos"] == {"inner": 1}  # sold loose by default
    assert ready["visual_ready"] is True
    assert ready["missing_photos"] == {}
    assert after["visual_ready"] is False  # a withdrawal can switch it off
    assert after["missing_photos"] == {"front": 1}


async def test_a_redesign_splits_the_batches(api: Api) -> None:
    admin, organization, product = await holder(api)
    headers = mfa(api, admin, organization)
    url = f"/api/v1/products/{product.nafdac_number}/pack-designs"
    batch = await api.client.put(
        f"/api/v1/products/{product.nafdac_number}/batches/OLD-LAST-1",
        json={"manufactured_on": "2025-12-15", "expires_on": "2028-12-31",
              "distribution_states": ["NG-LA"]},
        headers=headers,
    )  # fmt: skip

    original = (await api.client.post(url, json={"label": "2024 carton"}, headers=headers)).json()
    by_date = await api.client.post(
        url,
        json={"label": "2026 carton", "replaces_design_id": original["id"],
              "switch_date": "2026-01-01"},
        headers=headers,
    )  # fmt: skip
    replaced_again = await api.client.post(
        url,
        json={
            "label": "Another",
            "replaces_design_id": original["id"],
            "switch_date": "2026-02-01",
        },
        headers=headers,
    )
    second = (await api.client.post(url, json={"label": "Sachet line"}, headers=headers)).json()
    by_batch = await api.client.post(
        url,
        json={"label": "Sachet 2026", "replaces_design_id": second["id"],
              "last_old_batch": "OLD-LAST-1"},
        headers=headers,
    )  # fmt: skip
    third = (await api.client.post(url, json={"label": "Bottle"}, headers=headers)).json()
    unknown = await api.client.post(
        url, json={"label": "Bottle 2026", "replaces_design_id": third["id"]}, headers=headers
    )
    both = await api.client.post(
        url,
        json={"label": "X", "replaces_design_id": third["id"], "switch_date": "2026-01-01",
              "last_old_batch": "OLD-LAST-1"},
        headers=headers,
    )  # fmt: skip
    listed = {item["id"]: item for item in await designs(api, headers, product)}

    assert batch.status_code in {200, 201}, batch.text
    assert by_date.status_code == 201, by_date.text
    assert by_date.json()["manufactured_from"] == "2026-01-01"
    assert listed[original["id"]]["manufactured_until"] == "2025-12-31"
    assert replaced_again.status_code == 409
    assert by_batch.json()["manufactured_from"] == "2025-12-16"
    assert listed[second["id"]]["manufactured_until"] == "2025-12-15"
    assert unknown.status_code == 201
    grace = datetime.fromisoformat(listed[third["id"]]["matchable_until"])
    assert grace > datetime.now(UTC) + timedelta(days=35 * 30)  # 36 months
    assert both.status_code == 422
    assert "pack_design.declared" in await api.audit_actions(admin.id)


async def test_only_the_holder_declares_designs(api: Api) -> None:
    _, _, product = await holder(api)
    rival, rival_org = await api.user_with_role(RoleName.MANUFACTURER_ADMIN)

    response = await api.client.post(
        f"/api/v1/products/{product.nafdac_number}/pack-designs",
        json={"label": "Fake design"},
        headers=mfa(api, rival, rival_org),
    )

    assert response.status_code == 403


async def test_uploads_go_to_the_named_design(api: Api) -> None:
    admin, organization, product = await holder(api)
    headers = mfa(api, admin, organization)
    url = f"/api/v1/products/{product.nafdac_number}/pack-designs"
    first = (await api.client.post(url, json={"label": "A"}, headers=headers)).json()
    await api.client.post(url, json={"label": "B"}, headers=headers)

    named = await upload(api, headers, product, design=first["id"], checked=False)
    other = await upload(api, headers, product, checked=False)
    _, _, stranger_product = await holder(api)
    wrong = await api.client.post(
        f"/api/v1/products/{product.nafdac_number}/reference-images",
        files={"image": ("front.jpg", pack_photo(7), "image/jpeg")},
        data={"side": "front", "pack_design_id": str(uuid4())},
        headers=headers,
    )

    assert str((await api.reload(ReferenceImage, named)).pack_design_id) == first["id"]
    latest = await api.reload(ReferenceImage, other)
    with api.sync_sessions() as session:
        label = session.scalar(
            select(PackDesign.label).where(PackDesign.id == latest.pack_design_id)
        )
    assert label == "B"  # default: the latest design
    assert wrong.status_code == 404
    assert stranger_product.id != product.id


# ------------------------------------------------------------------------- shadow re-scores
async def test_rescores_are_listed_for_regulators_most_urgent_first(api: Api) -> None:
    admin, organization, product = await holder(api)
    reviewer, reviewer_org = await regulator(api)
    platform = await api.create_user(global_role=RoleName.PLATFORM_ADMIN)
    image_id = await upload(api, mfa(api, admin, organization), product)
    now = datetime.now(UTC)
    rows = [
        (Verdict.LIKELY_GENUINE, Verdict.LIKELY_GENUINE, 2),
        (Verdict.LIKELY_GENUINE, Verdict.SUSPICIOUS, 0),
        (Verdict.SUSPICIOUS, Verdict.UNREGISTERED, 1),
    ]
    with api.sync_sessions() as session, session.begin():
        for was, would, priority in rows:
            session.add(
                ShadowRescore(
                    scan_id=uuid4(),
                    scan_created_at=now,
                    reference_image_id=image_id,
                    product_id=product.id,
                    status=ShadowStatus.DONE,
                    was_verdict=was,
                    would_be_verdict=would,
                    would_be_risk=0.4,
                    priority=priority,
                )
            )
    url = f"/api/v1/reference-images/{image_id}/rescores"
    regulator_headers = mfa(api, reviewer, reviewer_org)

    first = await api.client.get(f"{url}?limit=2", headers=regulator_headers)
    rest = await api.client.get(
        f"{url}?limit=2&cursor={first.json()['next_cursor']}", headers=regulator_headers
    )
    by_platform = await api.client.get(url, headers=mfa(api, platform))
    by_manufacturer = await api.client.get(url, headers=mfa(api, admin, organization))

    pairs = [
        (item["was_verdict"], item["would_be_verdict"], item["changed"])
        for item in first.json()["items"] + rest.json()["items"]
    ]
    assert pairs == [
        ("LIKELY_GENUINE", "SUSPICIOUS", True),
        ("SUSPICIOUS", "UNREGISTERED", True),
        ("LIKELY_GENUINE", "LIKELY_GENUINE", False),
    ]
    assert first.json()["has_more"] is True
    assert by_platform.status_code == 200
    assert by_manufacturer.status_code == 404


async def test_withdrawal_needs_a_reason(api: Api) -> None:
    admin, organization, product = await holder(api)
    image_id = await upload(api, mfa(api, admin, organization), product, checked=False)

    response = await api.client.post(
        f"/api/v1/reference-images/{image_id}/withdraw",
        json={"reason": ""},
        headers=mfa(api, admin, organization),
    )

    assert response.status_code == 422


async def test_a_shadow_score_reruns_the_pipeline_and_saves_nothing(api: Api) -> None:
    from medlens.core.ids import uuid7
    from medlens.modules.scans.models import Scan
    from tests.integration.test_cases import unregistered_scan

    def verdict_and_risk(scan_id: object) -> tuple[object, object]:
        with api.sync_sessions() as session:
            row = session.scalar(select(Scan).where(Scan.id_window(scan_id)))  # type: ignore[arg-type]
            assert row is not None
            return row.final_verdict, row.risk_score

    scan_id = await unregistered_scan(api, "NG-OY")
    service = api.worker(text="NAFDAC REG NO: Z9-999999")
    before = verdict_and_risk(scan_id)

    score = service.shadow_score(scan_id)
    unknown = service.shadow_score(uuid7())
    with api.sync_sessions() as session, session.begin():
        stored = session.scalar(select(Scan).where(Scan.id_window(scan_id)))
        assert stored is not None
        stored.image_s3_key = "missing/photo.jpg"
    without_photo = service.shadow_score(scan_id)

    assert score is not None
    assert score.verdict is Verdict.UNREGISTERED
    assert unknown is None
    assert without_photo is None
    assert verdict_and_risk(scan_id) == before  # nothing was saved
