"""Pack designs and their reference sets: pure rules shared by the API, the worker and the
verification pipeline (decision log, "Manufacturer reference images through product claims").

* A design's visual matching is on only when its approved reference images meet the minimum
  set: front and back photos, plus an inner pack (blister, bottle or sachet) when the product is
  sold loose. Near-duplicates never reach approval (the worker sends them back for a retake),
  so the counted photos differ in angle or lighting.
* Each design covers a manufacture window. After a redesign the old design matches batches made
  up to the switch (declared as a date or as the last old-design batch) and the new design those
  made after it. Without a declared switch the old design stays matchable for a grace period.
* A scan is compared with the designs its manufacture date allows (all, when it is unknown); a
  pack that looks like one design while its batch belongs to another is a design/batch mismatch.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from uuid import UUID

from medlens.modules.products.models import INNER_PACK_SIDES, ImageSide


@dataclass(frozen=True, slots=True)
class ReferenceMinimums:
    front: int = 3
    back: int = 2
    inner: int = 1  # designs sold loose only


@dataclass(frozen=True, slots=True)
class DesignWindow:
    design_id: UUID
    manufactured_from: date | None = None
    manufactured_until: date | None = None
    matchable_until: datetime | None = None  # set when the switch date is unknown


def missing_photos(
    approved_sides: Iterable[ImageSide], *, sold_loose: bool, minimums: ReferenceMinimums
) -> dict[str, int]:
    """How many approved photos each part of the minimum set still lacks (empty: complete)."""
    sides = list(approved_sides)
    have = {
        "front": sum(side is ImageSide.FRONT for side in sides),
        "back": sum(side is ImageSide.BACK for side in sides),
        "inner": sum(side in INNER_PACK_SIDES for side in sides),
    }
    need = {
        "front": minimums.front,
        "back": minimums.back,
        "inner": minimums.inner if sold_loose else 0,
    }
    return {part: need[part] - have[part] for part in need if have[part] < need[part]}


def meets_minimum(
    approved_sides: Iterable[ImageSide], *, sold_loose: bool, minimums: ReferenceMinimums
) -> bool:
    return not missing_photos(approved_sides, sold_loose=sold_loose, minimums=minimums)


def _in_window(window: DesignWindow, made: date) -> bool:
    if window.manufactured_from is not None and made < window.manufactured_from:
        return False
    return window.manufactured_until is None or made <= window.manufactured_until


def eligible(window: DesignWindow, *, manufactured_on: date | None, at: datetime) -> bool:
    """May a pack made on ``manufactured_on`` (unknown: None), scanned at ``at``, be compared
    with this design?"""
    if window.matchable_until is not None and at > window.matchable_until:
        return False
    return manufactured_on is None or _in_window(window, manufactured_on)


def expected_design(windows: Iterable[DesignWindow], manufactured_on: date | None) -> UUID | None:
    """The one design a pack made on ``manufactured_on`` should show, when the declared windows
    say so unambiguously (None otherwise: unknown date, unknown switch, overlap)."""
    known = list(windows)
    if manufactured_on is None or any(window.matchable_until is not None for window in known):
        return None  # an undeclared switch leaves both designs' windows unknown
    candidates = [window for window in known if _in_window(window, manufactured_on)]
    return candidates[0].design_id if len(candidates) == 1 else None
