"""Pack designs and their reference sets (products/pack_designs.py): the minimum set, which
designs a pack may be compared with, and the design its batch should show."""

from datetime import UTC, date, datetime
from uuid import uuid4

from medlens.modules.products.models import ImageSide
from medlens.modules.products.pack_designs import (
    DesignWindow,
    ReferenceMinimums,
    eligible,
    expected_design,
    meets_minimum,
    missing_photos,
)
from medlens.modules.products.references import add_months

F, B, BL, BO, SA, SI = (
    ImageSide.FRONT,
    ImageSide.BACK,
    ImageSide.BLISTER,
    ImageSide.BOTTLE,
    ImageSide.SACHET,
    ImageSide.SIDE,
)
DEFAULT = ReferenceMinimums()
NOW = datetime(2026, 11, 30, tzinfo=UTC)


def test_the_minimum_set_is_three_front_two_back_and_an_inner_pack_when_sold_loose() -> None:
    complete = [F, F, F, B, B, BL]

    assert meets_minimum(complete, sold_loose=True, minimums=DEFAULT)
    assert not meets_minimum([F, F, F, B, B], sold_loose=True, minimums=DEFAULT)
    assert meets_minimum([F, F, F, B, B], sold_loose=False, minimums=DEFAULT)
    assert missing_photos([F, B, SI], sold_loose=True, minimums=DEFAULT) == {
        "front": 2,
        "back": 1,
        "inner": 1,
    }
    # Any inner pack counts: blister, bottle or sachet; a side panel does not.
    for inner in (BL, BO, SA):
        assert meets_minimum([F, F, F, B, B, inner], sold_loose=True, minimums=DEFAULT)
    assert not meets_minimum([F, F, F, B, B, SI], sold_loose=True, minimums=DEFAULT)


def test_the_minimum_set_is_configurable() -> None:
    stricter = ReferenceMinimums(front=4, back=3, inner=2)

    assert not meets_minimum([F, F, F, B, B, BL], sold_loose=True, minimums=stricter)
    assert missing_photos([F, F, F, F, B, B, B, BL], sold_loose=True, minimums=stricter) == {
        "inner": 1
    }


def test_a_declared_switch_splits_the_batches_between_the_designs() -> None:
    old = DesignWindow(uuid4(), manufactured_until=date(2025, 12, 31))
    new = DesignWindow(uuid4(), manufactured_from=date(2026, 1, 1))

    assert eligible(old, manufactured_on=date(2025, 6, 1), at=NOW)
    assert not eligible(old, manufactured_on=date(2026, 2, 1), at=NOW)
    assert eligible(new, manufactured_on=date(2026, 2, 1), at=NOW)
    assert not eligible(new, manufactured_on=date(2025, 6, 1), at=NOW)
    # Unknown manufacture date: both designs are candidates.
    assert eligible(old, manufactured_on=None, at=NOW)
    assert eligible(new, manufactured_on=None, at=NOW)
    assert expected_design([old, new], date(2025, 6, 1)) == old.design_id
    assert expected_design([old, new], date(2026, 2, 1)) == new.design_id
    assert expected_design([old, new], None) is None


def test_an_unknown_switch_keeps_the_old_design_for_the_grace_period() -> None:
    old = DesignWindow(uuid4(), matchable_until=add_months(NOW, 36))
    new = DesignWindow(uuid4())

    assert eligible(old, manufactured_on=date(2026, 6, 1), at=NOW)
    assert not eligible(old, manufactured_on=None, at=add_months(NOW, 37))
    # Without a declared switch, which design a batch should show is unknown.
    assert expected_design([old, new], date(2026, 6, 1)) is None
    # A single design with no redesign covers every batch.
    assert expected_design([new], date(2026, 6, 1)) == new.design_id


def test_months_are_added_to_the_calendar() -> None:
    assert add_months(datetime(2026, 1, 31, tzinfo=UTC), 1) == datetime(2026, 2, 28, tzinfo=UTC)
    assert add_months(datetime(2026, 11, 30, tzinfo=UTC), 36) == datetime(2029, 11, 30, tzinfo=UTC)
