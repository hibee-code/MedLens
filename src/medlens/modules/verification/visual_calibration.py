"""Calibrating the visual check: similarity scores of labelled photos, and threshold advice.

Input, a folder of photos sorted by label (the owner's own photos; nothing is downloaded or
generated here)::

    DIR/genuine/   packs known to be genuine
    DIR/fake/      real counterfeits: lab-confirmed ones from review cases when they exist
    DIR/proxy/     wrong-product lookalikes (not real counterfeits): reported on their own,
                   never used to set thresholds
    DIR/reference/ optional: the "approved reference images" to compare with

or the same layout once per product (``DIR/<product>/genuine/`` ...). Each photo is scored as the
visual check scores a scan: the best cosine similarity between its embedding and the product's
references, both cropped the same way (pack_crop.py). Without a reference/ folder, each genuine
photo is compared with the product's other genuine photos (leave one out), and the others with
all of them. Photos the quality gate would send back for a retake (INCONCLUSIVE) are left out of
the statistics and listed: unclear photos are the gate's business, not the visual check's.

The report gives, per class, the score distribution (min, median, max, histogram); at the
production thresholds, the counterfeit false-accept rate (fake photos at or above the match
threshold), the false-reject rate (genuine photos below it) and the share of genuine photos given
the full penalty (at or below the mismatch threshold), with lookalikes reported separately; a
sweep; and recommended thresholds that favour false rejects over false accepts. Every threshold
is provisional until calibrated on real photos. It changes no setting.
"""

import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from medlens.core.config import VISUAL_MIN_GAP

CLASSES = ("genuine", "fake", "proxy")
LOOKALIKES = "wrong-product lookalikes (not real counterfeits)"
REFERENCE = "reference"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
# The production thresholds (settings MEDLENS_VERIFICATION__VISUAL_*_THRESHOLD defaults):
# reported against, never changed here.
CURRENT_MATCH = 0.85
CURRENT_MISMATCH = 0.60
# Owner's bound (2026-11-30: 1-2%, the agent chose 2%): at most this share of genuine photos may
# get the full visual penalty at the recommended mismatch threshold.
MAX_GENUINE_FULL_PENALTY = 0.02
SWEEP = tuple(round(0.40 + step * 0.01, 2) for step in range(60))  # 0.40 .. 0.99
HISTOGRAM_BIN = 0.05
SMALL_SAMPLE = 30

# embed(photo bytes) -> (vector, pack detected?); quality(photo bytes) -> retake reasons
Embed = Callable[[bytes], tuple[list[float], bool]]
Quality = Callable[[bytes], tuple[str, ...]]


class CalibrationError(Exception):
    """The folder cannot be calibrated as it is; the message says what to fix."""


@dataclass(frozen=True, slots=True)
class ProductPhotos:
    name: str
    photos: dict[str, list[Path]]  # class -> photos
    references: list[Path] = field(default_factory=list)  # empty: leave one genuine out


@dataclass(frozen=True, slots=True)
class Sample:
    product: str
    label: str
    path: Path
    score: float | None  # None: the quality gate would ask for a retake
    pack_detected: bool
    retake: tuple[str, ...] = ()


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def _product(name: str, folder: Path) -> ProductPhotos:
    return ProductPhotos(
        name=name,
        photos={label: _images(folder / label) for label in CLASSES},
        references=_images(folder / REFERENCE),
    )


def discover(root: Path) -> list[ProductPhotos]:
    """The products and their labelled photos under ``root``, or a CalibrationError."""
    if not root.is_dir():
        raise CalibrationError(
            f"{root}: folder not found. Pass the folder holding genuine/, fake/ and proxy/ (or "
            "one such folder per product)."
        )
    labelled = {*CLASSES, REFERENCE}
    if any((root / name).is_dir() for name in labelled):
        products = [_product(root.name, root)]
    else:
        products = [
            _product(child.name, child)
            for child in sorted(root.iterdir())
            if child.is_dir() and any((child / name).is_dir() for name in labelled)
        ]
    if not products:
        raise CalibrationError(f"{root}: no genuine/, fake/ or proxy/ folder found.")
    for label in CLASSES:
        if not any(product.photos[label] for product in products):
            raise CalibrationError(
                f"{root}: the {label} class is empty: add photos to {label}/ "
                f"({', '.join(sorted(IMAGE_SUFFIXES))})."
            )
    for product in products:
        if not product.references and len(product.photos["genuine"]) < 2:
            raise CalibrationError(
                f"{product.name}: add a reference/ folder or at least two genuine photos (each "
                "genuine photo is compared with the others)."
            )
    return products


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


class _Vectors:
    """Each photo embedded once."""

    def __init__(self, embed: Embed) -> None:
        self._embed = embed
        self._cache: dict[Path, tuple[list[float], bool]] = {}

    def __call__(self, path: Path) -> tuple[list[float], bool]:
        if path not in self._cache:
            self._cache[path] = self._embed(path.read_bytes())
        return self._cache[path]


def score(
    products: Iterable[ProductPhotos], embed: Embed, quality: Quality | None = None
) -> list[Sample]:
    """Every photo's best similarity to its product's references (leave one out without a
    reference folder); photos the quality gate rejects are kept but not scored."""
    samples: list[Sample] = []
    vector = _Vectors(embed)
    for product in products:
        references = product.references or product.photos["genuine"]
        for label in CLASSES:
            for path in product.photos[label]:
                retake = quality(path.read_bytes()) if quality is not None else ()
                if retake:
                    samples.append(Sample(product.name, label, path, None, False, retake))
                    continue
                embedding, detected = vector(path)
                others = [ref for ref in references if ref != path]
                best = max(_cosine(embedding, vector(ref)[0]) for ref in others)
                samples.append(Sample(product.name, label, path, round(best, 4), detected))
    return samples


# ------------------------------------------------------------------------- statistics
def _share(scores: list[float], predicate: Callable[[float], bool]) -> float | None:
    return round(sum(map(predicate, scores)) / len(scores), 4) if scores else None


def _histogram(scores: list[float]) -> list[dict[str, object]]:
    bins = round(1 / HISTOGRAM_BIN)
    counts = [0] * bins
    for value in scores:
        counts[min(bins - 1, max(0, math.floor(value / HISTOGRAM_BIN)))] += 1
    return [
        {"from": round(index * HISTOGRAM_BIN, 2), "to": round((index + 1) * HISTOGRAM_BIN, 2),
         "count": count}
        for index, count in enumerate(counts)
        if count
    ]  # fmt: skip


def _distribution(scores: list[float]) -> dict[str, object]:
    return {
        "n": len(scores),
        "min": min(scores) if scores else None,
        "median": round(statistics.median(scores), 4) if scores else None,
        "max": max(scores) if scores else None,
        "histogram": _histogram(scores),
    }


def rates(
    genuine: list[float],
    fake: list[float],
    lookalikes: list[float],
    match: float,
    mismatch: float,
) -> dict[str, float | None]:
    """Accept: a score at or above ``match`` (the visual check calls it the same pack).
    Lookalikes are reported on their own, never in the counterfeit rate."""
    return {
        "counterfeit_false_accept_rate": _share(fake, lambda value: value >= match),
        "false_reject_rate": _share(genuine, lambda value: value < match),
        "genuine_full_penalty_rate": _share(genuine, lambda value: value <= mismatch),
        "counterfeit_full_penalty_rate": _share(fake, lambda value: value <= mismatch),
        "lookalike_accept_rate": _share(lookalikes, lambda value: value >= match),
    }


def recommend(
    genuine: list[float],
    fake: list[float],
    lookalikes: list[float] | None = None,
    *,
    max_false_accept: float = 0.0,
    max_genuine_full_penalty: float = MAX_GENUINE_FULL_PENALTY,
) -> dict[str, object]:
    """Thresholds that favour false rejects over false accepts, set from genuine and fake
    photos only (lookalikes never set them): the match threshold is the lowest accepting at most
    ``max_false_accept`` of the fakes (just above the best-scoring fake, by default); the
    mismatch threshold is the highest at least VISUAL_MIN_GAP below it at which at most
    ``max_genuine_full_penalty`` of genuine photos get the full penalty."""
    ranked = sorted(fake, reverse=True)
    allowed = math.floor(max_false_accept * len(ranked))
    floor = ranked[allowed] if allowed < len(ranked) else 0.0
    match = round(min(1.0, math.floor(floor * 100) / 100 + 0.01), 2)
    match = max(match, round(min(SWEEP) + VISUAL_MIN_GAP, 2))
    ceiling = round(match - VISUAL_MIN_GAP, 2)

    def full_penalty_share(threshold: float) -> float:
        return sum(value <= threshold for value in genuine) / len(genuine) if genuine else 0.0

    candidates = [
        value
        for value in SWEEP
        if value <= ceiling and full_penalty_share(value) <= max_genuine_full_penalty
    ]
    notes: list[str] = []
    if candidates:
        mismatch = max(candidates)
    else:
        mismatch = min(SWEEP)
        notes.append(
            f"even at {mismatch} more than {max_genuine_full_penalty:.0%} of genuine photos "
            "get the full penalty: the visual check cannot separate these packs yet"
        )
    return {
        "match": match,
        "mismatch": round(mismatch, 2),
        "provisional": True,
        "policy": (
            f"match: lowest threshold accepting at most {max_false_accept:.0%} of the fakes; "
            f"mismatch: highest threshold at least {VISUAL_MIN_GAP} below it giving at most "
            f"{max_genuine_full_penalty:.0%} of genuine photos the full penalty; lookalikes "
            "never set thresholds"
        ),
        "notes": notes,
        **rates(genuine, fake, lookalikes or [], match, mismatch),
    }


def summarize(samples: list[Sample]) -> dict[str, object]:
    scored = [s for s in samples if s.score is not None]
    by_label = {
        label: [cast(float, s.score) for s in scored if s.label == label] for label in CLASSES
    }
    genuine, fake, lookalikes = by_label["genuine"], by_label["fake"], by_label["proxy"]
    small = [label for label, scores in by_label.items() if len(scores) < SMALL_SAMPLE]
    warnings = [
        "every threshold is provisional until calibrated on real photos",
        *([f"fewer than {SMALL_SAMPLE} scored photos in: {', '.join(small)}"] if small else []),
    ]
    if not genuine or not fake:
        warnings.append("no scored genuine or fake photos: no recommendation is possible")
    return {
        "samples": len(samples),
        "products": sorted({s.product for s in samples}),
        "pack_not_detected": sum(not s.pack_detected for s in scored),
        "retake": {
            label: sum(1 for s in samples if s.label == label and s.retake) for label in CLASSES
        },
        "distributions": {label: _distribution(scores) for label, scores in by_label.items()},
        "current_thresholds": {
            "match": CURRENT_MATCH,
            "mismatch": CURRENT_MISMATCH,
            **rates(genuine, fake, lookalikes, CURRENT_MATCH, CURRENT_MISMATCH),
        },
        "sweep": [
            {"threshold": value, **rates(genuine, fake, lookalikes, value, value)}
            for value in SWEEP
        ],
        "recommended": recommend(genuine, fake, lookalikes) if genuine and fake else None,
        "warnings": warnings,
    }


def render(summary: dict[str, object], samples: list[Sample]) -> str:
    """The report as Markdown."""
    current = cast(dict[str, Any], summary["current_thresholds"])
    recommended = cast(dict[str, Any] | None, summary["recommended"])
    distributions = cast(dict[str, Any], summary["distributions"])
    sweep = cast(list[dict[str, Any]], summary["sweep"])
    retake = cast(dict[str, int], summary["retake"])
    names = {"genuine": "genuine", "fake": "fake (counterfeits)", "proxy": f"proxy: {LOOKALIKES}"}
    lines = [
        "# Visual check calibration",
        "",
        f"Photos: {summary['samples']} ({', '.join(cast(list[str], summary['products']))}); "
        f"pack not detected (scored on the full photo): {summary['pack_not_detected']}; "
        f"left out for a retake (quality gate): {sum(retake.values())}.",
        "",
        "**All thresholds are provisional** until calibrated on real photos. This report "
        "changes no setting. fake/ should hold real counterfeits, lab-confirmed ones from review "
        f"cases when they exist; proxy/ holds {LOOKALIKES}, reported on their own and never "
        "used to set thresholds.",
        "",
        "## Score distributions",
        "",
        "| class | scored | retake | min | median | max |",
        "|---|---|---|---|---|---|",
    ]
    for label in CLASSES:
        row = distributions[label]
        lines.append(
            f"| {names[label]} | {row['n']} | {retake[label]} | {row['min']} | {row['median']} "
            f"| {row['max']} |"
        )
    for label in CLASSES:
        lines += ["", f"Histogram, {names[label]}:", "```"]
        for bucket in distributions[label]["histogram"]:
            lines.append(
                f"{bucket['from']:.2f}-{bucket['to']:.2f} {'#' * bucket['count']} {bucket['count']}"
            )
        lines.append("```")
    lines += [
        "",
        f"## At the production thresholds (match {CURRENT_MATCH}, mismatch {CURRENT_MISMATCH}; "
        "provisional)",
        "",
        f"- Counterfeit false accepts (fake at or above match): "
        f"{current['counterfeit_false_accept_rate']}",
        f"- False rejects (genuine below match): {current['false_reject_rate']}",
        f"- Genuine given the full penalty (at or below mismatch): "
        f"{current['genuine_full_penalty_rate']}",
        f"- Lookalikes accepted (separate, not counterfeits): {current['lookalike_accept_rate']}",
        "",
        "## Threshold sweep",
        "",
        "| threshold | counterfeit false accepts | false rejects | lookalikes accepted |",
        "|---|---|---|---|",
        *(
            f"| {row['threshold']:.2f} | {row['counterfeit_false_accept_rate']} "
            f"| {row['false_reject_rate']} | {row['lookalike_accept_rate']} |"
            for row in sweep
            if round(row["threshold"] * 100) % 5 == 0
        ),
        "",
        "## Recommendation (provisional)",
        "",
    ]
    if recommended is None:
        lines.append("- None: no scored genuine or fake photos.")
    else:
        lines += [
            f"- match: **{recommended['match']}**, mismatch: **{recommended['mismatch']}** "
            "(between them: a partial penalty, scaling linearly, and lower confidence)",
            f"- Policy: {recommended['policy']}.",
            f"- With them: counterfeit false accepts {recommended['counterfeit_false_accept_rate']}"
            f", false rejects {recommended['false_reject_rate']}, genuine with the full penalty "
            f"{recommended['genuine_full_penalty_rate']} (bound {MAX_GENUINE_FULL_PENALTY:.0%}), "
            f"lookalikes accepted {recommended['lookalike_accept_rate']}.",
            *(f"- Note: {note}" for note in cast(list[str], recommended["notes"])),
        ]
    lines += [
        *(f"- Warning: {warning}" for warning in cast(list[str], summary["warnings"])),
        "",
        "## Photos",
        "",
        "| product | class | score | pack detected | retake | file |",
        "|---|---|---|---|---|---|",
        *(
            f"| {s.product} | {s.label} | {s.score if s.score is not None else '-'} "
            f"| {'yes' if s.pack_detected else 'no'} | {', '.join(s.retake) or '-'} "
            f"| {s.path.name} |"
            for s in sorted(samples, key=lambda s: (s.label, s.score or -1.0))
        ),
    ]
    return "\n".join(lines) + "\n"
