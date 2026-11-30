"""Calibrating the visual check: similarity scores of labelled photos, and threshold advice.

Input, a folder of photos sorted by label (the owner's own photos; nothing is downloaded or
generated here)::

    DIR/genuine/   packs known to be genuine
    DIR/fake/      packs known to be counterfeit
    DIR/proxy/     stand-ins for fakes (e.g. lookalike packs of other products)
    DIR/reference/ optional: the "approved reference images" to compare with

or the same layout once per product (``DIR/<product>/genuine/`` ...). Each photo is scored as the
visual check scores a scan: the best cosine similarity between its embedding and the product's
references, both cropped the same way (pack_crop.py). Without a reference/ folder, each genuine
photo is compared with the product's other genuine photos (leave one out), and fake and proxy
photos with all of them.

The report gives, per class, the score distribution (min, median, max, histogram); the false
accepts (fake or proxy photos scoring at or above the match threshold) and false rejects
(genuine photos below it, and at or below the mismatch threshold) at the production thresholds;
a sweep over thresholds; and recommended thresholds that favour false rejects over false
accepts. It changes no setting: the owner reviews the report first.
"""

import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

CLASSES = ("genuine", "fake", "proxy")
NON_GENUINE = ("fake", "proxy")
REFERENCE = "reference"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
# The production thresholds (verification/pipeline.py PipelineConfig): reported against, never
# changed here.
CURRENT_MATCH = 0.85
CURRENT_MISMATCH = 0.60
SWEEP = tuple(round(0.40 + step * 0.01, 2) for step in range(60))  # 0.40 .. 0.99
HISTOGRAM_BIN = 0.05
SMALL_SAMPLE = 30

# embed(photo bytes) -> (vector, pack detected?)
Embed = Callable[[bytes], tuple[list[float], bool]]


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
    score: float
    pack_detected: bool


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
            f"{root}: folder not found. Pass the folder holding genuine/, fake/ "
            "and proxy/ (or one such folder per product)."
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


def score(products: Iterable[ProductPhotos], embed: Embed) -> list[Sample]:
    """Every photo's best similarity to its product's references (leave one out without a
    reference folder)."""
    samples: list[Sample] = []
    vector = _Vectors(embed)
    for product in products:
        references = product.references or product.photos["genuine"]
        for label in CLASSES:
            for path in product.photos[label]:
                embedding, detected = vector(path)
                others = [ref for ref in references if ref != path]
                best = max(_cosine(embedding, vector(ref)[0]) for ref in others)
                samples.append(Sample(product.name, label, path, round(best, 4), detected))
    return samples


# ------------------------------------------------------------------------- statistics
def _rate(scores: list[float], predicate: Callable[[float], bool]) -> float | None:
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
    genuine: list[float], non_genuine: list[float], match: float, mismatch: float
) -> dict[str, float | None]:
    """Accept: a score at or above ``match`` (the visual check calls it the same pack)."""
    return {
        "false_accept_rate": _rate(non_genuine, lambda value: value >= match),
        "false_reject_rate": _rate(genuine, lambda value: value < match),
        "genuine_full_mismatch_rate": _rate(genuine, lambda value: value <= mismatch),
        "non_genuine_full_mismatch_rate": _rate(non_genuine, lambda value: value <= mismatch),
    }


def recommend(
    genuine: list[float],
    non_genuine: list[float],
    *,
    max_false_accept: float = 0.0,
    max_genuine_full_mismatch: float = 0.05,
) -> dict[str, object]:
    """Thresholds that favour false rejects over false accepts: the match threshold is the
    lowest at which at most ``max_false_accept`` of fake and proxy photos are accepted (just
    above the best-scoring one, by default); the mismatch threshold is the highest below it at
    which at most ``max_genuine_full_mismatch`` of genuine photos take the full penalty."""
    ranked = sorted(non_genuine, reverse=True)
    allowed = math.floor(max_false_accept * len(ranked))
    floor = ranked[allowed] if allowed < len(ranked) else 0.0
    match = round(min(1.0, math.floor(floor * 100) / 100 + 0.01), 2)

    def full_penalty_share(threshold: float) -> float:
        return sum(value <= threshold for value in genuine) / len(genuine) if genuine else 0.0

    candidates = [
        value
        for value in SWEEP
        if value <= match and full_penalty_share(value) <= max_genuine_full_mismatch
    ]
    mismatch = max(candidates) if candidates else min(SWEEP)
    if mismatch >= match:
        mismatch = round(match - 0.01, 2)
    return {
        "match": round(match, 2),
        "mismatch": round(mismatch, 2),
        "policy": (
            f"match: lowest threshold accepting at most {max_false_accept:.0%} of fake and proxy "
            f"photos; mismatch: highest threshold below it giving at most "
            f"{max_genuine_full_mismatch:.0%} of genuine photos the full penalty"
        ),
        **rates(genuine, non_genuine, match, mismatch),
    }


def summarize(samples: list[Sample]) -> dict[str, object]:
    by_label = {label: [s.score for s in samples if s.label == label] for label in CLASSES}
    genuine = by_label["genuine"]
    non_genuine = [s.score for s in samples if s.label in NON_GENUINE]
    small = [label for label, scores in by_label.items() if len(scores) < SMALL_SAMPLE]
    return {
        "samples": len(samples),
        "products": sorted({s.product for s in samples}),
        "pack_not_detected": sum(not s.pack_detected for s in samples),
        "distributions": {label: _distribution(scores) for label, scores in by_label.items()},
        "current_thresholds": {
            "match": CURRENT_MATCH,
            "mismatch": CURRENT_MISMATCH,
            **rates(genuine, non_genuine, CURRENT_MATCH, CURRENT_MISMATCH),
            "false_accept_rate_by_class": {
                label: _rate(by_label[label], lambda value: value >= CURRENT_MATCH)
                for label in NON_GENUINE
            },
        },
        "sweep": [
            {"threshold": value, **rates(genuine, non_genuine, value, value)}
            for value in SWEEP
        ],
        "recommended": recommend(genuine, non_genuine),
        "warnings": (
            [f"fewer than {SMALL_SAMPLE} photos in: {', '.join(small)}; treat the advice as "
             "provisional"]
            if small
            else []
        ),
    }  # fmt: skip


def render(summary: dict[str, object], samples: list[Sample]) -> str:
    """The report as Markdown."""
    current = cast(dict[str, Any], summary["current_thresholds"])
    recommended = cast(dict[str, Any], summary["recommended"])
    products = cast(list[str], summary["products"])
    warnings = cast(list[str], summary["warnings"])
    lines = [
        "# Visual check calibration",
        "",
        f"Photos: {summary['samples']} ({', '.join(products)}); pack not detected "
        f"(scored on the full photo): {summary['pack_not_detected']}.",
        "Production thresholds are unchanged by this report.",
        "",
        "## Score distributions",
        "",
        "| class | n | min | median | max |",
        "|---|---|---|---|---|",
    ]
    distributions = cast(dict[str, Any], summary["distributions"])
    for label in CLASSES:
        row = distributions[label]
        lines.append(f"| {label} | {row['n']} | {row['min']} | {row['median']} | {row['max']} |")
    for label in CLASSES:
        lines += ["", f"Histogram, {label}:", "```"]
        for bucket in distributions[label]["histogram"]:
            lines.append(
                f"{bucket['from']:.2f}-{bucket['to']:.2f} {'#' * bucket['count']} {bucket['count']}"
            )
        lines.append("```")
    lines += [
        "",
        f"## At the production thresholds (match {CURRENT_MATCH}, mismatch {CURRENT_MISMATCH})",
        "",
        f"- False accepts (fake or proxy at or above match): {current['false_accept_rate']}"
        f" (by class: {current['false_accept_rate_by_class']})",
        f"- False rejects (genuine below match): {current['false_reject_rate']}",
        f"- Genuine given the full penalty (at or below mismatch): "
        f"{current['genuine_full_mismatch_rate']}",
        "",
        "## Threshold sweep",
        "",
        "| threshold | false accepts | false rejects |",
        "|---|---|---|",
    ]
    sweep = cast(list[dict[str, Any]], summary["sweep"])
    lines += [
        f"| {row['threshold']:.2f} | {row['false_accept_rate']} | {row['false_reject_rate']} |"
        for row in sweep
        if round(row["threshold"] * 100) % 5 == 0
    ]
    lines += [
        "",
        "## Recommendation",
        "",
        f"- match: **{recommended['match']}**, mismatch: **{recommended['mismatch']}**",
        f"- Policy: {recommended['policy']}.",
        f"- With them: false accepts {recommended['false_accept_rate']}, false rejects "
        f"{recommended['false_reject_rate']}, genuine with the full penalty "
        f"{recommended['genuine_full_mismatch_rate']}.",
        *(f"- Warning: {warning}" for warning in warnings),
        "",
        "## Photos",
        "",
        "| product | class | score | pack detected | file |",
        "|---|---|---|---|---|",
        *(
            f"| {s.product} | {s.label} | {s.score} | {'yes' if s.pack_detected else 'no'} "
            f"| {s.path.name} |"
            for s in sorted(samples, key=lambda s: (s.label, s.score))
        ),
    ]
    return "\n".join(lines) + "\n"
