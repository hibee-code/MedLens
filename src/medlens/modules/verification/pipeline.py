"""The verification pipeline: a pack photo in, a scored verdict out.

Pure orchestration over ports and the ``Catalog``; loading the scan and saving the result is the
caller's job (``verification/service.py``, run by the worker). Stages, each timed:

    quality   ImageAnalysisPort: size, blur, brightness, perceptual hash. A photo that fails the
              gate ends the pipeline: INCONCLUSIVE with reason codes, so the client can retake.
    barcode   BarcodePort, then GS1 parsing (GTIN, batch, expiry).
    ocr       OcrEngine, when required fields are still missing or unsure.
    llm       LLMPort, only if fields are still missing or unsure and AI is switched on. Its
              output is untrusted: it must validate against ``LlmFields`` and every value passes
              the same normalisers as user input. The LLM never decides the verdict.
    match     exact NAFDAC number, then close numbers (OCR errors), then names on the pack.
    batch     declared batch, pack expiry, expiry mismatch, spread across states, distribution.
    alerts    published NAFDAC alerts and recalls naming the product or its batch.
    visual    embedding against the product's approved reference images.
    score     RiskScorer.

A stage that fails is recorded and its signals become unavailable, which lowers confidence; it
never fails the scan.
"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal
from uuid import UUID

import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medlens.core.identifiers import (
    normalize_batch_number,
    normalize_gtin,
    normalize_nafdac_number,
    sanitize_text,
)
from medlens.modules.products.models import RegistrationStatus
from medlens.modules.products.pack_designs import eligible, expected_design
from medlens.modules.verification.catalog import (
    AlertFacts,
    BatchFacts,
    Catalog,
    GtinOwner,
    ProductFacts,
    ReferenceMatch,
)
from medlens.modules.verification.codes import ReasonCode
from medlens.modules.verification.extraction import (
    ExtractedField,
    Extraction,
    FieldSource,
    brand_presence,
    from_gs1,
    from_ocr,
    name_presence,
    parse_expiry,
)
from medlens.modules.verification.pack_crop import visual_embedding, visual_model_version
from medlens.modules.verification.pack_details import details_from_readings, read_pack_details
from medlens.modules.verification.register_check import (
    RegisterCheck,
    barcode_signals,
    check_register,
    register_signals,
)
from medlens.modules.verification.scoring import (
    ALL_WEIGHTS,
    BARCODE_WEIGHTS,
    REGISTER_WEIGHTS,
    UNAVAILABLE,
    VISUAL_WEIGHTS,
    WEIGHTS,
    RiskScorer,
    Score,
    ScoreInput,
    Signal,
    SignalName,
)
from medlens.ports.barcode import BarcodePort
from medlens.ports.embedding import EmbeddingPort
from medlens.ports.image_analysis import ImageAnalysisPort, ImageAssessment
from medlens.ports.llm import LLMPort, LLMUnavailableError
from medlens.ports.ocr import OcrEngine

StageName = Literal[
    "quality",
    "barcode",
    "ocr",
    "llm",
    "match",
    "pack_details",
    "batch",
    "alerts",
    "visual",
    "barcode_owner",
    "score",
]
MatchMethod = Literal["nafdac_number", "similar_number", "name"]

log = structlog.stdlib.get_logger(__name__)

_REGISTRATION_RISK = {
    RegistrationStatus.ACTIVE: 0.0,
    RegistrationStatus.EXPIRED: 0.5,
    RegistrationStatus.SUSPENDED: 1.0,
    RegistrationStatus.REVOKED: 1.0,
}
CLAIMED_CONFIDENCE = 0.5  # a number typed by the person scanning
LLM_MAX_CONFIDENCE = 0.8  # never trusted as much as a barcode or a clear OCR read


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    min_field_confidence: float = 0.6
    # Quality gate
    min_side_pixels: int = 480
    blur_threshold: float = 60.0
    dark_threshold: float = 40.0
    bright_threshold: float = 235.0
    # Matching
    similar_number_threshold: float = 0.6
    name_match_threshold: float = 0.8
    # A legible NAFDAC number in no registration is set against the brand named on the pack
    # only when the brand matches this closely (strict: a loose match leaves it UNREGISTERED).
    brand_match_threshold: float = 0.9
    # Batch spread: more distinct states than this within the window is suspicious.
    spread_window_days: int = 30
    spread_state_limit: int = 3
    # Visual match: cosine similarity at or above `visual_match` is a match, at or below
    # `visual_mismatch` a full mismatch, linear in between (provisional, uncalibrated: the
    # settings MEDLENS_VERIFICATION__VISUAL_*_THRESHOLD).
    visual_match: float = 0.85
    visual_mismatch: float = 0.60
    llm_enabled: bool = False
    # Read the register fields printed on the pack (OCR runs even when the barcode sufficed).
    read_register_fields: bool = True
    # Score the register check's mismatches (weights await owner review). The check itself is
    # always recorded for regulators.
    register_check_scoring: bool = False
    # Score a cloned barcode (the GTIN belongs to another registered product); weight awaits
    # owner review. Recorded in the register check either way.
    barcode_check_scoring: bool = False
    # Crop the pack before embedding the scan photo (as the references are).
    pack_crop: bool = True
    # Let the visual check change the score; off, it is computed and recorded only.
    visual_check_scoring: bool = False
    # Stages that would start later than this are skipped, so every scan finishes.
    deadline_seconds: float = 20.0


@dataclass(frozen=True, slots=True)
class ScanInput:
    scan_id: UUID
    image: bytes
    received_at: datetime
    claimed_nafdac_number: str | None = None
    state: str | None = None  # ISO 3166-2:NG code


@dataclass(frozen=True, slots=True)
class StageResult:
    stage: StageName
    outcome: Literal["ok", "skipped", "failed"]
    duration_ms: float
    error: str | None = None  # exception type only: messages may echo untrusted data

    def as_json(self) -> dict[str, object]:
        result: dict[str, object] = {
            "stage": self.stage,
            "outcome": self.outcome,
            "ms": round(self.duration_ms, 1),
        }
        if self.error:
            result["error"] = self.error
        return result


@dataclass(frozen=True, slots=True)
class Match:
    product: ProductFacts
    method: MatchMethod
    score: float  # how sure the identification is, 0..1
    number_name_conflict: bool = False  # the number read is another registered product's
    # The number read is in no registration, while the pack names this product (brand match of
    # at least brand_match_threshold): a made-up or altered number on a branded pack.
    unregistered_number: bool = False


@dataclass(slots=True)
class PipelineResult:
    score: Score
    extraction: Extraction = field(default_factory=Extraction)
    assessment: ImageAssessment | None = None
    match: Match | None = None
    batch: BatchFacts | None = None
    signals: dict[SignalName, Signal] = field(default_factory=dict)
    stages: list[StageResult] = field(default_factory=list)
    register_check: RegisterCheck | None = None
    # The visual check's similarity and cropping, recorded whether or not it was scored.
    visual_check: dict[str, object] | None = None

    @property
    def llm_used(self) -> bool:
        """A model call was made for this scan (skipped stages made none)."""
        return any(stage.stage == "llm" and stage.outcome != "skipped" for stage in self.stages)

    def signals_json(self) -> dict[str, object]:
        """For ``scans.signals``: the full signal vector, match and stage trace, so the scan can
        be audited and re-scored later."""
        return {
            "signals": {
                name.value: {
                    "value": signal.value,
                    "weight": ALL_WEIGHTS[name],
                    **signal.detail,
                }
                for name, signal in self.signals.items()
            },
            "register_check": self.register_check.as_json() if self.register_check else None,
            "visual_check": self.visual_check,
            "match": (
                {
                    "method": self.match.method,
                    "score": round(self.match.score, 3),
                    "number_name_conflict": self.match.number_name_conflict,
                    "unregistered_number": self.match.unregistered_number,
                }
                if self.match
                else None
            ),
            "stages": [stage.as_json() for stage in self.stages],
            "high_priority": self.score.high_priority,
            "llm_used": self.llm_used,
        }


NOT_VISIBLE = "not_visible"


class FieldReading(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    value: str = Field(max_length=200, description='As printed, or "not_visible".')
    confidence: float = Field(ge=0, le=1)

    @property
    def text(self) -> str | None:
        return None if not self.value or self.value.casefold() == NOT_VISIBLE else self.value


class PackExtraction(BaseModel):
    """The only shape accepted from the vision model (also its structured-output schema)."""

    model_config = ConfigDict(extra="forbid")

    nafdac_number: FieldReading
    product_name: FieldReading
    batch_number: FieldReading
    expiry_date: FieldReading
    # Register fields (prompt v2): returned only alongside the identity fields, never asked for
    # alone (CLAUDE.md decision log, register check).
    active_ingredients: FieldReading | None = None
    strength: FieldReading | None = None
    dosage_form: FieldReading | None = None
    manufacturer: FieldReading | None = None


_SCORED_SIGNALS = tuple(WEIGHTS)


def _reading(reading: FieldReading | None) -> tuple[str | None, float]:
    if reading is None or not reading.text:
        return None, 0.0
    return sanitize_text(reading.text), reading.confidence


def quality_reasons(
    assessment: ImageAssessment | None, config: PipelineConfig
) -> tuple[ReasonCode, ...]:
    """The quality gate: why a photo must be retaken (INCONCLUSIVE), or nothing. Unclear photos
    end here; the visual check never judges them. A failed analyzer is not a bad photo: the
    gate is skipped, not failed."""
    if assessment is None:
        return ()
    reasons: list[ReasonCode] = []
    if min(assessment.width, assessment.height) < config.min_side_pixels:
        reasons.append(ReasonCode.TOO_SMALL)
    if assessment.blur < config.blur_threshold:
        reasons.append(ReasonCode.BLURRY)
    if assessment.brightness < config.dark_threshold:
        reasons.append(ReasonCode.TOO_DARK)
    elif assessment.brightness > config.bright_threshold:
        reasons.append(ReasonCode.TOO_BRIGHT)
    return tuple(reasons)


class VerificationPipeline:
    def __init__(
        self,
        *,
        catalog: Catalog,
        scorer: RiskScorer,
        analyzer: ImageAnalysisPort,
        barcode: BarcodePort,
        ocr: OcrEngine | None = None,
        llm: LLMPort | None = None,
        embedder: EmbeddingPort | None = None,
        config: PipelineConfig | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._catalog = catalog
        self._scorer = scorer
        self._analyzer = analyzer
        self._barcode = barcode
        self._ocr = ocr
        self._llm = llm
        self._embedder = embedder
        self._config = config or PipelineConfig()
        self._clock = clock

    def run(self, scan: ScanInput) -> PipelineResult:
        run = _Run(self._clock, self._config.deadline_seconds)
        assessment = run.stage("quality", lambda: self._analyzer.assess(scan.image))
        quality_reasons = self._quality_reasons(assessment)
        if quality_reasons:
            score = self._scorer.score(ScoreInput(quality_reasons=quality_reasons))
            return PipelineResult(score=score, assessment=assessment, stages=run.stages)

        extraction = self._extract(scan, run)
        match = run.stage("match", lambda: self._match(extraction))
        signals: dict[SignalName, Signal] = dict.fromkeys(_SCORED_SIGNALS, UNAVAILABLE)
        if self._config.register_check_scoring:
            signals.update(dict.fromkeys(REGISTER_WEIGHTS, UNAVAILABLE))
        if self._config.barcode_check_scoring:
            signals.update(dict.fromkeys(BARCODE_WEIGHTS, UNAVAILABLE))
        if self._config.visual_check_scoring:
            signals.update(dict.fromkeys(VISUAL_WEIGHTS, UNAVAILABLE))
        register: RegisterCheck | None = None
        visual_check: dict[str, object] | None = None
        batch: BatchFacts | None = None
        pack_expired = self._expired(extraction.expiry_date, None, scan.received_at)
        if match is not None and self._config.read_register_fields:
            extraction = (
                run.stage("pack_details", lambda: self._pack_details(extraction, match.product))
                or extraction
            )
        if match is not None:
            signals[SignalName.REGISTRATION] = Signal(
                _REGISTRATION_RISK[match.product.registration_status],
                {"status": match.product.registration_status.value},
            )
            signals[SignalName.NAME_MISMATCH] = self._name_signal(match, extraction)
            checked = run.stage("batch", lambda: self._batch(scan, match.product, extraction))
            if checked is not None:
                batch, batch_signals = checked
                signals.update(batch_signals)
                pack_expired = self._expired(extraction.expiry_date, batch, scan.received_at)
            batch_number = extraction.batch_number.value if extraction.batch_number else None
            alerts = run.stage(
                "alerts",
                lambda: self._catalog.published_alerts(match.product.nafdac_number, batch_number),
            )
            if alerts is not None:
                signals.update(_alert_signals(alerts))
            made = (
                batch.manufactured_on
                if batch is not None and batch.manufactured_on is not None
                else (extraction.manufactured_on.value if extraction.manufactured_on else None)
            )
            visual = run.stage("visual", lambda: self._visual(scan, match.product, made))
            if visual is not None:
                visual_signal, design_signal, visual_check = visual
                counted = self._config.visual_check_scoring and visual_signal.available
                visual_check = {**visual_check, "counted": counted}
                if self._config.visual_check_scoring:
                    signals[SignalName.VISUAL_MISMATCH] = visual_signal
                    signals[SignalName.DESIGN_BATCH_MISMATCH] = design_signal
            gtin = extraction.gtin.value if extraction.gtin else None
            owner = run.stage("barcode_owner", lambda: self._gtin_owner(gtin)) if gtin else None
            register = check_register(match.product, extraction, batch, owner)
            if self._config.register_check_scoring:
                signals.update(register_signals(register))
            if self._config.barcode_check_scoring:
                signals.update(barcode_signals(register))

        facts = ScoreInput(
            product_identified=match is not None,
            nafdac_confidence=(
                extraction.nafdac_number.confidence if extraction.nafdac_number else None
            ),
            number_name_conflict=bool(match and match.number_name_conflict),
            unregistered_number=bool(match and match.unregistered_number),
            registration_status=match.product.registration_status if match else None,
            pack_expired=pack_expired,
            signals=signals,
            extraction_confidence=self._extraction_confidence(match, extraction),
        )
        return PipelineResult(
            score=run.measure("score", lambda: self._scorer.score(facts)),
            extraction=extraction,
            assessment=assessment,
            match=match,
            batch=batch,
            signals=signals,
            stages=run.stages,
            register_check=register,
            visual_check=visual_check,
        )

    # ------------------------------------------------------------------ quality
    def _quality_reasons(self, assessment: ImageAssessment | None) -> tuple[ReasonCode, ...]:
        return quality_reasons(assessment, self._config)

    # ------------------------------------------------------------------ extraction
    def _extract(self, scan: ScanInput, run: "_Run") -> Extraction:
        extraction = Extraction()
        if scan.claimed_nafdac_number:
            try:
                claimed = normalize_nafdac_number(scan.claimed_nafdac_number)
                extraction = Extraction(
                    nafdac_number=ExtractedField(claimed, FieldSource.CLAIMED, CLAIMED_CONFIDENCE)
                )
            except ValueError:
                pass
        reads = run.stage("barcode", lambda: self._barcode.decode(scan.image)) or []
        for read in reads:
            extraction = extraction.merge(from_gs1(read.text))

        threshold = self._config.min_field_confidence
        engine = self._ocr
        wanted = extraction.missing(threshold) or self._config.read_register_fields
        if wanted and engine is not None:
            ocr = run.stage("ocr", lambda: engine.read(scan.image))
            if ocr is not None:
                extraction = extraction.merge(
                    from_ocr(ocr.text, ocr.confidence, ocr.lines, ocr.words)
                )
        else:
            run.skip("ocr")

        missing = extraction.missing(threshold)
        if missing and self._llm is not None and self._config.llm_enabled:
            llm = self._llm
            fields = run.stage("llm", lambda: self._llm_fields(llm, scan, missing))
            if fields is not None:
                extraction = extraction.merge(fields)
        else:
            run.skip("llm")
        return extraction

    def _gtin_owner(self, gtin: str) -> GtinOwner | None:
        try:
            normalised = normalize_gtin(gtin)
        except ValueError:
            return None
        return self._catalog.gtin_owner(normalised)

    @staticmethod
    def _pack_details(extraction: Extraction, product: ProductFacts) -> Extraction:
        """Register fields from the OCR text, looking also for the registration's own
        ingredient names; fields the vision LLM returned stay where OCR read nothing."""
        names = [ingredient.name for ingredient in product.active_ingredients]
        read = read_pack_details(
            extraction.text, extraction.text_confidence, names, extraction.line_confidences
        )
        return extraction.merge(read)

    @staticmethod
    def _llm_fields(llm: LLMPort, scan: ScanInput, missing: list[str]) -> Extraction:
        """Raises on output that does not validate, so the stage is recorded as failed. Every
        value passes the same normalisers as user input; confidence is capped."""
        raw = llm.extract_pack_fields(scan.image, fields=missing, subject_id=str(scan.scan_id))
        parsed = PackExtraction.model_validate_json(raw)

        def confidence(reading: FieldReading) -> float:
            return min(reading.confidence, LLM_MAX_CONFIDENCE)

        def field_of[T](value: T | None, reading: FieldReading) -> ExtractedField[T] | None:
            if value is None or not reading.confidence:
                return None
            return ExtractedField(value, FieldSource.LLM, confidence(reading))

        def normalised(reading: FieldReading, normalise: Callable[[str], str]) -> str | None:
            if not reading.text:
                return None
            try:
                return normalise(reading.text)
            except ValueError:
                return None

        name = parsed.product_name.text
        return Extraction(
            nafdac_number=field_of(
                normalised(parsed.nafdac_number, normalize_nafdac_number), parsed.nafdac_number
            ),
            product_name=field_of(sanitize_text(name) if name else None, parsed.product_name),
            batch_number=field_of(
                normalised(parsed.batch_number, normalize_batch_number), parsed.batch_number
            ),
            expiry_date=field_of(parse_expiry(parsed.expiry_date.text or ""), parsed.expiry_date),
            text=sanitize_text(name) if name else "",
        ).merge(
            details_from_readings(
                ingredients=_reading(parsed.active_ingredients),
                strengths=_reading(parsed.strength),
                dosage_form=_reading(parsed.dosage_form),
                manufacturer=_reading(parsed.manufacturer),
                cap=LLM_MAX_CONFIDENCE,
            )
        )

    # ------------------------------------------------------------------ match
    def _match(self, extraction: Extraction) -> Match | None:
        catalog, config = self._catalog, self._config
        text = extraction.text
        if extraction.product_name:
            text = f"{text} {extraction.product_name.value}"
        number = extraction.nafdac_number
        if number is not None:
            product = catalog.product_by_nafdac(number.value)
            if product is not None:
                return Match(
                    product,
                    "nafdac_number",
                    number.confidence,
                    number_name_conflict=self._names_other_product(product, text),
                )
            for candidate, similarity in catalog.similar_nafdac(number.value):
                presence = name_presence(candidate.brand_name, text) or 0.0
                if similarity >= config.similar_number_threshold and presence >= 0.5:
                    return Match(candidate, "similar_number", number.confidence * similarity)
        if text.strip():
            named = catalog.products_named_in(text)
            if named and named[0][1] >= config.name_match_threshold:
                product, score = named[0]
                legible = number is not None and number.confidence >= config.min_field_confidence
                if not legible:
                    return Match(product, "name", score)
                # A legible number in no registration (a registered one matched above) on a
                # pack naming a registered brand: set against the brand only when the match is
                # strict and rests on the brand's own words, never on its generic name alone;
                # otherwise the pack stays unidentified (UNREGISTERED).
                own = brand_presence(product.brand_name, product.generic_name, text)
                strict = config.brand_match_threshold
                if score >= strict and own is not None and own >= strict:
                    return Match(product, "name", score, unregistered_number=True)
        return None

    def _names_other_product(self, product: ProductFacts, text: str) -> bool:
        """The number is product A's, but the pack clearly names another product B."""
        if not text.strip():
            return False
        own = name_presence(product.brand_name, text)
        if own is None or own >= 0.34:
            return False
        named = self._catalog.products_named_in(text)
        return bool(
            named
            and named[0][0].id != product.id
            and named[0][1] >= max(self._config.name_match_threshold, 0.9)
        )

    def _name_signal(self, match: Match, extraction: Extraction) -> Signal:
        if match.method == "name":
            return Signal(0.0, {"presence": 1.0})
        text = extraction.text
        if extraction.product_name:
            text = f"{text} {extraction.product_name.value}"
        presence = name_presence(match.product.brand_name, text)
        if presence is None:
            return UNAVAILABLE
        if presence == 0.0:
            # None of the name was read (stylised or light-on-dark print): no evidence either
            # way. A partly read or misspelt name is evidence, and scores as a mismatch.
            return Signal(None, {"presence": 0.0})
        return Signal(round(1.0 - presence, 4), {"presence": round(presence, 3)})

    # ------------------------------------------------------------------ batch
    def _batch(
        self, scan: ScanInput, product: ProductFacts, extraction: Extraction
    ) -> tuple[BatchFacts | None, dict[SignalName, Signal]]:
        catalog, config = self._catalog, self._config
        signals: dict[SignalName, Signal] = {}
        read = extraction.batch_number
        declared = catalog.declared_batch_count(product.id)
        if read is None or declared == 0:
            return None, signals  # nothing to compare against
        batch = catalog.batch(product.id, read.value)
        signals[SignalName.BATCH_NOT_DECLARED] = Signal(
            0.0 if batch else 1.0, {"declared_batches": declared}
        )
        if batch is None:
            return None, signals

        expiry = extraction.expiry_date
        if expiry is not None:
            differs = (expiry.value.year, expiry.value.month) != (
                batch.expires_on.year,
                batch.expires_on.month,
            )
            signals[SignalName.EXPIRY_MISMATCH] = Signal(1.0 if differs else 0.0)

        since = scan.received_at - timedelta(days=config.spread_window_days)
        spread = catalog.batch_spread(batch.id, since, exclude_scan=scan.scan_id)
        states = spread.states | ({scan.state} if scan.state else set())
        limit = config.spread_state_limit
        value = 0.0 if len(states) <= limit else min(1.0, (len(states) - limit) / limit)
        signals[SignalName.BATCH_SPREAD] = Signal(
            round(value, 4),
            {"states": len(states), "geocells": spread.geocells, "days": config.spread_window_days},
        )
        if batch.distribution_states and scan.state:
            outside = scan.state not in batch.distribution_states
            signals[SignalName.OUTSIDE_DISTRIBUTION] = Signal(1.0 if outside else 0.0)
        return batch, signals

    @staticmethod
    def _expired(
        expiry: ExtractedField[date] | None, batch: BatchFacts | None, received_at: datetime
    ) -> bool:
        today = received_at.date()
        if expiry is not None:
            return expiry.value < today
        return batch is not None and batch.expires_on < today

    # ------------------------------------------------------------------ visual
    def _visual(
        self, scan: ScanInput, product: ProductFacts, made: date | None
    ) -> tuple[Signal, Signal, dict[str, object]]:
        """The visual signal, the design/batch signal and what to record about them: the scan is
        compared with the pack designs its manufacture date (``made``; unknown: None) allows,
        each design's reference set complete (pack_designs.py)."""
        if self._embedder is None:
            return UNAVAILABLE, UNAVAILABLE, {"similarity": None, "reason": "no_image_model"}
        crop = self._config.pack_crop
        embedding, cropped = visual_embedding(self._embedder, scan.image, crop=crop)
        version = visual_model_version(self._embedder, crop=crop)
        record: dict[str, object] = {"model_version": version}
        if cropped is not None:
            record.update(cropped.as_json())
            if not cropped.detected:
                log.info(
                    "visual.no_pack_detected", scan_id=str(scan.scan_id), reason=cropped.reason
                )
        matches = self._catalog.reference_matches(product.id, embedding, model_version=version)
        if not matches:
            # No pack design with a complete approved reference set (or none re-embedded yet
            # after a model or cropping change): lowers confidence only.
            no_set = {**record, "similarity": None, "reason": "no_complete_reference_set"}
            return UNAVAILABLE, UNAVAILABLE, no_set
        allowed = [
            match
            for match in matches
            if eligible(match.window, manufactured_on=made, at=scan.received_at)
        ]
        design = self._design_signal(matches, made)
        if not allowed:
            no_design = {**record, "similarity": None, "reason": "no_design_for_this_batch"}
            return UNAVAILABLE, design, no_design
        best = max(allowed, key=lambda match: match.similarity)
        high, low = self._config.visual_match, self._config.visual_mismatch
        value = min(1.0, max(0.0, (high - best.similarity) / (high - low)))
        record.update(
            similarity=round(best.similarity, 4),
            reference_image_id=str(best.image_id),
            pack_design_id=str(best.window.design_id),
            design_batch_mismatch=design.value,
        )
        detail = {
            key: value for key, value in record.items() if key in {"similarity", "pack_detected"}
        }
        return Signal(round(value, 4), detail), design, record

    def _design_signal(self, matches: list[ReferenceMatch], made: date | None) -> Signal:
        """1 when the pack clearly looks like another design than the one its batch was made in,
        0 when it looks like its own; unavailable when the batch's design is not known."""
        expected = expected_design([match.window for match in matches], made)
        if expected is None:
            return UNAVAILABLE
        own = next((m for m in matches if m.window.design_id == expected), None)
        others = [m for m in matches if m.window.design_id != expected]
        threshold = self._config.visual_match
        looks_like_other = any(m.similarity >= threshold for m in others)
        if looks_like_other and (own is None or own.similarity < threshold):
            return Signal(1.0, {"expected_design": str(expected)})
        return Signal(0.0) if own is not None else UNAVAILABLE

    # ------------------------------------------------------------------ confidence
    @staticmethod
    def _extraction_confidence(match: Match | None, extraction: Extraction) -> float:
        """0.6 x identification + 0.2 x batch number + 0.2 x expiry date (missing fields: 0)."""
        if match is None:
            return 0.0
        batch = extraction.batch_number.confidence if extraction.batch_number else 0.0
        expiry = extraction.expiry_date.confidence if extraction.expiry_date else 0.0
        return 0.6 * match.score + 0.2 * batch + 0.2 * expiry


def _alert_signals(alerts: list[AlertFacts]) -> dict[SignalName, Signal]:
    """Official, active notices naming the product: a counterfeit alert for this batch, an
    alert for the product (any batch), a recall of this batch (or of every batch)."""
    groups: dict[SignalName, list[AlertFacts]] = {
        SignalName.COUNTERFEIT_ALERT: [a for a in alerts if a.kind == "alert" and a.batch_specific],
        SignalName.PRODUCT_ALERT: [a for a in alerts if a.kind == "alert" and not a.batch_specific],
        SignalName.RECALLED_BATCH: [a for a in alerts if a.kind == "recall"],
    }
    return {
        name: Signal(1.0, {"documents": [str(a.document_id) for a in found]})
        if found
        else Signal(0.0)
        for name, found in groups.items()
    }


class _Run:
    """Stage timing. A stage that raises is recorded as failed and yields None; one that would
    start after the deadline, or whose model is unavailable, is skipped."""

    def __init__(self, clock: Callable[[], float], deadline_seconds: float) -> None:
        self._clock = clock
        self._deadline = clock() + deadline_seconds
        self.stages: list[StageResult] = []

    def stage[T](self, name: StageName, work: Callable[[], T]) -> T | None:
        if self._clock() > self._deadline:
            self.stages.append(StageResult(name, "skipped", 0.0, "Deadline"))
            return None
        with self._timed(name) as record:
            try:
                return work()
            except LLMUnavailableError as exc:
                record["skipped"] = exc.reason
            except (ValidationError, ValueError) as exc:
                record["error"] = type(exc).__name__
            except Exception as exc:  # noqa: BLE001 - an adapter failure degrades, never fails
                record["error"] = type(exc).__name__
        return None

    def measure[T](self, name: StageName, work: Callable[[], T]) -> T:
        """Timed, but errors propagate: without a score there is no result to save."""
        started = self._clock()
        result = work()
        self.stages.append(StageResult(name, "ok", (self._clock() - started) * 1000))
        return result

    def skip(self, name: StageName) -> None:
        self.stages.append(StageResult(name, "skipped", 0.0))

    @contextmanager
    def _timed(self, name: StageName) -> Iterator[dict[str, str]]:
        record: dict[str, str] = {}
        started = self._clock()
        try:
            yield record
        finally:
            error, skipped = record.get("error"), record.get("skipped")
            outcome: Literal["ok", "skipped", "failed"] = (
                "failed" if error else "skipped" if skipped else "ok"
            )
            self.stages.append(
                StageResult(name, outcome, (self._clock() - started) * 1000, error or skipped)
            )
