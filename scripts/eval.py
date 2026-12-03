"""Evaluate the scan pipeline and the assistant (``make eval``).

Scans: every pack in seed/test_packs/expected.csv runs through the real pipeline in-process,
with the seed register (seed/products.csv, every register field), the seed batches
(seed/batches.csv), the synthetic barcodes of seed/test_packs/gtins.csv and the alerts in
seed/documents as the catalog; OpenCV and zxing-cpp read the photos, Tesseract too when
installed (the worker image has it: without it the register fields are never read). The
register-check and cloned-barcode scoring follow MEDLENS_VERIFICATION__* unless
--register-check-scoring / --barcode-check-scoring say otherwise; the report lists each pack's
verdict and the signals that raised it. The vision LLM is Gemini through the gateway when
GEMINI_API_KEY (or GOOGLE_API_KEY) is set, otherwise a stand-in that reads each pack's printed
fields from the CSV (so without a key the eval measures the readers and the scorer, not the model).

Assistant: the questions in seed/eval_questions.csv run against the knowledge base in the
configured database (``make up`` then ``make seed``), skipped if there is none. With
GEMINI_API_KEY the balanced model answers; otherwise a stand-in cites the top result, which
measures retrieval and abstention only.

Prints accuracy per expected verdict, the share of scans that needed the LLM, mean latency,
citation correctness, abstain accuracy and the total model cost. Exit status 1 if scan accuracy
is below --min-accuracy.

Visual check (``--visual DIR``, ``make visual-calibration DIR=...``, in the worker image for its
image model): instead of the evals above, scores the owner's labelled photos in DIR/genuine,
DIR/fake and DIR/proxy (optionally DIR/reference, or one such folder per product) as the visual
check does, cropping as MEDLENS_VERIFICATION__PACK_CROP says, and writes a report
(DIR/visual-calibration-report.md and .json, or --visual-report): score distributions per class,
false accepts and false rejects at the production thresholds (0.85 / 0.60), a threshold sweep
and recommended thresholds favouring false rejects. It changes no setting. Exit status 2, with
the reason, when the folder is missing, a class is empty or no image model is installed.
"""

import argparse
import asyncio
import contextlib
import csv
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from medlens.adapters.fakes import (
    AsyncMemoryLedger,
    FakeLLM,
    MemoryLedger,
    image_key,
)
from medlens.adapters.llm import GatewayPackReader
from medlens.ai.gateway.gateway import AsyncLLMGateway, LLMGateway
from medlens.ai.gateway.pricing import TokenUsage
from medlens.ai.gateway.providers import (
    AsyncGeminiProvider,
    GeminiProvider,
    ProviderRequest,
    ProviderResponse,
)
from medlens.core.config import KnowledgeSettings, LLMSettings, VerificationSettings
from medlens.core.identifiers import normalize_gtin
from medlens.modules.knowledge.text import chunk, extract_pages
from medlens.modules.products.register import ingredients_from_json
from medlens.modules.verification.catalog import (
    AlertFacts,
    BatchFacts,
    BatchSpread,
    GtinOwner,
    ProductFacts,
)
from medlens.modules.verification.extraction import (
    find_batch_numbers,
    find_nafdac_numbers,
    name_presence,
)
from medlens.modules.verification.pipeline import PipelineConfig, ScanInput, VerificationPipeline
from medlens.modules.verification.scoring import WeightedRuleScorer
from medlens.seed.greenbook import product_values

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "seed"


# --------------------------------------------------------------------------- the seed catalog
@dataclass
class SeedCatalog:
    """The pipeline's Catalog over the seed files (no database)."""

    products: dict[str, ProductFacts] = field(default_factory=dict)
    batches: dict[UUID, list[BatchFacts]] = field(default_factory=dict)
    alerts: dict[tuple[str, str], AlertFacts] = field(default_factory=dict)
    gtins: dict[str, GtinOwner] = field(default_factory=dict)

    @classmethod
    def load(cls) -> "SeedCatalog":
        catalog = cls()
        with (SEED / "products.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                values: dict[str, Any] = product_values(row)
                number = values["nafdac_number"]
                catalog.products[number] = ProductFacts(
                    uuid4(),
                    number,
                    values["brand_name"],
                    values["generic_name"],
                    values["registration_status"],
                    active_ingredients=ingredients_from_json(values["active_ingredients"]),
                    dosage_form=values["dosage_form"],
                    holder_name=values["manufacturer_name"],
                    registration_date=values["registration_date"],
                    registration_expires_on=values["registration_expires_on"],
                    source_url=values["source_url"],
                    retrieved_on=values["retrieved_on"],
                )
        with (SEED / "batches.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                product = catalog.products[row["nafdac_number"]]
                catalog.batches.setdefault(product.id, []).append(
                    BatchFacts(
                        uuid4(),
                        row["batch_number"],
                        date.fromisoformat(row["expires_on"]),
                        frozenset(row["distribution_states"].split(";")),
                        date.fromisoformat(row["manufactured_on"])
                        if row.get("manufactured_on")
                        else None,
                    )
                )
        with (SEED / "test_packs" / "gtins.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                owner = catalog.products[row["nafdac_number"]]
                catalog.gtins[normalize_gtin(row["gtin"])] = GtinOwner(owner, row["source"])
        catalog._load_alerts()
        return catalog

    def _load_alerts(self) -> None:
        with (SEED / "documents" / "index.csv").open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                official = row.get("official") == "true" and row.get("active") == "true"
                if row["kind"] not in {"alert", "recall"} or not official:
                    continue  # only official, active notices flag scans
                pages = extract_pages((SEED / "documents" / row["file"]).read_bytes(), "text/plain")
                for piece in chunk(pages):
                    for number in find_nafdac_numbers(piece.text):
                        for batch in find_batch_numbers(piece.text) or [""]:
                            self.alerts[(number, batch)] = AlertFacts(
                                uuid4(), row["kind"], bool(batch), None
                            )

    def product_by_nafdac(self, nafdac_number: str) -> ProductFacts | None:
        return self.products.get(nafdac_number)

    def similar_nafdac(self, nafdac_number: str) -> list[tuple[ProductFacts, float]]:
        del nafdac_number  # exact numbers only: the stand-in reads them correctly
        return []

    def products_named_in(self, text: str) -> list[tuple[ProductFacts, float]]:
        scored = [(p, name_presence(p.brand_name, text) or 0.0) for p in self.products.values()]
        return sorted((item for item in scored if item[1] > 0), key=lambda item: -item[1])[:5]

    def declared_batch_count(self, product_id: UUID) -> int:
        return len(self.batches.get(product_id, []))

    def batch(self, product_id: UUID, batch_number: str) -> BatchFacts | None:
        found = (b for b in self.batches.get(product_id, []) if b.batch_number == batch_number)
        return next(found, None)

    def batch_spread(self, batch_id: UUID, since: datetime, *, exclude_scan: UUID) -> BatchSpread:
        del batch_id, since, exclude_scan  # no scan history in the eval
        return BatchSpread(geocells=0, states=frozenset())

    def published_alerts(self, nafdac_number: str, batch_number: str | None) -> list[AlertFacts]:
        keys = {(nafdac_number, ""), (nafdac_number, batch_number or "")}
        return [self.alerts[key] for key in keys if key in self.alerts]

    def gtin_owner(self, gtin: str) -> GtinOwner | None:
        return self.gtins.get(gtin)

    def reference_matches(
        self, product_id: UUID, embedding: list[float], *, model_version: str
    ) -> list[Any]:
        del product_id, embedding, model_version  # no reference images in the eval
        return []


# --------------------------------------------------------------------------- scans
def readers(ocr_mode: Any = "sparse_block") -> tuple[Any, Any, Any]:
    from medlens.adapters.vision import (
        OpenCvImageAnalysis,
        TesseractOcr,
        ZxingBarcode,
        tesseract_available,
    )

    ocr = TesseractOcr(mode=ocr_mode) if tesseract_available() else None
    return OpenCvImageAnalysis(), ZxingBarcode(), ocr


def stand_in_reading(row: dict[str, str]) -> str:
    return FakeLLM.reading(
        confidence=0.9,
        nafdac_number=row["nafdac_number"],
        product_name=row["brand"],
        batch_number=row["batch_number"],
        expiry_date=row["expiry"],
    )


def evaluate_scans(
    live: bool, *, register_check: bool, barcode_check: bool, ocr_mode: Any = "sparse_block"
) -> tuple[dict[str, Any], Decimal]:
    rows = list(csv.DictReader((SEED / "test_packs" / "expected.csv").open(encoding="utf-8")))
    images = {row["file"]: (SEED / "test_packs" / row["file"]).read_bytes() for row in rows}
    ledger = MemoryLedger()
    if live:
        settings = LLMSettings(enabled=True)
        llm: Any = GatewayPackReader(LLMGateway(settings, GeminiProvider(settings), ledger))
    else:
        llm = FakeLLM({image_key(images[row["file"]]): stand_in_reading(row) for row in rows})
    analyzer, barcode, ocr = readers(ocr_mode)
    scorer = WeightedRuleScorer(register_check=register_check, barcode_check=barcode_check)
    pipeline = VerificationPipeline(
        catalog=SeedCatalog.load(),
        scorer=scorer,
        analyzer=analyzer,
        barcode=barcode,
        ocr=ocr,
        llm=llm,
        config=PipelineConfig(
            llm_enabled=True,
            register_check_scoring=register_check,
            barcode_check_scoring=barcode_check,
        ),
    )
    per_verdict: dict[str, Counter[str]] = defaultdict(Counter)
    latencies, llm_scans, mistakes = [], 0, []
    packs: dict[str, dict[str, Any]] = {}
    for row in rows:
        started = time.perf_counter()
        result = pipeline.run(ScanInput(uuid4(), images[row["file"]], datetime.now(UTC)))
        latencies.append(time.perf_counter() - started)
        got, expected = result.score.verdict.value, row["expected_verdict"]
        per_verdict[expected]["right" if got == expected else "wrong"] += 1
        llm_scans += result.llm_used
        packs[row["file"]] = {
            "verdict": got,
            "risk_score": result.score.risk_score,
            "raised_by": sorted(
                name.value for name, signal in result.signals.items() if (signal.value or 0) > 0
            ),
        }
        if got != expected:
            mistakes.append(f"{row['file']}: expected {expected}, got {got}")
    right = sum(counts["right"] for counts in per_verdict.values())
    report = {
        "packs": len(rows),
        "accuracy": round(right / len(rows), 3),
        "accuracy_per_verdict": {
            verdict: f"{counts['right']}/{counts['right'] + counts['wrong']}"
            for verdict, counts in sorted(per_verdict.items())
        },
        "share_needing_llm": round(llm_scans / len(rows), 3),
        "mean_latency_ms": round(statistics.fmean(latencies) * 1000, 1),
        "ocr": ocr_mode if ocr is not None else None,
        "scorer": scorer.version,
        "mistakes": mistakes,
        "per_pack": packs,
    }
    return report, sum((call.cost_usd for call in ledger.calls), Decimal(0))


# --------------------------------------------------------------------------- the assistant
class CiteTopResult:
    """Stand-in model without an API key: cites the first sentence of the top document."""

    async def complete(self, request: ProviderRequest) -> ProviderResponse:
        blocks = request.messages[0]["parts"]
        documents = [
            b["text"] for b in blocks if b.get("text", "").startswith("<untrusted_document")
        ]
        first = documents[0]
        chunk_id = first.split('id="', 1)[1].split('"', 1)[0]
        body = first.split(">", 1)[1].strip().splitlines()[0][:200]
        answer = {
            "answer": "See the cited document.",
            "citations": [{"chunk_id": chunk_id, "quote": body}],
            "insufficient_evidence": False,
        }
        return ProviderResponse(json.dumps(answer), request.model, TokenUsage(), "STOP")


class LocalQueryEmbedder:
    """The worker's text model, in this process (no Celery round trip)."""

    def __init__(self, model: Any) -> None:
        self._model = model

    async def embed_query(self, text: str) -> Any:
        from medlens.ports.embedding import QueryEmbedding

        return QueryEmbedding(self._model.model_version, self._model.embed_query(text))


class LocalReranker:
    def __init__(self, model: Any) -> None:
        self._model = model

    async def rerank(self, query: str, passages: list[str]) -> list[float] | None:
        scores: list[float] = self._model.rerank(query, passages)
        return scores


def local_retrieval_models(settings: Any) -> tuple[Any, Any]:
    """The text model and reranker when installed (the worker image, or `make install-ml`):
    then retrieval runs as in production, with vectors and reranking; else keywords only."""
    from medlens.workers.runtime import build_models

    models = build_models(settings)
    return (
        LocalQueryEmbedder(models.text) if models.text else None,
        LocalReranker(models.reranker) if models.reranker else None,
    )


@dataclass(frozen=True)
class EvalActor:
    """A reader of every document (the eval is not about access control)."""

    user_id: None = None
    organization: None = None
    is_platform_admin: bool = True


async def evaluate_assistant(
    live: bool, questions: Path | None = None
) -> tuple[dict[str, Any], Decimal]:
    from sqlalchemy import select

    from medlens.core.config import get_settings
    from medlens.db.session import create_db_engine, create_session_factory
    from medlens.modules.knowledge.models import KnowledgeChunk, KnowledgeDocument
    from medlens.modules.knowledge.service import KnowledgeService
    from medlens.modules.rag.service import AssistantService, Outcome

    settings = get_settings()
    engine = create_db_engine(settings.database, application_name="medlens-eval")
    sessions = create_session_factory(engine)
    ledger = AsyncMemoryLedger()
    llm_settings = LLMSettings(enabled=True)
    provider: Any = AsyncGeminiProvider(llm_settings) if live else CiteTopResult()
    gateway = AsyncLLMGateway(llm_settings, provider, ledger)
    query_embedder, reranker = local_retrieval_models(settings)
    knowledge = KnowledgeService(
        sessions, KnowledgeSettings(), query_embedder=query_embedder, reranker=reranker
    )
    assistant = AssistantService(knowledge, gateway, KnowledgeSettings())
    source = questions or SEED / "eval_questions.csv"
    rows = list(csv.DictReader(source.open(encoding="utf-8")))
    titles = {
        row["file"]: row["title"]
        for row in csv.DictReader((SEED / "documents" / "index.csv").open(encoding="utf-8"))
    }
    try:
        async with sessions() as session:
            if not await session.scalar(select(KnowledgeChunk.id).limit(1)):
                return {"skipped": "no knowledge base: run `make seed` first"}, Decimal(0)
            known = set(await session.scalars(select(KnowledgeDocument.title)))
        cited_right = cited = abstained_right = unanswerable = answered_right = answerable = 0
        for row in rows:
            reply = await assistant.ask(EvalActor(), row["question"])  # type: ignore[arg-type]
            if row["answerable"] == "yes":
                answerable += 1
                expected = titles.get(row["expected_document"], row["expected_document"])
                titles_cited = {source.hit.chunk.title for source in reply.citations}
                answered_right += reply.outcome is Outcome.ANSWERED and expected in titles_cited
                cited += len(reply.citations)
                cited_right += sum(source.hit.chunk.title in known for source in reply.citations)
            else:
                unanswerable += 1
                abstained_right += reply.outcome is not Outcome.ANSWERED
    except OSError as exc:
        return {"skipped": f"database unavailable ({type(exc).__name__})"}, Decimal(0)
    finally:
        await engine.dispose()
    report = {
        "retrieval": "vectors + keywords + reranker"
        if query_embedder and reranker
        else "keywords and NAFDAC numbers only (no local models)",
        "questions": len(rows),
        "answered_from_the_expected_document": f"{answered_right}/{answerable}",
        "citation_correctness": round(cited_right / cited, 3) if cited else None,
        "abstain_accuracy": f"{abstained_right}/{unanswerable}",
    }
    return report, sum((call.cost_usd for call in ledger.calls), Decimal(0))


def load_image_embedder() -> Any:
    """The production image model (the worker image's ONNX export)."""
    from medlens.adapters import onnx_models as onnx
    from medlens.core.config import EmbeddingSettings
    from medlens.modules.verification.visual_calibration import CalibrationError

    settings = EmbeddingSettings()
    folder = Path(settings.onnx_dir) / "image"
    if not onnx.available(folder):
        raise CalibrationError(
            f"no image model in {folder}: run the calibration in the worker image "
            "(make visual-calibration DIR=...)"
        )
    return onnx.OnnxImageEmbedder(folder, settings.image_dimension)


def quality_gate(verification: VerificationSettings) -> Any:
    """The scan pipeline's quality gate (OpenCV, the production thresholds): retake reasons."""
    from medlens.adapters.vision import OpenCvImageAnalysis
    from medlens.modules.verification.pipeline import quality_reasons

    analyzer = OpenCvImageAnalysis()
    config = PipelineConfig(
        min_side_pixels=verification.min_side_pixels,
        blur_threshold=verification.blur_threshold,
        dark_threshold=verification.dark_threshold,
        bright_threshold=verification.bright_threshold,
    )

    def retake(data: bytes) -> tuple[str, ...]:
        return tuple(reason.value for reason in quality_reasons(analyzer.assess(data), config))

    return retake


def evaluate_visual(
    folder: Path,
    report: Path | None,
    *,
    crop: bool,
    embedder: Any = None,
    quality: Any = None,
) -> dict[str, Any]:
    """Score the labelled photos in ``folder`` and write the calibration report. Photos the
    quality gate (``quality``) rejects are left out: they would be INCONCLUSIVE, not judged."""
    from medlens.modules.verification import visual_calibration as calibration
    from medlens.modules.verification.pack_crop import visual_embedding

    products = calibration.discover(folder)  # fails first: no model load for a bad folder
    model = embedder or load_image_embedder()

    def embed(data: bytes) -> tuple[list[float], bool]:
        vector, cropped = visual_embedding(model, data, crop=crop)
        return vector, cropped.detected if cropped is not None else True

    samples = calibration.score(products, embed, quality)
    summary = calibration.summarize(samples)
    target = report or folder / "visual-calibration-report.md"
    target.write_text(calibration.render(summary, samples), encoding="utf-8")
    target.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "report": str(target),
        "model_version": model.model_version,
        "pack_crop": crop,
        **{
            key: summary[key]
            for key in ("samples", "pack_not_detected", "retake", "current_thresholds")
        },
        "recommended": summary["recommended"],
        "warnings": summary["warnings"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--skip-assistant", action="store_true")
    parser.add_argument("--skip-scans", action="store_true")
    parser.add_argument(
        "--register-check-scoring",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="score the register check (default: MEDLENS_VERIFICATION__REGISTER_CHECK_SCORING)",
    )
    parser.add_argument(
        "--barcode-check-scoring",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="score cloned barcodes (default: MEDLENS_VERIFICATION__BARCODE_CHECK_SCORING)",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="CSV: question, expected_document, answerable (default seed/eval_questions.csv)",
    )
    parser.add_argument(
        "--visual",
        type=Path,
        default=None,
        help="calibrate the visual check on DIR (genuine/, fake/, proxy/) instead of the evals",
    )
    parser.add_argument(
        "--visual-report",
        type=Path,
        default=None,
        help="report file (default DIR/visual-calibration-report.md, with a .json beside it)",
    )
    args = parser.parse_args(argv)
    if args.visual is not None:
        from medlens.modules.verification.visual_calibration import CalibrationError

        try:
            settings = VerificationSettings()
            result = evaluate_visual(
                args.visual,
                args.visual_report,
                crop=settings.pack_crop,
                quality=quality_gate(settings),
            )
        except CalibrationError as exc:
            sys.stderr.write(f"visual calibration: {exc}\n")
            return 2
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    live = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    verification = VerificationSettings()
    if not args.skip_scans:
        from medlens.core.config import SettingsError, get_settings

        # No configured environment (CI, the worker image): the defaults.
        with contextlib.suppress(SettingsError):
            verification = get_settings().verification
    register_check = (
        verification.register_check_scoring
        if args.register_check_scoring is None
        else args.register_check_scoring
    )
    barcode_check = (
        verification.barcode_check_scoring
        if args.barcode_check_scoring is None
        else args.barcode_check_scoring
    )
    scans, scan_cost = (
        ({"skipped": "--skip-scans"}, Decimal(0))
        if args.skip_scans
        else evaluate_scans(
            live,
            register_check=register_check,
            barcode_check=barcode_check,
            ocr_mode=verification.ocr_mode,
        )
    )
    assistant, assistant_cost = (
        ({"skipped": "--skip-assistant"}, Decimal(0))
        if args.skip_assistant
        else asyncio.run(evaluate_assistant(live, args.questions))
    )
    report = {
        "models": "live (GEMINI_API_KEY)" if live else "stand-ins (no API key)",
        "scans": scans,
        "assistant": assistant,
        "total_cost_usd": str(scan_cost + assistant_cost),
    }
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0 if args.skip_scans or scans["accuracy"] >= args.min_accuracy else 1


if __name__ == "__main__":
    raise SystemExit(main())
