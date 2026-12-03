"""The visual-check calibration harness (verification/visual_calibration.py, scripts/eval.py
--visual), on a tiny set of placeholder files and a stand-in embedder: no pack photos are used,
downloaded or generated."""

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import pytest

from medlens.core.config import VISUAL_MIN_GAP
from medlens.modules.verification.visual_calibration import (
    CURRENT_MATCH,
    LOOKALIKES,
    MAX_GENUINE_FULL_PENALTY,
    CalibrationError,
    discover,
    recommend,
    render,
    score,
    summarize,
)

# Placeholder "images": their bytes name an angle, so the stand-in embedder turns them into
# vectors with known cosine similarities (cos of the angle between them).
ANGLES = {
    "genuine": {"g1.jpg": 0, "g2.jpg": 10, "g3.jpg": 20},
    "fake": {"f1.jpg": 60, "f2.jpg": 80},
    "proxy": {"p1.jpg": 40},
}


def stand_in_embed(data: bytes) -> tuple[list[float], bool]:
    angle = math.radians(float(data.decode()))
    return [math.cos(angle), math.sin(angle)], not data.startswith(b"8")


def make_set(root: Path, angles: dict[str, dict[str, int]] = ANGLES) -> Path:
    for label, files in angles.items():
        (root / label).mkdir(parents=True, exist_ok=True)
        for name, angle in files.items():
            (root / label / name).write_bytes(str(angle).encode())
    return root


def scored(root: Path) -> list:  # type: ignore[type-arg]
    return score(discover(root), stand_in_embed)


def test_scores_follow_the_similarity_to_the_genuine_photos(tmp_path: Path) -> None:
    by_name = {sample.path.name: sample for sample in scored(make_set(tmp_path / "pack"))}

    # Leave one out: g1 against g2 (10 degrees) is its best; f1 against g3 is 40 degrees.
    assert by_name["g1.jpg"].score == pytest.approx(0.9848, abs=1e-4)
    assert by_name["f1.jpg"].score == pytest.approx(0.766, abs=1e-3)
    assert by_name["p1.jpg"].score == pytest.approx(0.9397, abs=1e-4)
    assert by_name["f2.jpg"].pack_detected is False  # flagged by the embedder


def test_lookalikes_are_reported_apart_and_never_set_thresholds(tmp_path: Path) -> None:
    summary = summarize(scored(make_set(tmp_path / "pack")))

    current = summary["current_thresholds"]
    recommended = summary["recommended"]
    # The lookalike scores 0.94: accepted at 0.85, but not a counterfeit false accept.
    assert current["lookalike_accept_rate"] == 1.0  # type: ignore[index]
    assert current["counterfeit_false_accept_rate"] == 0.0  # type: ignore[index]
    # Thresholds come from the fakes (best 0.77), not from the lookalike (0.94).
    assert recommended["match"] == pytest.approx(0.77)  # type: ignore[index]
    assert recommended["lookalike_accept_rate"] == 1.0  # type: ignore[index]


def test_recommended_thresholds_keep_the_gap_and_the_genuine_bound(tmp_path: Path) -> None:
    summary = summarize(scored(make_set(tmp_path / "pack")))

    recommended = summary["recommended"]
    gap = recommended["match"] - recommended["mismatch"]  # type: ignore[index]
    assert gap >= VISUAL_MIN_GAP - 1e-9
    assert recommended["genuine_full_penalty_rate"] <= MAX_GENUINE_FULL_PENALTY  # type: ignore[index]
    assert recommended["provisional"] is True  # type: ignore[index]
    assert summary["warnings"][0].startswith("every threshold is provisional")  # type: ignore[index]


def test_the_genuine_full_penalty_bound_is_two_percent() -> None:
    # 100 genuine photos: two at 0.5, the rest at 0.95; fakes at 0.7.
    genuine = [0.5, 0.5] + [0.95] * 98
    advice = recommend(genuine, [0.7], max_genuine_full_penalty=0.02)
    stricter = recommend(genuine, [0.7], max_genuine_full_penalty=0.01)

    assert MAX_GENUINE_FULL_PENALTY == 0.02
    assert advice["match"] == pytest.approx(0.71)
    assert advice["mismatch"] == pytest.approx(0.66)  # the gap caps it
    assert advice["genuine_full_penalty_rate"] == 0.02
    assert stricter["mismatch"] == pytest.approx(0.49)  # below both genuine outliers


def test_inseparable_packs_get_a_note() -> None:
    advice = recommend([0.3, 0.3, 0.95], [0.97], max_genuine_full_penalty=0.0)

    assert advice["notes"]  # every candidate gives a genuine photo the full penalty


def test_photos_the_quality_gate_rejects_are_left_out(tmp_path: Path) -> None:
    root = make_set(tmp_path / "pack")
    (root / "genuine" / "blurry.jpg").write_bytes(b"5")

    def quality(data: bytes) -> tuple[str, ...]:
        return ("BLURRY",) if data == b"5" else ()

    samples = score(discover(root), stand_in_embed, quality)
    summary = summarize(samples)

    blurry = next(sample for sample in samples if sample.path.name == "blurry.jpg")
    assert (blurry.score, blurry.retake) == (None, ("BLURRY",))
    assert summary["retake"] == {"genuine": 1, "fake": 0, "proxy": 0}
    assert summary["distributions"]["genuine"]["n"] == 3  # type: ignore[index]


def test_the_report_lists_everything(tmp_path: Path) -> None:
    samples = scored(make_set(tmp_path / "pack"))

    report = render(summarize(samples), samples)

    assert "# Visual check calibration" in report
    assert "**All thresholds are provisional**" in report
    assert f"match {CURRENT_MATCH}" in report
    assert LOOKALIKES in report
    assert "lab-confirmed" in report
    assert "## Recommendation (provisional)" in report
    assert "p1.jpg" in report


def test_one_folder_per_product_and_a_reference_folder(tmp_path: Path) -> None:
    make_set(tmp_path / "set" / "augmentin")
    other = make_set(
        tmp_path / "set" / "coartem", {"genuine": {"g.jpg": 0}, "fake": {}, "proxy": {}}
    )
    (other / "reference").mkdir()
    (other / "reference" / "r.jpg").write_bytes(b"0")

    products = discover(tmp_path / "set")
    samples = score(products, stand_in_embed)

    assert [product.name for product in products] == ["augmentin", "coartem"]
    coartem = [sample for sample in samples if sample.product == "coartem"]
    assert [(sample.label, sample.score) for sample in coartem] == [("genuine", 1.0)]


def test_a_missing_folder_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(CalibrationError, match="folder not found"):
        discover(tmp_path / "nowhere")


def test_an_empty_class_fails_clearly(tmp_path: Path) -> None:
    root = make_set(tmp_path / "pack", {"genuine": {"a.jpg": 0, "b.jpg": 5}, "fake": {"f.jpg": 50}})
    (root / "proxy").mkdir()

    with pytest.raises(CalibrationError, match="the proxy class is empty"):
        discover(root)


def test_a_folder_without_classes_fails_clearly(tmp_path: Path) -> None:
    (tmp_path / "photos").mkdir()

    with pytest.raises(CalibrationError, match="no genuine/, fake/ or proxy/"):
        discover(tmp_path / "photos")


def test_leave_one_out_needs_two_genuine_photos(tmp_path: Path) -> None:
    root = make_set(
        tmp_path / "pack", {"genuine": {"a.jpg": 0}, "fake": {"f.jpg": 50}, "proxy": {"p.jpg": 30}}
    )

    with pytest.raises(CalibrationError, match="at least two genuine photos"):
        discover(root)


# ------------------------------------------------------------------------- scripts/eval.py --visual
def eval_script() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "eval.py"
    spec = importlib.util.spec_from_file_location("eval_script", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StandInModel:
    model_version = "stand-in"

    def embed_image(self, image: bytes) -> list[float]:
        vector, _ = stand_in_embed(image)
        return vector


def test_eval_writes_the_report_without_touching_settings(tmp_path: Path) -> None:
    root = make_set(tmp_path / "photos")

    result = eval_script().evaluate_visual(root, None, crop=False, embedder=StandInModel())

    report = root / "visual-calibration-report.md"
    assert result["report"] == str(report)
    assert report.read_text().startswith("# Visual check calibration")
    assert (root / "visual-calibration-report.json").exists()
    assert result["current_thresholds"]["match"] == CURRENT_MATCH
    assert result["recommended"]["provisional"] is True


def test_eval_uses_the_production_quality_gate(tmp_path: Path) -> None:
    from medlens.core.config import VerificationSettings

    gate = eval_script().quality_gate(VerificationSettings())

    assert "TOO_SMALL" in gate(_tiny_jpeg())


def _tiny_jpeg() -> bytes:
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (40, 30), (120, 120, 120)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_eval_fails_clearly_on_a_missing_folder_or_an_empty_class(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = eval_script()
    root = make_set(tmp_path / "photos", {"genuine": {"a.jpg": 0, "b.jpg": 5}, "fake": {}})
    (root / "proxy").mkdir()

    missing = module.main(["--visual", str(tmp_path / "nowhere")])
    empty = module.main(["--visual", str(root)])

    err = capsys.readouterr().err
    assert (missing, empty) == (2, 2)
    assert "folder not found" in err
    assert "the fake class is empty" in err
