"""The visual-check calibration harness (verification/visual_calibration.py), on a tiny set of
placeholder files and a stand-in embedder: no pack photos are used, downloaded or generated."""

from pathlib import Path

import pytest

from medlens.modules.verification.visual_calibration import (
    CURRENT_MATCH,
    CalibrationError,
    discover,
    recommend,
    render,
    score,
    summarize,
)

# Placeholder "images": their bytes name a point on a circle, so the stand-in embedder turns
# them into vectors with known cosine similarities (cos of the angle between them).
ANGLES = {
    "genuine": {"g1.jpg": 0, "g2.jpg": 10, "g3.jpg": 20},
    "fake": {"f1.jpg": 60, "f2.jpg": 80},
    "proxy": {"p1.jpg": 40},
}


def stand_in_embed(data: bytes) -> tuple[list[float], bool]:
    import math

    angle = math.radians(float(data.decode()))
    return [math.cos(angle), math.sin(angle)], not data.startswith(b"8")


def make_set(root: Path, angles: dict[str, dict[str, int]] = ANGLES) -> Path:
    for label, files in angles.items():
        (root / label).mkdir(parents=True, exist_ok=True)
        for name, angle in files.items():
            (root / label / name).write_bytes(str(angle).encode())
    return root


def test_scores_follow_the_similarity_to_the_genuine_photos(tmp_path: Path) -> None:
    samples = score(discover(make_set(tmp_path / "pack")), stand_in_embed)
    by_name = {sample.path.name: sample for sample in samples}

    # Leave one out: g1 against g2 (10 degrees) is its best; f1 against g3 is 40 degrees.
    assert by_name["g1.jpg"].score == pytest.approx(0.9848, abs=1e-4)
    assert by_name["f1.jpg"].score == pytest.approx(0.766, abs=1e-3)
    assert by_name["p1.jpg"].score == pytest.approx(0.9397, abs=1e-4)
    assert by_name["f2.jpg"].pack_detected is False  # flagged by the embedder


def test_summary_distributions_rates_sweep_and_advice(tmp_path: Path) -> None:
    samples = score(discover(make_set(tmp_path / "pack")), stand_in_embed)

    summary = summarize(samples)

    genuine = summary["distributions"]["genuine"]  # type: ignore[index]
    current = summary["current_thresholds"]
    recommended = summary["recommended"]
    assert genuine["n"] == 3
    assert genuine["min"] <= genuine["median"] <= genuine["max"]
    assert sum(bucket["count"] for bucket in genuine["histogram"]) == 3
    # The proxy scores 0.94, above 0.85: one of three non-genuine photos is accepted.
    assert current["false_accept_rate"] == pytest.approx(1 / 3, abs=1e-3)  # type: ignore[index]
    assert current["false_reject_rate"] == 0.0  # type: ignore[index]
    assert summary["pack_not_detected"] == 1
    assert len(summary["sweep"]) == 60  # type: ignore[arg-type]
    # Favouring false rejects: the match threshold sits above every non-genuine score.
    assert recommended["match"] > 0.9397  # type: ignore[index]
    assert recommended["false_accept_rate"] == 0.0  # type: ignore[index]
    assert recommended["mismatch"] < recommended["match"]  # type: ignore[index]
    assert summary["warnings"]  # three photos per class is far too few


def test_the_report_lists_everything(tmp_path: Path) -> None:
    samples = score(discover(make_set(tmp_path / "pack")), stand_in_embed)

    report = render(summarize(samples), samples)

    assert "# Visual check calibration" in report
    assert f"match {CURRENT_MATCH}" in report
    assert "| genuine | 3 |" in report
    assert "## Recommendation" in report
    assert "p1.jpg" in report
    assert "Production thresholds are unchanged" in report


def test_one_folder_per_product_and_a_reference_folder(tmp_path: Path) -> None:
    make_set(tmp_path / "set" / "augmentin")
    other = make_set(tmp_path / "set" / "coartem", {"genuine": {"g.jpg": 0}, "fake": {},
                                                     "proxy": {}})  # fmt: skip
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
    root = make_set(tmp_path / "pack", {"genuine": {"a.jpg": 0}, "fake": {"f.jpg": 50},
                                        "proxy": {"p.jpg": 30}})  # fmt: skip

    with pytest.raises(CalibrationError, match="at least two genuine photos"):
        discover(root)


def test_the_advice_tolerates_a_set_false_accept_budget() -> None:
    advice = recommend([0.95, 0.93, 0.9, 0.7], [0.92, 0.6, 0.5, 0.4], max_false_accept=0.25)

    assert advice["match"] == pytest.approx(0.61)
    assert advice["false_accept_rate"] == 0.25


# ------------------------------------------------------------------------- scripts/eval.py --visual
def eval_script():  # type: ignore[no-untyped-def]
    import importlib.util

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
    assert result["recommended"]["match"] > 0.9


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
