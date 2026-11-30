"""Cropping the pack before the visual check embeds a photo (verification/pack_crop.py).

The pictures are placeholders drawn here (plain shapes on plain backgrounds), not pack photos.
"""

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from medlens.modules.verification.pack_crop import (
    CROP_VERSION,
    crop_pack,
    visual_embedding,
    visual_model_version,
)


def placeholder(
    size: tuple[int, int] = (1200, 900),
    box: tuple[int, int, int, int] | None = (300, 200, 900, 700),
    background: tuple[int, int, int] = (235, 235, 230),
) -> bytes:
    """A light background with, optionally, a dark-edged coloured block standing for a pack."""
    picture = Image.new("RGB", size, background)
    if box is not None:
        draw = ImageDraw.Draw(picture)
        draw.rectangle(box, fill=(40, 90, 170), outline=(10, 10, 10), width=6)
        draw.text((box[0] + 40, box[1] + 40), "PLACEHOLDER", fill=(255, 255, 255))
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def size_of(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as opened:
        return opened.size


def test_a_pack_on_a_plain_background_is_cropped() -> None:
    crop = crop_pack(placeholder())

    assert crop.detected
    assert crop.reason is None
    assert crop.box is not None
    left, top, right, bottom = crop.box
    # The block is 300-900 x 200-700; the crop keeps all of it plus a small margin (3% and
    # the few pixels edge detection widens it by), never much more.
    assert 240 <= left <= 300
    assert 140 <= top <= 200
    assert 900 <= right <= 960
    assert 700 <= bottom <= 760
    assert size_of(crop.image) == (right - left, bottom - top)
    assert crop.as_json() == {"pack_detected": True, "no_pack_reason": None}


def test_large_photos_are_detected_downscaled_and_cropped_at_full_size() -> None:
    crop = crop_pack(placeholder(size=(4000, 3000), box=(1000, 700, 3000, 2300)))

    assert crop.detected
    assert crop.box is not None
    left, _, right, _ = crop.box
    assert abs(left - 1000) < 120
    assert abs(right - 3000) < 120
    assert size_of(crop.image)[0] > 1800  # cut from the original, not the detection copy


def test_no_pack_found_falls_back_to_the_full_image() -> None:
    original = placeholder(box=None)

    crop = crop_pack(original)

    assert not crop.detected
    assert crop.reason == "no_pack_boundary"
    assert crop.image == original  # the full image, unchanged
    assert crop.as_json() == {"pack_detected": False, "no_pack_reason": "no_pack_boundary"}


def test_a_busy_frame_has_no_pack_boundary() -> None:
    noise = np.random.default_rng(7).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(noise).save(buffer, format="PNG")

    crop = crop_pack(buffer.getvalue())

    assert not crop.detected
    assert crop.reason == "no_pack_boundary"


def test_a_tiny_object_is_not_taken_for_the_pack() -> None:
    crop = crop_pack(placeholder(box=(560, 420, 640, 480)))

    assert not crop.detected
    assert crop.reason == "too_small"


def test_a_thin_strip_is_not_taken_for_the_pack() -> None:
    crop = crop_pack(placeholder(size=(1600, 900), box=(50, 400, 1550, 470)))

    assert not crop.detected
    assert crop.reason == "implausible_shape"


def test_undecodable_bytes_fall_back() -> None:
    crop = crop_pack(b"not an image")

    assert (crop.detected, crop.reason, crop.image) == (False, "undecodable", b"not an image")


class RecordingEmbedder:
    model_version = "clip-test@onnx"

    def __init__(self) -> None:
        self.seen: list[bytes] = []

    def embed_image(self, image: bytes) -> list[float]:
        self.seen.append(image)
        return [float(len(image))]


@pytest.mark.parametrize("crop", [True, False])
def test_the_visual_embedding_uses_the_crop_only_when_on(crop: bool) -> None:
    embedder = RecordingEmbedder()
    photo = placeholder()

    _, cropped = visual_embedding(embedder, photo, crop=crop)

    if crop:
        assert cropped is not None
        assert cropped.detected
        assert embedder.seen == [cropped.image]
    else:
        assert cropped is None
        assert embedder.seen == [photo]


def test_cropped_and_full_photo_vectors_carry_different_versions() -> None:
    embedder = RecordingEmbedder()

    assert visual_model_version(embedder, crop=False) == "clip-test@onnx"
    assert visual_model_version(embedder, crop=True) == f"clip-test@onnx+{CROP_VERSION}"


def test_the_api_side_imports_no_image_libraries() -> None:
    """The API image has neither numpy nor OpenCV, and it imports the pipeline module (CLAUDE.md
    §6: image work runs in the worker)."""
    import subprocess
    import sys

    code = (
        "import sys; import medlens.main, medlens.modules.verification.pipeline; "
        "print(sorted({'numpy', 'cv2'} & set(sys.modules)))"
    )
    loaded = subprocess.run(  # noqa: S603 - fixed arguments: this interpreter, our own code
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()

    assert loaded == "[]"
