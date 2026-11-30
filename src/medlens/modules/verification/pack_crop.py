"""Crop the medicine pack out of a photo before it is embedded for the visual check.

Background, hands and table tops add noise to an image embedding: two photos of the same pack on
different backgrounds look less alike than they are. Reference images and scanned photos both
pass through ``crop_pack`` (the same function, the same settings), so they are compared the same
way.

Detection is deterministic and cheap (OpenCV, worker only): edges are found on a downscaled grey
copy, closed into blobs, and the largest blob's bounding box is taken as the pack if it covers a
plausible share of the frame with a plausible shape. Otherwise no pack is detected, the full
image is used, and the result says why (``reason``), so callers can flag it in results and logs.

Embeddings of cropped images are not comparable with embeddings of full photos: callers append
``CROP_VERSION`` to the embedding model version (``visual_model_version``), so vectors made with
and without cropping are never compared and the hourly backfill re-embeds old references.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

CROP_VERSION = "packcrop-v1"
NoPackReason = Literal["undecodable", "no_pack_boundary", "too_small", "implausible_shape"]

# Share of the frame the pack's bounding box must cover, its longest-to-shortest side ratio, the
# margin kept around it (share of each side) and the detection resolution (longest side).
MIN_AREA = 0.10
MAX_AREA = 0.97
MAX_ASPECT = 6.0
MARGIN = 0.03
DETECT_SIDE = 800
JPEG_QUALITY = 95


@dataclass(frozen=True, slots=True)
class PackCrop:
    image: bytes  # the cropped pack, or the original bytes when none was detected
    detected: bool
    box: tuple[int, int, int, int] | None = None  # left, top, right, bottom in the original
    reason: NoPackReason | None = None  # why no pack was detected

    def as_json(self) -> dict[str, object]:
        return {"pack_detected": self.detected, "no_pack_reason": self.reason}


class _ImageEmbedder(Protocol):
    @property
    def model_version(self) -> str: ...

    def embed_image(self, image: bytes) -> list[float]: ...


def crop_pack(data: bytes) -> PackCrop:
    """The pack cropped out of ``data`` (a JPEG or PNG), or the full image with the reason."""
    # The worker image's OpenCV and numpy: the API image has neither, and imports this module.
    import cv2
    import numpy as np

    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        return PackCrop(data, detected=False, reason="undecodable")
    height, width = decoded.shape[:2]
    scale = min(1.0, DETECT_SIDE / max(height, width))
    small = (
        cv2.resize(
            decoded, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
        if scale < 1.0
        else decoded
    )
    grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(grey, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blobs = cv2.morphologyEx(cv2.dilate(edges, kernel, iterations=2), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(blobs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return PackCrop(data, detected=False, reason="no_pack_boundary")
    x, y, box_width, box_height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    small_height, small_width = small.shape[:2]
    share = (box_width * box_height) / (small_width * small_height)
    if share > MAX_AREA:
        # Edges everywhere (a busy background, or the pack already fills the frame): no
        # boundary to crop to.
        return PackCrop(data, detected=False, reason="no_pack_boundary")
    if share < MIN_AREA:
        return PackCrop(data, detected=False, reason="too_small")
    if max(box_width, box_height) / max(1, min(box_width, box_height)) > MAX_ASPECT:
        return PackCrop(data, detected=False, reason="implausible_shape")

    pad_x, pad_y = round(box_width * MARGIN), round(box_height * MARGIN)
    left = max(0, round((x - pad_x) / scale))
    top = max(0, round((y - pad_y) / scale))
    right = min(width, round((x + box_width + pad_x) / scale))
    bottom = min(height, round((y + box_height + pad_y) / scale))
    encoded, buffer = cv2.imencode(
        ".jpg", decoded[top:bottom, left:right], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )
    if not encoded:
        return PackCrop(data, detected=False, reason="undecodable")
    return PackCrop(buffer.tobytes(), detected=True, box=(left, top, right, bottom))


def visual_model_version(embedder: _ImageEmbedder, *, crop: bool) -> str:
    """The version stored with, and compared against, visual embeddings: the model's, plus the
    cropping step when it is on (cropped and full-photo vectors are never compared)."""
    return f"{embedder.model_version}+{CROP_VERSION}" if crop else embedder.model_version


def visual_embedding(
    embedder: _ImageEmbedder, data: bytes, *, crop: bool
) -> tuple[list[float], PackCrop | None]:
    """The embedding used by the visual check, after cropping when it is on."""
    if not crop:
        return embedder.embed_image(data), None
    cropped = crop_pack(data)
    return embedder.embed_image(cropped.image), cropped
