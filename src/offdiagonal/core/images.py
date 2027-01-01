"""Reads the images of an image classifier and works out what the map and the rules need.

The files come from outside, and picture decoders are complicated, so only the worker process may
load this module. Everything else uses the small copies that it makes: new pictures, without the
camera's notes or anything else that was in the file.

There is no trained model here. Pictures are compared by their colours, their layout and the
direction of their edges, so the map puts together what looks alike, not what means the same.
"""

# scikit-learn ships without full type information, so its results are unknown to pyright.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

import hashlib
import io
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from sklearn.decomposition import TruncatedSVD

from offdiagonal.core.folders import allowed_folders, find_allowed_image
from offdiagonal.core.reading import count

# The common ones. TIFF and the rest have decoders with a long list of past holes.
FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "GIF")
MAX_BYTES = 20_000_000
MAX_PIXELS = 40_000_000  # a small file can unpack to billions
WORK_SIZE = 256  # every picture is measured at most this large, so that size doesn't matter
THUMB_SIZE = 128
SMALL_THUMB = 96  # tiny pictures are enlarged to about this, or nobody can see anything
ORIENTATION = 0x0112  # where a camera notes that it was held sideways
BACKGROUND = (128, 128, 128)  # behind transparent parts, so that black and white both show
GREY_TOLERANCE = 8  # compression adds a little colour to a grey picture
THREADS = 4
DIMENSIONS = 50
REPORT_EVERY = 200

type Problem = Literal["not found", "unreadable"]


class ImageError(ValueError):
    """The picture can't be used."""


@dataclass(frozen=True)
class Picture:
    key: str  # the same for two files that show exactly the same picture
    measures: dict[str, float | int | bool]
    thumb: bytes  # a JPEG
    blocks: tuple[NDArray[np.float32], ...]  # layout, colours, edges


@dataclass(frozen=True)
class Loaded:
    kept: list[int]  # places of the rows whose picture could be used
    columns: dict[str, list[Any]]  # new columns, for the kept rows only
    thumbs: list[bytes]
    blocks: tuple[NDArray[np.float32], ...]
    warnings: list[str]


def load_images(
    names: Sequence[str], folder: Path, progress: Callable[[float], None] = lambda _: None
) -> Loaded:
    """Read every picture. Rows whose picture can't be used are left out, with a warning."""
    roots = allowed_folders()

    def load(name: str) -> Picture | Problem:
        path = find_allowed_image(name, folder, roots)
        if path is None:
            return "not found"
        try:
            with path.open("rb") as file:
                return read_image(file.read(MAX_BYTES + 1))
        except (OSError, ImageError):
            return "unreadable"

    kept: list[int] = []
    pictures: list[Picture] = []
    problems: Counter[str] = Counter()
    with ThreadPoolExecutor(THREADS) as pool:  # decoding doesn't hold up other Python code
        for row, found in enumerate(pool.map(load, names)):
            if isinstance(found, Picture):
                kept.append(row)
                pictures.append(found)
            else:
                problems[found] += 1
            if row % REPORT_EVERY == 0:
                progress(row / len(names))

    warnings: list[str] = []
    if n := problems["not found"]:
        # One message for both, or it would tell which files exist outside the allowed folders.
        warnings.append(
            f"Left out {count(n, 'row')} whose image was not found, or is outside the allowed "
            "folders. A path in the file counts from the folder that the file is in."
        )
    if n := problems["unreadable"]:
        warnings.append(
            f"Left out {count(n, 'row')} whose image is damaged, too large or not a JPEG, PNG, "
            "WebP, BMP or GIF."
        )
    if not pictures:
        return Loaded([], {}, [], (), warnings)
    columns: dict[str, list[Any]] = {"image_key": [picture.key for picture in pictures]}
    for name in pictures[0].measures:
        columns[f"image.{name}"] = [picture.measures[name] for picture in pictures]
    blocks = tuple(
        np.stack([picture.blocks[n] for picture in pictures])
        for n in range(len(pictures[0].blocks))
    )
    return Loaded(kept, columns, [picture.thumb for picture in pictures], blocks, warnings)


def read_image(data: bytes) -> Picture:
    """Decode one picture and measure it. Raises only ImageError, or MemoryError."""
    if len(data) > MAX_BYTES:
        raise ImageError("The file is too large")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            width, height = image.size  # known before anything is unpacked
            if width * height > MAX_PIXELS:
                raise ImageError("The picture has too many pixels")
            image.draft("RGB", (2 * WORK_SIZE, 2 * WORK_SIZE))  # JPEG can unpack a smaller one
            sideways = image.getexif().get(ORIENTATION, 1) in (5, 6, 7, 8)
            upright = ImageOps.exif_transpose(image)
            small = _to_rgb(upright)
            small.thumbnail((WORK_SIZE, WORK_SIZE))
            # Only the pixels. The picture itself still carries the notes that were in the file.
            small = Image.fromarray(np.asarray(small))
        return _measure(small, *((height, width) if sideways else (width, height)))
    except (ImageError, MemoryError):
        raise
    except Exception as error:  # damaged files make the decoders raise nearly anything
        raise ImageError(f"The picture can't be read ({type(error).__name__})") from error


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode.startswith("I;16"):  # 16 bits per pixel, which convert() would cut off
        return Image.fromarray((np.asarray(image) // 257).astype(np.uint8)).convert("RGB")
    if image.mode in ("I", "F"):
        raise ImageError("The brightness has no fixed scale")
    if image.has_transparency_data:
        layer = image.convert("RGBA")
        under = Image.new("RGBA", layer.size, (*BACKGROUND, 255))
        return Image.alpha_composite(under, layer).convert("RGB")
    return image.convert("RGB")


def _measure(small: Image.Image, width: int, height: int) -> Picture:
    pixels = np.asarray(small, dtype=np.uint8)
    colour = pixels.astype(np.float32) / 255
    # As the eye weighs them.
    grey = (colour @ np.array([0.299, 0.587, 0.114])).astype(np.float32)
    high, low = colour.max(axis=2), colour.min(axis=2)
    spread = pixels.max(axis=2).astype(np.int16) - pixels.min(axis=2)
    measures: dict[str, float | int | bool] = {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 4),
        "brightness": round(float(grey.mean()), 4),
        "contrast": round(float(grey.std()), 4),
        "saturation": round(float(((high - low) / np.maximum(high, 1e-6)).mean()), 4),
        "sharpness": round(_sharpness(grey), 4),
        "is_grey": bool(np.mean(spread <= GREY_TOLERANCE) > 0.99),
    }
    key = hashlib.sha256(f"{small.size}".encode() + pixels.tobytes()).hexdigest()
    return Picture(
        key, measures, _thumbnail(small), (_layout(small), _colours(pixels), _edges(small))
    )


def _sharpness(grey: NDArray[np.float32]) -> float:
    """How much a pixel differs from the mean of its neighbours. Low for a blurred picture."""
    if min(grey.shape) < 3:
        return 0.0
    around = (grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]) / 4
    return float(np.abs(grey[1:-1, 1:-1] - around).mean())


def _thumbnail(small: Image.Image) -> bytes:
    size = max(small.size)
    if size < SMALL_THUMB:
        # Whole steps without smoothing, so that each pixel stays a clean square.
        times = -(-SMALL_THUMB // size)
        thumb = small.resize((small.width * times, small.height * times), Image.Resampling.NEAREST)
    else:
        thumb = small.copy()
    thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
    file = io.BytesIO()
    thumb.save(file, "JPEG", quality=80)
    return file.getvalue()


def _layout(small: Image.Image) -> NDArray[np.float32]:
    """Which colour is where, on a grid of 8 by 8."""
    grid = small.resize((8, 8), Image.Resampling.BOX)
    return (np.asarray(grid).ravel() / 255).astype(np.float32)


def _colours(pixels: NDArray[np.uint8]) -> NDArray[np.float32]:
    """How common each of 64 colours is, wherever it is."""
    red, green, blue = (pixels[..., n].astype(np.int64) // 64 for n in range(3))
    counts = np.bincount((16 * red + 4 * green + blue).ravel(), minlength=64)
    return np.sqrt(counts / counts.sum()).astype(np.float32)


def _edges(small: Image.Image) -> NDArray[np.float32]:
    """In which of 8 directions the edges run, in each of 4 by 4 parts of the picture."""
    grey = np.asarray(small.convert("L").resize((64, 64)), dtype=np.float32) / 255
    down, across = np.gradient(grey)
    strength = np.hypot(down, across)
    direction = (np.arctan2(down, across) % np.pi / np.pi * 8).astype(np.int64) % 8
    rows, columns = np.indices(grey.shape) // 16
    place = (32 * rows + 8 * columns + direction).ravel()
    found = np.bincount(place, weights=strength.ravel(), minlength=128)
    return (found / (np.linalg.norm(found) + 1e-3)).astype(np.float32)


def embed_images(blocks: Sequence[NDArray[np.float32]], seed: int) -> NDArray[np.float32]:
    """Turn the measurements into one vector per picture, so that pictures that look alike are near.

    Each of the three kinds counts as much as the others, whatever its number of values. Like the
    vectors of texts, these know nothing about labels or errors.
    """
    scaled: list[NDArray[np.float32]] = []
    for block in blocks:
        centred = block - block.mean(axis=0)
        size = float(np.sqrt((centred**2).sum(axis=1).mean()))
        scaled.append(centred / size if size > 1e-6 else centred)
    together = np.concatenate(scaled, axis=1)
    dimensions = min(DIMENSIONS, *together.shape)
    with np.errstate(invalid="ignore"):  # scikit-learn divides by zero if all are the same
        vectors = TruncatedSVD(dimensions, random_state=seed).fit_transform(together)
    return np.asarray(vectors, dtype=np.float32)
