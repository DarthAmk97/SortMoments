"""Supported image format discovery, Unicode-safe I/O, and file copy helpers."""

from __future__ import annotations

import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger("sortmoments.formats")

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif", ".jxl"}
)
EXCLUDED_DIRS: frozenset[str] = frozenset(
    {"face_detection_output", "all_images_processed", "__pycache__", ".git"}
)


def register_optional_image_plugins() -> dict[str, bool]:
    """Register optional Pillow openers (HEIC/HEIF and JPEG-XL) idempotently."""
    status = {"pillow_heif": False, "pillow_jxl": False}

    try:
        import pillow_heif

        if hasattr(pillow_heif, "register_heif_opener"):
            pillow_heif.register_heif_opener()
            status["pillow_heif"] = True
    except Exception as exc:
        logger.debug("Optional pillow_heif plugin unavailable: %s", exc)

    try:
        import pillow_jxl  # noqa: F401

        status["pillow_jxl"] = True
    except Exception as exc:
        logger.debug("Optional pillow_jxl plugin unavailable: %s", exc)

    return status


def iter_image_files(
    input_folder: str | os.PathLike[str],
    *,
    recursive: bool = True,
) -> list[Path]:
    """Return supported image paths in deterministic sorted order.

    Excludes Sort Moments output/system folders (``EXCLUDED_DIRS``), hidden
    directories starting with ``.``, and generated ``_representative_face`` crops.
    """
    root_path = Path(input_folder)
    if not root_path.is_dir():
        return []

    images: list[Path] = []
    for current_root, dirs, files in os.walk(root_path):
        if recursive:
            dirs[:] = sorted(
                d for d in dirs if d not in EXCLUDED_DIRS and not d.startswith(".")
            )
        else:
            dirs[:] = []

        current_dir = Path(current_root)
        for filename in sorted(files):
            if "_representative_face" in filename:
                continue
            candidate = current_dir / filename
            if candidate.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(candidate)

    return sorted(images, key=lambda p: (p.as_posix().casefold(), p.as_posix()))


def scan_folder_summary(
    input_folder: str | os.PathLike[str],
    *,
    recursive: bool = True,
) -> dict[str, Any]:
    """Summarize image counts, subfolder distribution, and extensions in a folder."""
    root_path = Path(input_folder)
    if not root_path.is_dir():
        return {
            "total_images": 0,
            "root_images": 0,
            "subfolder_images": 0,
            "subfolder_count": 0,
            "by_extension": {},
            "unsupported_count": 0,
        }

    root_resolved = root_path.resolve()
    total_images = 0
    root_images = 0
    subfolder_images = 0
    subfolder_parents: set[Path] = set()
    by_extension: Counter[str] = Counter()
    unsupported_count = 0

    for current_root, dirs, files in os.walk(root_path):
        if recursive:
            dirs[:] = sorted(
                d for d in dirs if d not in EXCLUDED_DIRS and not d.startswith(".")
            )
        else:
            dirs[:] = []

        current_dir = Path(current_root)
        is_root = current_dir.resolve() == root_resolved

        for filename in files:
            if "_representative_face" in filename:
                continue
            ext = Path(filename).suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                total_images += 1
                by_extension[ext] += 1
                if is_root:
                    root_images += 1
                else:
                    subfolder_images += 1
                    subfolder_parents.add(current_dir)
            elif not filename.startswith("."):
                unsupported_count += 1

    return {
        "total_images": total_images,
        "root_images": root_images,
        "subfolder_images": subfolder_images,
        "subfolder_count": len(subfolder_parents),
        "by_extension": dict(sorted(by_extension.items())),
        "unsupported_count": unsupported_count,
    }


def load_image_rgb(image_path: str | os.PathLike[str]) -> Optional[np.ndarray]:
    """Load an image as an EXIF-oriented RGB uint8 numpy array.

    Supports Unicode Windows paths and JPG, PNG, BMP, WebP, HEIC/HEIF, and JXL.
    """
    path = Path(image_path)
    if not path.is_file():
        return None

    register_optional_image_plugins()

    try:
        with Image.open(path) as img:
            try:
                img = ImageOps.exif_transpose(img)
            except Exception as exc:
                logger.debug("EXIF transpose skipped for %s: %s", path, exc)
                img.load()

            if img.mode == "P" and "transparency" in img.info:
                img = img.convert("RGBA").convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")

            rgb = np.asarray(img, dtype=np.uint8)
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
                return None
            return np.ascontiguousarray(rgb)
    except Exception as exc:
        logger.warning("Failed to load image %s: %s", path, exc)
        return None


def load_image_bgr(
    image_path: str | os.PathLike[str],
    max_size: int = 1920,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """Load an image as BGR and optionally downsample for face detection.

    Returns ``(processed_bgr, original_bgr, scale_factor)``.
    """
    rgb = load_image_rgb(image_path)
    if rgb is None:
        return None, None, 1.0

    original = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = original.shape[:2]
    if h == 0 or w == 0:
        return None, None, 1.0

    scale = 1.0
    if max_size and max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        processed = cv2.resize(original, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        processed = original.copy()

    return processed, original, scale


def save_image_bgr(
    output_path: str | os.PathLike[str],
    bgr_img: np.ndarray,
    *,
    quality: int = 92,
) -> bool:
    """Save a BGR numpy array in a Unicode-path-safe manner via ``cv2.imencode``."""
    if bgr_img is None or getattr(bgr_img, "size", 0) == 0:
        return False

    out_path = Path(output_path)
    ext = out_path.suffix.lower() or ".jpg"
    params: list[int] = []
    if ext in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    elif ext == ".webp":
        params = [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)]

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(ext, bgr_img, params)
        if not ok:
            logger.warning("Failed to encode image for %s", out_path)
            return False
        out_path.write_bytes(encoded.tobytes())
        return True
    except Exception as exc:
        logger.warning("Failed to write image %s: %s", out_path, exc)
        return False


def copy_unique(
    src: str | os.PathLike[str],
    destination_dir: str | os.PathLike[str],
) -> Optional[Path]:
    """Copy ``src`` into ``destination_dir`` without overwriting existing files.

    Filename collisions are deduplicated as ``stem_2.ext``, ``stem_3.ext``, etc.
    """
    if not src:
        return None
    src_path = Path(src)
    if not src_path.is_file():
        return None

    dest_dir = Path(destination_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    destination = dest_dir / src_path.name
    if destination.exists():
        try:
            if destination.resolve() == src_path.resolve():
                return destination
        except OSError:
            pass

        stem, suffix = src_path.stem, src_path.suffix
        counter = 2
        while destination.exists():
            destination = dest_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    shutil.copy2(src_path, destination)
    return destination
