"""
Thread-safe EXIF-aware, stride-safe image loading and asynchronous folder scanning.
Supports JPG, PNG, BMP, WebP, HEIC/HEIF, and JPEG XL (.jxl).
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from PyQt6.QtCore import QObject, QRunnable, QSize, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap

LOGGER = logging.getLogger("sortmoments.ui")

_FALLBACK_IMAGE_EXTENSIONS = frozenset({
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".heic",
    ".heif",
    ".jxl",
})

_FALLBACK_EXCLUDED_DIRS = frozenset({
    "face_detection_output",
    "all_images_processed",
    "__pycache__",
    ".git",
    ".venv",
    "venv",
})


def _fallback_register_optional_image_plugins() -> dict[str, bool]:
    """Register optional Pillow plugins (HEIC/HEIF and JXL) safely."""
    status = {"heif": False, "jxl": False}
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        status["heif"] = True
    except Exception:
        pass

    try:
        import pillow_jxl  # noqa: F401

        status["jxl"] = True
    except Exception:
        pass
    return status


def _fallback_iter_image_files(input_folder: str | os.PathLike[str], recursive: bool = True) -> list[Path]:
    """Fallback recursive image discovery matching sortmoments.formats contract."""
    root_path = Path(input_folder)
    if not root_path.is_dir():
        return []

    found: list[Path] = []
    if recursive:
        for current_root, dirs, files in os.walk(root_path):
            dirs[:] = sorted(
                d for d in dirs if d not in _FALLBACK_EXCLUDED_DIRS and not d.startswith(".")
            )
            for fname in sorted(files):
                if "_representative_face" in fname:
                    continue
                p = Path(current_root) / fname
                if p.suffix.lower() in _FALLBACK_IMAGE_EXTENSIONS:
                    found.append(p)
    else:
        for entry in sorted(root_path.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_file() and "_representative_face" not in entry.name:
                if entry.suffix.lower() in _FALLBACK_IMAGE_EXTENSIONS:
                    found.append(entry)
    return found


def _fallback_scan_folder_summary(
    input_folder: str | os.PathLike[str],
    recursive: bool = True,
) -> dict[str, Any]:
    """Fallback folder summary matching sortmoments.formats.scan_folder_summary."""
    root_path = Path(input_folder).resolve()
    by_extension: dict[str, int] = {}
    root_images = 0
    subfolder_images = 0
    subfolders_with_images: set[Path] = set()
    unsupported_count = 0

    if not root_path.is_dir():
        return {
            "total_images": 0,
            "root_images": 0,
            "subfolder_images": 0,
            "subfolder_count": 0,
            "by_extension": {},
            "unsupported_count": 0,
        }

    def _inspect_dir(current_root: Path, files: list[str]) -> None:
        nonlocal root_images, subfolder_images, unsupported_count
        is_root = current_root.resolve() == root_path
        for fname in files:
            if "_representative_face" in fname or fname.startswith("."):
                continue
            ext = Path(fname).suffix.lower()
            if ext in _FALLBACK_IMAGE_EXTENSIONS:
                by_extension[ext] = by_extension.get(ext, 0) + 1
                if is_root:
                    root_images += 1
                else:
                    subfolder_images += 1
                    subfolders_with_images.add(current_root.resolve())
            elif ext:
                unsupported_count += 1

    if recursive:
        for current_root_str, dirs, files in os.walk(root_path):
            dirs[:] = sorted(
                d for d in dirs if d not in _FALLBACK_EXCLUDED_DIRS and not d.startswith(".")
            )
            _inspect_dir(Path(current_root_str), files)
    else:
        files = [p.name for p in root_path.iterdir() if p.is_file()]
        _inspect_dir(root_path, files)

    total_images = root_images + subfolder_images
    return {
        "total_images": total_images,
        "root_images": root_images,
        "subfolder_images": subfolder_images,
        "subfolder_count": len(subfolders_with_images),
        "by_extension": by_extension,
        "unsupported_count": unsupported_count,
    }


try:
    from sortmoments.formats import (
        EXCLUDED_DIRS,
        IMAGE_EXTENSIONS,
        iter_image_files,
        register_optional_image_plugins,
        scan_folder_summary,
    )
except ImportError:
    EXCLUDED_DIRS = _FALLBACK_EXCLUDED_DIRS
    IMAGE_EXTENSIONS = _FALLBACK_IMAGE_EXTENSIONS
    register_optional_image_plugins = _fallback_register_optional_image_plugins
    iter_image_files = _fallback_iter_image_files
    scan_folder_summary = _fallback_scan_folder_summary


_PLUGIN_LOCK = threading.Lock()
_PLUGINS_REGISTERED = False


def ensure_image_plugins_registered() -> None:
    """Register optional HEIF/JXL Pillow plugins once in a thread-safe manner."""
    global _PLUGINS_REGISTERED
    if _PLUGINS_REGISTERED:
        return
    with _PLUGIN_LOCK:
        if not _PLUGINS_REGISTERED:
            try:
                register_optional_image_plugins()
            except Exception as exc:
                LOGGER.warning("Optional image plugin registration warning: %s", exc)
            _PLUGINS_REGISTERED = True


def _normalize_target_size(target_size: tuple[int, int] | QSize | int | None) -> tuple[int, int] | None:
    if target_size is None:
        return None
    if isinstance(target_size, QSize):
        return int(target_size.width()), int(target_size.height())
    if isinstance(target_size, int):
        val = int(target_size)
        return val, val
    return int(target_size[0]), int(target_size[1])


def load_qimage(
    path: str | os.PathLike[str],
    target_size: tuple[int, int] | QSize | int | None = None,
    crop_square: bool = False,
    crop_to_fill: bool = False,
) -> QImage:
    """Load an image into a stride-safe, EXIF-transposed QImage.

    Uses Pillow + registered HEIF/JXL plugins, applies EXIF orientation via
    ``ImageOps.exif_transpose()``, optionally crops/resizes in a single pass,
    and passes explicit ``bytesPerLine`` (``w * 3`` or ``w * 4``) plus ``.copy()``
    to prevent Windows odd-width access violations and double-scaling blur.
    """
    ensure_image_plugins_registered()
    norm_size = _normalize_target_size(target_size)
    if norm_size is not None and (norm_size[0] <= 0 or norm_size[1] <= 0):
        return QImage()

    file_path = str(path)
    try:
        with Image.open(file_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img is None:
                img = raw_img

            if crop_square:
                if norm_size is None:
                    w, h = img.size
                    side = min(w, h)
                    left = (w - side) // 2
                    top = (h - side) // 2
                    img = img.crop((left, top, left + side, top + side))
                else:
                    side = min(norm_size[0], norm_size[1])
                    img = ImageOps.fit(
                        img,
                        (side, side),
                        method=Image.Resampling.LANCZOS,
                        centering=(0.5, 0.5),
                    )
            elif crop_to_fill and norm_size is not None:
                img = ImageOps.fit(
                    img,
                    norm_size,
                    method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.5),
                )
            elif norm_size is not None:
                tw, th = norm_size
                w, h = img.size
                if w > tw or h > th:
                    if img is raw_img:
                        img = img.copy()
                    img.thumbnail((tw, th), Image.Resampling.LANCZOS)

            has_alpha = img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            )

            if has_alpha:
                if img.mode != "RGBA":
                    img = img.convert("RGBA")
                w, h = img.size
                raw_bytes = img.tobytes("raw", "RGBA")
                qimg = QImage(raw_bytes, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
            else:
                if img.mode != "RGB":
                    img = img.convert("RGB")
                w, h = img.size
                raw_bytes = img.tobytes("raw", "RGB")
                qimg = QImage(raw_bytes, w, h, w * 3, QImage.Format.Format_RGB888).copy()

            return qimg
    except Exception as exc:
        LOGGER.warning("Failed to load image %s: %s", file_path, exc)
        return QImage()


def load_qpixmap(
    path: str | os.PathLike[str],
    target_size: tuple[int, int] | QSize | int | None = None,
    crop_square: bool = False,
    crop_to_fill: bool = False,
) -> QPixmap:
    """Load an image into a QPixmap on the UI thread via stride-safe load_qimage."""
    qimage = load_qimage(
        path,
        target_size=target_size,
        crop_square=crop_square,
        crop_to_fill=crop_to_fill,
    )
    if qimage.isNull():
        return QPixmap()
    return QPixmap.fromImage(qimage)


def get_image_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Return lightweight EXIF-oriented dimensions, format label, and byte size."""
    ensure_image_plugins_registered()
    p = Path(path)
    meta: dict[str, Any] = {
        "width": 0,
        "height": 0,
        "format": p.suffix.lstrip(".").upper() or "IMAGE",
        "size_bytes": 0,
        "extension": p.suffix.lower(),
    }
    try:
        meta["size_bytes"] = p.stat().st_size
    except OSError:
        pass

    try:
        with Image.open(str(p)) as img:
            w, h = img.size
            try:
                exif = img.getexif()
                orientation = exif.get(274, 1) if exif else 1
                if orientation in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:
                pass
            meta["width"] = int(w)
            meta["height"] = int(h)
            if img.format:
                meta["format"] = str(img.format).upper()
    except Exception:
        pass
    return meta


class WorkerSignals(QObject):
    """Signals emitted by ThumbnailWorker."""

    result = pyqtSignal(str, QImage)
    result_with_gen = pyqtSignal(int, str, QImage)


class ThumbnailWorker(QRunnable):
    """Background runnable that decodes and crops thumbnails safely off the UI thread."""

    def __init__(
        self,
        image_path: str,
        target_size: tuple[int, int] | QSize | int = (168, 168),
        crop_square: bool = True,
        crop_to_fill: bool = False,
        generation: int = 0,
    ) -> None:
        super().__init__()
        self.image_path = str(image_path)
        self.target_size = target_size
        self.crop_square = crop_square
        self.crop_to_fill = crop_to_fill
        self.generation = generation
        self.signals = WorkerSignals()

    def run(self) -> None:
        qimage = load_qimage(
            self.image_path,
            target_size=self.target_size,
            crop_square=self.crop_square,
            crop_to_fill=self.crop_to_fill,
        )
        try:
            self.signals.result.emit(self.image_path, qimage)
            self.signals.result_with_gen.emit(self.generation, self.image_path, qimage)
        except RuntimeError:
            pass


class FolderScanWorker(QThread):
    """Asynchronous recursive folder scanner so large nested folders never freeze the UI."""

    scan_complete = pyqtSignal(str, dict)
    scan_error = pyqtSignal(str, str)

    def __init__(self, folder_path: str, recursive: bool = True, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.folder_path = str(folder_path)
        self.recursive = bool(recursive)
        self._cancelled = False

    def cancel(self) -> None:
        """Mark the scan as cancelled so stale results are not emitted."""
        self._cancelled = True

    def run(self) -> None:
        try:
            if self._cancelled:
                return
            summary = scan_folder_summary(self.folder_path, recursive=self.recursive)
            if not self._cancelled:
                self.scan_complete.emit(self.folder_path, dict(summary))
        except Exception as exc:
            if not self._cancelled:
                LOGGER.warning("Folder scan failed for %s: %s", self.folder_path, exc)
                self.scan_error.emit(self.folder_path, str(exc))
