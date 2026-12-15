"""
Optimized Photo Processing Pipeline
- Uses InsightFace for unified detection + embedding (single pass)
- GPU acceleration with automatic CPU fallback
- Batch processing for improved throughput
- Parallel image loading
- Maintains all filtering logic (blur, size ratios, election system)
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from glob import glob
import hashlib
import logging
import math
import os
from pathlib import Path
import pickle
import platform
import shutil
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from . import formats
from .checkpoint import DetectionCheckpoint, compute_settings_hash, get_checkpoint_path
from .clustering import cluster_face_embeddings
from .fast_inference import (
    BatchedFaceAnalyzer,
    FastFace,
    norm_crop_fast,
    prepare_det_blob,
    resolve_model_pack_dir,
)

logger = logging.getLogger("sortmoments.pipeline")


# ============================================================================
# GPU Detection, Bundled Model Discovery, and Model Initialization
# ============================================================================

def resolve_insightface_root(model_name: str = "buffalo_l") -> Optional[str]:
    """Resolve bundled InsightFace model directory when frozen via PyInstaller.

    Supports both the standard ``insightface_models/models/<model_name>`` layout
    (returning ``insightface_models`` as ``root``) and the legacy
    ``insightface_models/<model_name>`` layout with ``.onnx`` files directly
    inside ``<model_name>``.
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return None

    models_base = Path(meipass) / "insightface_models"
    standard_dir = models_base / "models" / model_name
    if standard_dir.is_dir():
        try:
            if any(standard_dir.iterdir()):
                return str(models_base)
        except OSError:
            pass

    legacy_dir = models_base / model_name
    if legacy_dir.is_dir():
        try:
            if any(legacy_dir.glob("*.onnx")):
                return str(legacy_dir)
        except OSError:
            pass

    return None


def get_execution_providers(prefer_gpu: bool = True):
    """
    Return ONNX Runtime execution providers in priority order, cross-platform.

    Windows:
      - DirectML (DmlExecutionProvider) if available (works with most GPUs on Windows)
      - CUDA (CUDAExecutionProvider) if available
      - CPU

    macOS:
      - CoreML (CoreMLExecutionProvider) if available
      - CPU

    Linux:
      - CUDA if available
      - CPU

    Notes:
      - We only append providers that are actually available.
      - We always include CPU as last fallback.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        logger.warning("ONNX Runtime not installed, defaulting to CPU.")
        return ["CPUExecutionProvider"]

    available = ort.get_available_providers()
    system = platform.system()  # "Windows", "Darwin", "Linux"

    providers = []

    def add_if_available(name: str):
        if name in available and name not in providers:
            providers.append(name)

    if not prefer_gpu:
        return ["CPUExecutionProvider"]

    if system == "Windows":
        # Best first: CUDA (NVIDIA), then DirectML (any GPU), then CPU
        add_if_available("CUDAExecutionProvider")
        add_if_available("DmlExecutionProvider")

        if "CUDAExecutionProvider" in providers:
            logger.info("Using CUDA (NVIDIA GPU acceleration).")
        elif "DmlExecutionProvider" in providers:
            logger.info("Using DirectML (Windows GPU acceleration).")
        else:
            logger.info("No GPU provider detected on Windows; using CPU.")

    elif system == "Darwin":
        # macOS: CoreML (if installed/available), else CPU
        add_if_available("CoreMLExecutionProvider")

        if "CoreMLExecutionProvider" in providers:
            logger.info("Using CoreML (macOS acceleration).")
        else:
            logger.info("CoreML provider not available on macOS; using CPU.")

    else:
        # Linux: CUDA if present, else CPU
        add_if_available("CUDAExecutionProvider")

        if "CUDAExecutionProvider" in providers:
            logger.info("Using CUDA (Linux NVIDIA GPU acceleration).")
        else:
            logger.info("No GPU provider detected on Linux; using CPU.")

    # Always add CPU fallback
    add_if_available("CPUExecutionProvider")

    # Final sanity: if somehow empty, force CPU
    if not providers:
        providers = ["CPUExecutionProvider"]

    logger.debug("ONNX Runtime available providers: %s", available)
    logger.info("Selected execution providers (priority order): %s", providers)

    return providers


def _create_face_analysis(FaceAnalysis, model_name: str, providers: list[str]):
    """Construct InsightFace ``FaceAnalysis`` using bundled model root if present."""
    allowed_modules = ["detection", "recognition"]
    resolved = resolve_insightface_root(model_name)
    if resolved is None:
        return FaceAnalysis(name=model_name, providers=providers, allowed_modules=allowed_modules)

    resolved_path = Path(resolved)
    if (resolved_path / "models" / model_name).is_dir():
        logger.info("Using bundled InsightFace root: %s", resolved)
        return FaceAnalysis(name=model_name, root=resolved, providers=providers, allowed_modules=allowed_modules)

    if resolved_path.is_dir() and any(resolved_path.glob("*.onnx")):
        logger.info("Using legacy bundled InsightFace model dir: %s", resolved)
        return FaceAnalysis(name=str(resolved_path), providers=providers, allowed_modules=allowed_modules)

    legacy_candidate = resolved_path / model_name
    if legacy_candidate.is_dir() and any(legacy_candidate.glob("*.onnx")):
        logger.info("Using legacy bundled InsightFace model dir: %s", legacy_candidate)
        return FaceAnalysis(name=str(legacy_candidate), providers=providers, allowed_modules=allowed_modules)

    return FaceAnalysis(name=model_name, root=resolved, providers=providers, allowed_modules=allowed_modules)


def initialize_face_analyzer(det_size=(640, 640), prefer_gpu=True, model_name="buffalo_l"):
    """
    Initialize InsightFace FaceAnalysis (or BatchedFaceAnalyzer) with automatic GPU/CPU selection.

    Args:
        det_size: Detection input size (width, height). Smaller = faster but less accurate.
        prefer_gpu: Whether to prefer GPU execution providers when available.
        model_name: InsightFace model pack name.

    Returns:
        BatchedFaceAnalyzer or FaceAnalysis app instance
    """
    try:
        from insightface.app import FaceAnalysis
    except ImportError:
        raise ImportError("InsightFace not installed. Please install with: pip install insightface onnxruntime-gpu")

    # Fix tqdm compatibility issue when stdout/stderr is None (common in GUI apps)
    if sys.stdout is None or sys.stderr is None:
        try:
            import tqdm.std
            # Patch tqdm's __init__ to use a dummy file when stdout is unavailable
            original_init = tqdm.std.tqdm.__init__

            def patched_init(self, iterable=None, desc=None, total=None, leave=True,
                           file=None, ncols=None, mininterval=0.1, maxinterval=10.0,
                           miniters=None, ascii=None, disable=False, unit='it',
                           unit_scale=False, dynamic_ncols=False, smoothing=0.3,
                           bar_format=None, initial=0, position=None, postfix=None,
                           unit_divisor=1000, write_bytes=None, lock_args=None,
                           nrows=None, colour=None, delay=0, **kwargs):
                # Force file to be None to disable output
                original_init(self, iterable=iterable, desc=desc, total=total,
                            leave=leave, file=None, ncols=ncols,
                            mininterval=mininterval, maxinterval=maxinterval,
                            miniters=miniters, ascii=ascii, disable=True,
                            unit=unit, unit_scale=unit_scale,
                            dynamic_ncols=dynamic_ncols, smoothing=smoothing,
                            bar_format=bar_format, initial=initial, position=position,
                            postfix=postfix, unit_divisor=unit_divisor,
                            write_bytes=write_bytes, lock_args=lock_args,
                            nrows=nrows, colour=colour, delay=delay, **kwargs)

            tqdm.std.tqdm.__init__ = patched_init
        except Exception:
            pass

    providers = get_execution_providers(prefer_gpu=prefer_gpu)
    use_cpu_only = providers == ["CPUExecutionProvider"]

    # Prefer BatchedFaceAnalyzer when using real InsightFace models (not mocked test classes)
    is_real_insightface = getattr(FaceAnalysis, "__module__", "").startswith("insightface.")
    if is_real_insightface:
        bundled_root = resolve_insightface_root(model_name)
        model_dir = resolve_model_pack_dir(model_name, insightface_root=bundled_root)
        if model_dir is not None:
            try:
                analyzer = BatchedFaceAnalyzer(
                    model_dir,
                    providers=providers,
                    model_name=model_name,
                    det_size=det_size,
                )
                logger.info(
                    "BatchedFaceAnalyzer initialized (%s, det_size=%s, det_bs=%d, rec_bs=%d)",
                    "GPU" if analyzer.is_gpu else "CPU",
                    det_size,
                    analyzer.det_batch_size,
                    analyzer.rec_batch_size,
                )
                return analyzer
            except Exception as exc:
                logger.warning("BatchedFaceAnalyzer init failed (%s); falling back to FaceAnalysis", exc)

    try:
        app = _create_face_analysis(FaceAnalysis, model_name, providers)
        app.prepare(ctx_id=-1 if use_cpu_only else 0, det_size=det_size)
        logger.info("InsightFace initialized with detection size: %s", det_size)
        return app
    except Exception as exc:
        logger.warning("Error initializing with GPU, falling back to CPU: %s", exc)
        app = _create_face_analysis(FaceAnalysis, model_name, ["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=det_size)
        return app


# ============================================================================
# Image Loading Utilities
# ============================================================================

def load_image(image_path, max_size=1920):
    """
    Load and optionally downsample an image for processing.

    Delegates to ``sortmoments.formats.load_image_bgr`` so Unicode paths, EXIF
    orientation, and HEIC/HEIF/JXL/WebP formats are handled consistently.

    Args:
        image_path: Path to the image file
        max_size: Maximum dimension (width or height)

    Returns:
        tuple: (image_bgr, original_image_bgr, scale_factor)
    """
    return formats.load_image_bgr(image_path, max_size=max_size)


def load_images_parallel(image_paths, max_size=1920, max_workers=4):
    """
    Load multiple images in parallel using ThreadPoolExecutor.

    Args:
        image_paths: List of image file paths
        max_size: Maximum dimension for downsampling
        max_workers: Number of parallel workers

    Returns:
        dict: {path: (processed_img, original_img, scale)}
    """
    formats.register_optional_image_plugins()
    results = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_path = {
            executor.submit(load_image, path, max_size): path
            for path in image_paths
        }

        for future in as_completed(future_to_path):
            path = future_to_path[future]
            try:
                result = future.result()
                if result[0] is not None:
                    results[path] = result
            except Exception as exc:
                logger.warning("Error loading %s: %s", path, exc)

    return results


# ============================================================================
# Face Filtering Utilities
# ============================================================================

def calculate_blur_value(face_img):
    """
    Calculate blur value using Laplacian variance.
    Higher value = sharper image.
    """
    if face_img is None or face_img.size == 0:
        return 0
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def _calculate_face_quality_metrics(face_img: np.ndarray) -> tuple[float, float, float]:
    """Compute inner-face sharpness (Laplacian, Tenengrad) and luminance.

    Evaluates the central 60% of the face box (falling back to the full crop
    if the inner box is under 4px) so sharp hair, background edges, or clothing
    embroidery at bbox borders cannot mask an out-of-focus face.
    """
    if face_img is None or face_img.size == 0:
        return 0.0, 0.0, 0.0
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    y1 = max(0, int(round(0.20 * h)))
    y2 = min(h, int(round(0.80 * h)))
    x1 = max(0, int(round(0.20 * w)))
    x2 = min(w, int(round(0.80 * w)))
    inner = gray[y1:y2, x1:x2] if (y2 - y1 >= 4 and x2 - x1 >= 4) else gray
    inner_lap = float(cv2.Laplacian(inner, cv2.CV_64F).var())
    gx = cv2.Sobel(inner, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(inner, cv2.CV_64F, 0, 1, ksize=3)
    inner_ten = float(np.mean(gx * gx + gy * gy))
    mean_luma = float(np.mean(inner))
    return inner_lap, inner_ten, mean_luma


def _calculate_face_frontality(
    face: Any,
    proc_bbox: tuple[float, float, float, float],
    orig_bbox: tuple[float, float, float, float],
) -> float:
    """Compute a frontality and pitch score in ``[0.25, 1.0]`` from 5-point landmarks."""
    raw_kps = getattr(face, "kps", None)
    if raw_kps is None:
        return 1.0
    kps = np.asarray(raw_kps, dtype=np.float32)
    if kps.shape != (5, 2) or not np.all(np.isfinite(kps)):
        return 1.0

    k_cx, k_cy = float(np.mean(kps[:, 0])), float(np.mean(kps[:, 1]))
    p_cx, p_cy = 0.5 * (proc_bbox[0] + proc_bbox[2]), 0.5 * (proc_bbox[1] + proc_bbox[3])
    o_cx, o_cy = 0.5 * (orig_bbox[0] + orig_bbox[2]), 0.5 * (orig_bbox[1] + orig_bbox[3])
    bx1, by1, bx2, by2 = (
        proc_bbox
        if ((k_cx - p_cx) ** 2 + (k_cy - p_cy) ** 2) <= ((k_cx - o_cx) ** 2 + (k_cy - o_cy) ** 2)
        else orig_bbox
    )
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    le, re, nose, lm, rm = kps[0], kps[1], kps[2], kps[3], kps[4]
    ny = (kps[:, 1] - by1) / bh
    eye_y = float(0.5 * (ny[0] + ny[1]))
    nose_y = float(ny[2])
    mouth_y = float(0.5 * (ny[3] + ny[4]))
    vert_ok = (nose_y - eye_y) > 0.03 and (mouth_y - nose_y) > 0.03

    eye_lr = float(re[0] - le[0]) / bw
    d_nl = float(np.linalg.norm(nose - le))
    d_nr = float(np.linalg.norm(nose - re))
    yaw_sym = min(d_nl, d_nr) / max(1e-3, max(d_nl, d_nr))

    if not vert_ok:
        return 0.35
    if eye_lr <= 0.02:
        return 0.25

    eye_mid_y = 0.5 * float(le[1] + re[1])
    mouth_mid_y = 0.5 * float(lm[1] + rm[1])
    pitch_r = (float(nose[1]) - eye_mid_y) / max(1.0, mouth_mid_y - eye_mid_y)
    pitch_factor = 1.0 if pitch_r <= 0.55 else max(0.70, 1.0 - (pitch_r - 0.55) * 2.0)
    return max(0.25, min(1.0, min(1.0, eye_lr / 0.42) * (0.45 + 0.55 * yaw_sym) * pitch_factor))


def filter_faces(faces, image, img_area, min_face_size=80, min_confidence=0.8,
                 min_face_ratio=0.01, foreground_ratio_threshold=0.1, blur_threshold=60,
                 *, image_scale: float = 1.0, blur_mode: str = "raw_proc"):
    """
    Filter detected faces based on multiple criteria.
    Includes election system for when no faces pass strict criteria.

    Args:
        faces: List of InsightFace face objects
        image: Image (BGR) used for blur check (either original or scaled by ``image_scale``)
        img_area: Total original image area in pixels
        min_face_size: Minimum face dimension in original pixels
        min_confidence: Minimum detection confidence (0-1)
        min_face_ratio: Minimum face area relative to image
        foreground_ratio_threshold: Minimum ratio compared to largest face
        blur_threshold: Minimum Laplacian variance for inner-face sharpness (<= 0 disables quality floors)
        image_scale: Scale ratio of ``image`` relative to original image dimensions
        blur_mode: ``"raw_proc"`` (compare inner-face sharpness on ``image`` directly) or
            ``"scaled_2x"`` (scale threshold 2x for heavily downsampled images)

    Returns:
        list: Filtered face objects with additional metadata
    """
    if not faces:
        return []

    img_h, img_w = image.shape[:2]
    sc = float(image_scale) if image_scale else 1.0
    eff_blur_thresh = float(blur_threshold)
    if blur_mode == "scaled_2x" and sc < 0.75:
        eff_blur_thresh = float(blur_threshold) * 2.0
    apply_quality_floor = eff_blur_thresh > 0.0
    ten_floor = eff_blur_thresh * 11.0 if apply_quality_floor else 0.0
    smooth_lap_floor = eff_blur_thresh * 0.40 if apply_quality_floor else 0.0
    smooth_ten_floor = eff_blur_thresh * 15.0 if apply_quality_floor else 0.0
    min_luma = 15.0 if apply_quality_floor else 0.0

    # Gather face information
    face_info = []
    for face in faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if w < 10 or h < 10:
            continue
        face_area = w * h
        face_ratio = face_area / img_area
        score = face.det_score

        # Extract face region for blur check (in `image` coordinate space)
        if sc != 1.0:
            sx1 = max(0, int(round(x1 * sc)))
            sy1 = max(0, int(round(y1 * sc)))
            sx2 = min(img_w, int(round(x2 * sc)))
            sy2 = min(img_h, int(round(y2 * sc)))
        else:
            sx1 = max(0, x1)
            sy1 = max(0, y1)
            sx2 = min(img_w, x2)
            sy2 = min(img_h, y2)

        face_img = image[sy1:sy2, sx1:sx2]
        min_crop_px = 10 if sc == 1.0 else max(4, int(round(10 * sc)))
        if face_img.size == 0 or face_img.shape[0] < min_crop_px or face_img.shape[1] < min_crop_px:
            continue

        blur_value, ten_value, luma_value = _calculate_face_quality_metrics(face_img)
        frontality = _calculate_face_frontality(
            face,
            (float(sx1), float(sy1), float(sx2), float(sy2)),
            (float(x1), float(y1), float(x2), float(y2)),
        )
        if apply_quality_floor:
            passes_sharp = (
                (blur_value >= eff_blur_thresh and ten_value >= ten_floor)
                or (blur_value >= smooth_lap_floor and ten_value >= smooth_ten_floor)
            )
            passes_luma = luma_value >= min_luma
        else:
            passes_sharp = True
            passes_luma = True
        is_blurry = not passes_sharp

        # Composite score for election system
        composite_score = (
            score * 2.0 +
            face_ratio * 5.0 +
            (1.0 - int(is_blurry)) * 0.5 +
            min(blur_value / 200, 1.0)
        )

        face_info.append({
            "face": face,
            "bbox": bbox,
            "area": face_area,
            "ratio": face_ratio,
            "score": score,
            "is_blurry": is_blurry,
            "blur_value": blur_value,
            "ten_value": ten_value,
            "luma_value": luma_value,
            "passes_luma": passes_luma,
            "passes_sharp": passes_sharp,
            "frontality": frontality,
            "composite_score": composite_score,
            "embedding": face.embedding
        })

    if not face_info:
        return []

    # Sort by area (largest first)
    face_info.sort(key=lambda x: x["area"], reverse=True)
    largest_face_area = face_info[0]["area"]

    # Apply filtering criteria
    filtered_faces = []
    for info in face_info:
        x1, y1, x2, y2 = info["bbox"]
        w, h = x2 - x1, y2 - y1
        area_ratio = info["area"] / largest_face_area

        passes_filter = (
            info["ratio"] >= min_face_ratio and
            w >= min_face_size and h >= min_face_size and
            area_ratio >= foreground_ratio_threshold and
            info["score"] >= min_confidence and
            info["passes_sharp"] and
            info["passes_luma"]
        )

        info["filtered"] = not passes_filter
        if passes_filter:
            filtered_faces.append(info)

    # Election system: if no faces pass, select best quality-gated candidates
    if not filtered_faces:
        if apply_quality_floor:
            eligible_faces = [
                info for info in face_info
                if (
                    info["score"] >= min_confidence
                    and info["passes_sharp"]
                    and info["passes_luma"]
                    and (info["bbox"][2] - info["bbox"][0]) >= min_face_size
                    and (info["bbox"][3] - info["bbox"][1]) >= min_face_size
                )
            ]
        else:
            eligible_faces = face_info

        sorted_faces = sorted(eligible_faces, key=lambda x: x["composite_score"], reverse=True)
        filtered_faces = sorted_faces[:2]

        for f in filtered_faces:
            f["elected"] = True

    return filtered_faces


# ============================================================================
# Main Processing Function (Unified Detection + Embedding)
# ============================================================================

def _detect_faces_with_model(face_model, image_rgb):
    """Run a face detector/embedding model using the common InsightFace-style API."""
    if hasattr(face_model, "get"):
        return face_model.get(image_rgb)
    if callable(face_model):
        return face_model(image_rgb)
    raise TypeError("face_model must be callable or expose a .get(image_rgb) method")


def _embed_face_with_model(embedding_model, image_rgb, face):
    """Run a pluggable embedding model and return a vector for one detected face."""
    if embedding_model is None:
        return getattr(face, "embedding", None)

    if hasattr(embedding_model, "embed"):
        try:
            return embedding_model.embed(image_rgb, face)
        except TypeError:
            return embedding_model.embed(face)

    if callable(embedding_model):
        try:
            return embedding_model(image_rgb, face)
        except TypeError:
            return embedding_model(face)

    raise TypeError("embedding_model must be callable or expose an .embed(...) method")


def detect_and_embed_faces(
    input_folder,
    output_folder,
    min_face_size=50,
    min_confidence=0.7,
    min_face_ratio=0.005,
    foreground_ratio_threshold=0.05,
    blur_threshold=50,
    batch_size=16,
    max_workers=None,
    progress_callback=None,
    face_model=None,
    embedding_model=None,
    prefer_gpu=True,
    model_name="buffalo_l",
    det_size=(640, 640),
    recursive: bool = True,
    stop_event: threading.Event | None = None,
    bgr_mode: str = "true_bgr",
    blur_mode: str = "raw_proc",
    save_crops: bool = True,
    resume: bool = True,
    checkpoint_interval: int = 100,
    progress_info_callback: Optional[Callable[[dict[str, Any]], None]] = None,
):
    """
    Unified face detection and embedding using InsightFace.
    Performs detection and embedding in a single pass with GPU acceleration.

    Args:
        input_folder: Path to folder containing images
        output_folder: Path to store results
        min_face_size: Minimum face size in pixels
        min_confidence: Minimum detection confidence (0-1)
        min_face_ratio: Minimum face size relative to image
        foreground_ratio_threshold: Minimum ratio compared to largest face
        blur_threshold: Laplacian variance threshold for blur detection
        batch_size: Number of images to process in each batch
        max_workers: Number of parallel workers for image loading (None = auto)
        progress_callback: Optional callback(current, total, message)
        face_model: Optional custom detector with .get(image_rgb) or callable(image_rgb)
        embedding_model: Optional custom embedder with .embed(image_rgb, face) or callable
        prefer_gpu: Whether to prefer GPU execution providers when available
        model_name: InsightFace model pack name
        det_size: Detection input size (width, height)
        recursive: Whether to scan subdirectories recursively
        stop_event: Optional cooperative cancellation event
        bgr_mode: ``"true_bgr"`` (default, native InsightFace channel order) or ``"legacy_rgb"``
        blur_mode: Blur calibration mode forwarded to ``filter_faces``
        save_crops: When True (default), writes per-face ``.jpg`` crops and ``.pkl``
            embeddings; when False, stores embeddings in ``checkpoint.sqlite`` only
            and defers representative-face cropping to ``reorganize_by_person``.
        resume: Enable crash-safe checkpointing and resume on ``checkpoint.sqlite``
        checkpoint_interval: Number of images buffered per SQLite transaction
        progress_info_callback: Optional rich telemetry callback receiving a status dict

    Returns:
        dict: Face embeddings dictionary {face_key: {'embedding': emb, 'source_path': original_path}}
    """
    os.makedirs(output_folder, exist_ok=True)
    formats.register_optional_image_plugins()

    if stop_event is not None and stop_event.is_set():
        logger.info("Face detection cancelled before start.")
        return {}

    # Initialize InsightFace unless the caller supplies a compatible model.
    if face_model is None:
        logger.info("Initializing face detection model...")
        face_model = initialize_face_analyzer(
            det_size=det_size,
            prefer_gpu=prefer_gpu,
            model_name=model_name,
        )
    else:
        logger.info("Using caller-provided face detection model...")

    logger.info("Scanning folder: %s (recursive=%s)", input_folder, recursive)
    image_files = [
        str(p) for p in formats.iter_image_files(input_folder, recursive=recursive)
    ]

    total_images = len(image_files)
    logger.info("Found %d images to process", total_images)

    if total_images == 0:
        return {}

    embeddings_dict: dict[str, dict[str, Any]] = {}
    cancelled = False
    use_batched = isinstance(face_model, BatchedFaceAnalyzer) and embedding_model is None
    eff_batch_size = max(batch_size, face_model.det_batch_size) if use_batched else batch_size
    eff_workers = (
        int(max_workers)
        if max_workers is not None
        else (min(16, max(8, (os.cpu_count() or 6) + 4)) if use_batched else 4)
    )
    swap_rb_for_analyzer = bgr_mode == "true_bgr"

    settings_hash = compute_settings_hash(
        model_name=model_name,
        det_size=tuple(det_size),
        recursive=recursive,
        min_face_size=min_face_size,
        min_confidence=min_confidence,
        min_face_ratio=min_face_ratio,
        foreground_ratio_threshold=foreground_ratio_threshold,
        blur_threshold=blur_threshold,
    )

    ckpt: Optional[DetectionCheckpoint] = None
    pending_files = image_files
    file_stats_cache: dict[str, tuple[int, int]] = {}
    resumed_count = 0
    faces_found = 0
    processed_count = 0
    run_start_mono = time.monotonic()

    def _emit_progress(cur: int, msg: str) -> None:
        if progress_callback:
            progress_callback(cur, total_images, msg)
        if progress_info_callback:
            elapsed = max(1e-6, time.monotonic() - run_start_mono)
            newly_done = max(0, cur - resumed_count)
            rate = newly_done / elapsed if newly_done > 0 and elapsed > 0.2 else 0.0
            remaining = max(0, total_images - cur)
            eta_seconds = (remaining / rate) if rate > 0.0 else None
            progress_info_callback(
                {
                    "step": 1,
                    "substage": "detect",
                    "current": int(cur),
                    "total": int(total_images),
                    "unit": "photos",
                    "faces_found": int(faces_found),
                    "resumed_count": int(resumed_count),
                    "rate": float(rate),
                    "eta_seconds": eta_seconds,
                    "message": str(msg),
                }
            )

    def _stat_file(path_str: str) -> tuple[int, int]:
        cached = file_stats_cache.get(path_str)
        if cached is not None:
            return cached
        try:
            st = os.stat(path_str)
            val = (int(st.st_size), int(st.st_mtime_ns))
        except OSError:
            val = (0, 0)
        file_stats_cache[path_str] = val
        return val

    ckpt = DetectionCheckpoint(
        output_folder,
        settings_hash=settings_hash,
        total_images=total_images,
        input_folder=str(input_folder),
        resume=resume,
    )
    try:
        if resume and ckpt.resumed:
            processed_map = ckpt.load_processed_map()
            still_todo = []
            resumed_sources = []
            for img_path in image_files:
                prev_stat = processed_map.get(img_path)
                if prev_stat is not None and prev_stat == _stat_file(img_path):
                    resumed_sources.append(img_path)
                else:
                    still_todo.append(img_path)
            pending_files = still_todo
            resumed_count = len(resumed_sources)
            processed_count = resumed_count
            if resumed_count > 0:
                existing_records, existing_mat = ckpt.load_all_faces(
                    valid_source_paths=resumed_sources
                )
                faces_found = len(existing_records)
                for r_idx, rec in enumerate(existing_records):
                    if save_crops and rec["crop_path"] and os.path.isfile(rec["crop_path"]):
                        embeddings_dict[rec["crop_path"]] = {
                            "embedding": existing_mat[r_idx],
                            "source_path": rec["source_path"],
                        }
                    elif not save_crops:
                        key = f"{rec['source_path']}#face_{rec['face_index']}"
                        embeddings_dict[key] = {"source_path": rec["source_path"]}
                logger.info(
                    "Resumed checkpoint: %d/%d photos already scanned (%d faces)",
                    resumed_count,
                    total_images,
                    faces_found,
                )
                _emit_progress(
                    processed_count,
                    f"Resumed {resumed_count:,} / {total_images:,} scanned photos",
                )

        pending_file_rows: list[tuple[str, int, int, int, str]] = []
        pending_face_rows: list[
            tuple[str, int, float, float, float, float, float, float, float, bytes, str]
        ] = []
        pending_quality_rows: list[tuple[str, int, float]] = []
        last_flush_mono = time.monotonic()

        def _maybe_flush_checkpoint(force: bool = False) -> None:
            nonlocal last_flush_mono
            if ckpt is None or not pending_file_rows:
                return
            now = time.monotonic()
            if force or len(pending_file_rows) >= checkpoint_interval or (now - last_flush_mono) >= 3.0:
                ckpt.record_batch(pending_file_rows, pending_face_rows, pending_quality_rows)
                pending_file_rows.clear()
                pending_face_rows.clear()
                pending_quality_rows.clear()
                last_flush_mono = now

        def _record_image_result(
            img_path: str,
            img_file: str,
            original_img: Optional[np.ndarray],
            filtered_faces: list[dict[str, Any]],
            status: str,
        ) -> None:
            nonlocal faces_found
            fsize, mtime_ns = _stat_file(img_path)
            if status != "ok" or not filtered_faces or original_img is None:
                pending_file_rows.append((img_path, fsize, mtime_ns, 0, status))
                return

            image_output_folder = ""
            if save_crops:
                rel_path_hash = hashlib.md5(img_path.encode("utf-8")).hexdigest()[:8]
                image_name = f"{Path(img_file).stem}_{rel_path_hash}"
                image_output_folder = os.path.join(output_folder, image_name)
                os.makedirs(image_output_folder, exist_ok=True)

            orig_h, orig_w = original_img.shape[:2]
            face_stem = Path(img_file).stem
            kept_for_image = 0

            for i, face_info in enumerate(filtered_faces):
                emb = face_info["embedding"]
                emb_arr = np.asarray(emb, dtype=np.float32) if emb is not None else np.empty(0, dtype=np.float32)
                bbox = face_info["bbox"]
                x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                face_area = float(face_info.get("area", max(0.0, (x2 - x1) * (y2 - y1))))
                blur_val = float(face_info.get("blur_value", 0.0))
                det_score = float(face_info.get("score", 0.0))
                crop_path = ""

                if save_crops:
                    bx1, by1, bx2, by2 = int(x1), int(y1), int(x2), int(y2)
                    fw, fh = bx2 - bx1, by2 - by1
                    margin_h = int(0.4 * fh)
                    margin_w = int(0.3 * fw)
                    crop_y1 = max(0, by1 - margin_h)
                    crop_y2 = min(orig_h, by2 + margin_h)
                    crop_x1 = max(0, bx1 - margin_w)
                    crop_x2 = min(orig_w, bx2 + margin_w)
                    face_img = original_img[crop_y1:crop_y2, crop_x1:crop_x2]
                    face_filename = f"face_{i + 1}_{face_stem}.jpg"
                    face_output_path = os.path.join(image_output_folder, face_filename)
                    if not formats.save_image_bgr(face_output_path, face_img):
                        continue
                    crop_path = face_output_path
                    embeddings_dict[face_output_path] = {
                        "embedding": emb,
                        "source_path": img_path,
                    }
                else:
                    face_key = f"{img_path}#face_{i}"
                    embeddings_dict[face_key] = {"source_path": img_path}

                pending_face_rows.append(
                    (
                        img_path,
                        i,
                        x1,
                        y1,
                        x2,
                        y2,
                        face_area,
                        blur_val,
                        det_score,
                        emb_arr.tobytes(),
                        crop_path,
                    )
                )
                pending_quality_rows.append(
                    (img_path, i, float(face_info.get("frontality", 1.0)))
                )
                kept_for_image += 1
                faces_found += 1

            pending_file_rows.append((img_path, fsize, mtime_ns, kept_for_image, "ok"))

        total_pending = len(pending_files)

        if total_pending > 0 and use_batched:
            det_size_model = face_model.det_size

            def _decode_and_prep(img_path: str):
                processed_img, original_img, scale = formats.load_image_bgr(img_path, max_size=1920)
                if processed_img is None or original_img is None:
                    return img_path, None, None, 1.0, None, 1.0
                blob, det_scale = prepare_det_blob(
                    processed_img,
                    det_size=det_size_model,
                    swap_rb=swap_rb_for_analyzer,
                )
                return img_path, processed_img, original_img, scale, blob, det_scale

            max_in_flight = max(eff_batch_size, 20)
            next_submit = 0
            inflight: deque = deque()

            executor = ThreadPoolExecutor(max_workers=eff_workers)
            try:
                while next_submit < total_pending and len(inflight) < max_in_flight:
                    inflight.append(executor.submit(_decode_and_prep, pending_files[next_submit]))
                    next_submit += 1

                while inflight:
                    if stop_event is not None and stop_event.is_set():
                        logger.info("Face detection cancelled at image %d/%d", processed_count, total_images)
                        cancelled = True
                        break

                    batch_decoded = []
                    blobs = []
                    det_scales = []
                    for _ in range(min(eff_batch_size, len(inflight))):
                        fut = inflight.popleft()
                        if next_submit < total_pending and (stop_event is None or not stop_event.is_set()):
                            inflight.append(executor.submit(_decode_and_prep, pending_files[next_submit]))
                            next_submit += 1

                        try:
                            item = fut.result()
                        except Exception as exc:
                            logger.warning("Decode worker error: %s", exc)
                            item = ("", None, None, 1.0, None, 1.0)

                        batch_decoded.append(item)
                        if item[1] is not None:
                            blobs.append(item[4])
                            det_scales.append(item[5])

                    det_results_iter = iter(
                        face_model.detect_blobs_batch(np.stack(blobs, axis=0), det_scales)
                        if blobs
                        else []
                    )

                    pending_images = []
                    all_kept_crops = []
                    for img_path, processed_img, original_img, scale, _blob, _dscale in batch_decoded:
                        if stop_event is not None and stop_event.is_set():
                            cancelled = True
                            break

                        img_file = os.path.basename(img_path)
                        if processed_img is None or original_img is None:
                            _record_image_result(img_path, img_file, None, [], "unreadable")
                            processed_count += 1
                            logger.warning("Skipping unreadable image: %s", img_path)
                            _emit_progress(processed_count, f"Skipped {img_file}")
                            continue

                        dets, kpss = next(det_results_iter)
                        if dets.shape[0] == 0:
                            _record_image_result(img_path, img_file, original_img, [], "ok")
                            processed_count += 1
                            _emit_progress(processed_count, f"Processed {img_file}")
                            continue

                        faces = []
                        for idx in range(dets.shape[0]):
                            bbox = dets[idx, :4] / scale if scale != 1.0 else dets[idx, :4]
                            kps = kpss[idx] if kpss is not None else None
                            faces.append(FastFace(bbox=bbox, det_score=float(dets[idx, 4]), kps=kps))

                        h, w = original_img.shape[:2]
                        img_area = h * w
                        filtered_faces = filter_faces(
                            faces,
                            processed_img,
                            img_area,
                            min_face_size=min_face_size,
                            min_confidence=min_confidence,
                            min_face_ratio=min_face_ratio,
                            foreground_ratio_threshold=foreground_ratio_threshold,
                            blur_threshold=blur_threshold,
                            image_scale=scale,
                            blur_mode=blur_mode,
                        )

                        if not filtered_faces:
                            _record_image_result(img_path, img_file, original_img, [], "ok")
                            processed_count += 1
                            _emit_progress(processed_count, f"Processed {img_file}")
                            continue

                        crop_start = len(all_kept_crops)
                        for face_info in filtered_faces:
                            kps = face_info["face"].kps
                            if kps is not None:
                                all_kept_crops.append(
                                    norm_crop_fast(
                                        processed_img,
                                        kps,
                                        image_size=face_model.rec_input_size[0],
                                    )
                                )
                            else:
                                all_kept_crops.append(None)
                        pending_images.append(
                            (img_path, img_file, original_img, filtered_faces, crop_start)
                        )

                    if cancelled:
                        break

                    valid_crops = [c for c in all_kept_crops if c is not None]
                    if valid_crops:
                        rec_embs = face_model.recognize_crops_batch(valid_crops, swap_rb=swap_rb_for_analyzer)
                        rec_iter = iter(rec_embs)
                        all_embs = [next(rec_iter) if c is not None else None for c in all_kept_crops]
                    else:
                        all_embs = [None] * len(all_kept_crops)

                    for img_path, img_file, original_img, filtered_faces, crop_start in pending_images:
                        if stop_event is not None and stop_event.is_set():
                            cancelled = True
                            break

                        for i, face_info in enumerate(filtered_faces):
                            face_info["embedding"] = all_embs[crop_start + i]

                        _record_image_result(img_path, img_file, original_img, filtered_faces, "ok")
                        processed_count += 1
                        _emit_progress(processed_count, f"Processed {img_file}")

                    _maybe_flush_checkpoint()
                    if cancelled:
                        break
            finally:
                executor.shutdown(wait=not cancelled, cancel_futures=cancelled)
        elif total_pending > 0:
            # Custom model / fallback path
            for batch_start in range(0, total_pending, eff_batch_size):
                if stop_event is not None and stop_event.is_set():
                    logger.info("Face detection cancelled at batch %d/%d", processed_count, total_images)
                    cancelled = True
                    break

                batch_end = min(batch_start + eff_batch_size, total_pending)
                batch_paths = pending_files[batch_start:batch_end]
                loaded_images = load_images_parallel(batch_paths, max_workers=eff_workers)

                for img_path in batch_paths:
                    if stop_event is not None and stop_event.is_set():
                        logger.info("Face detection cancelled at image %d/%d", processed_count, total_images)
                        cancelled = True
                        break

                    img_file = os.path.basename(img_path)
                    loaded = loaded_images.get(img_path)
                    if loaded is None:
                        _record_image_result(img_path, img_file, None, [], "unreadable")
                        processed_count += 1
                        logger.warning("Skipping unreadable image: %s", img_path)
                        _emit_progress(processed_count, f"Skipped {img_file}")
                        continue

                    processed_img, original_img, scale = loaded
                    h, w = original_img.shape[:2]
                    img_area = h * w

                    img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
                    faces = list(_detect_faces_with_model(face_model, img_rgb) or [])

                    if embedding_model is not None:
                        for face in faces:
                            embedding = _embed_face_with_model(embedding_model, img_rgb, face)
                            if embedding is not None:
                                face.embedding = np.asarray(embedding)

                    if not faces:
                        _record_image_result(img_path, img_file, original_img, [], "ok")
                        logger.debug("No faces detected in %s", img_file)
                        processed_count += 1
                        _emit_progress(processed_count, f"Processed {img_file}")
                        continue

                    if scale != 1.0:
                        for face in faces:
                            face.bbox = face.bbox / scale

                    filtered_faces = filter_faces(
                        faces,
                        processed_img,
                        img_area,
                        min_face_size=min_face_size,
                        min_confidence=min_confidence,
                        min_face_ratio=min_face_ratio,
                        foreground_ratio_threshold=foreground_ratio_threshold,
                        blur_threshold=blur_threshold,
                        image_scale=scale,
                        blur_mode=blur_mode,
                    )

                    if not filtered_faces:
                        _record_image_result(img_path, img_file, original_img, [], "ok")
                        logger.debug("No qualifying faces kept in %s", img_file)
                        processed_count += 1
                        _emit_progress(processed_count, f"Processed {img_file}")
                        continue

                    logger.info("Kept %d faces out of %d detected in %s", len(filtered_faces), len(faces), img_file)
                    _record_image_result(img_path, img_file, original_img, filtered_faces, "ok")
                    processed_count += 1
                    _emit_progress(processed_count, f"Processed {img_file}")

                _maybe_flush_checkpoint()
                if cancelled:
                    break

        _maybe_flush_checkpoint(force=True)
        if not cancelled:
            ckpt.mark_completed()
    finally:
        if ckpt is not None:
            ckpt.close()

    if save_crops:
        embeddings_file = os.path.join(output_folder, "face_embeddings_insightface.pkl")
        with open(embeddings_file, "wb") as f:
            pickle.dump(embeddings_dict, f)

    logger.info("Processing complete. Created embeddings for %d faces.", len(embeddings_dict))
    logger.info("Results saved to %s", output_folder)

    return embeddings_dict


# ============================================================================
# Legacy Function Wrappers (for backward compatibility)
# ============================================================================

def detect_and_organize_faces_retina(input_folder, output_folder, min_face_size=80,
                                     min_confidence=0.8, min_face_ratio=0.03,
                                     foreground_ratio_threshold=0.4, blur_threshold=100):
    """
    Legacy wrapper - redirects to unified detect_and_embed_faces.
    Maintained for backward compatibility with existing code.
    """
    logger.info("Note: Using optimized unified detection pipeline")
    return detect_and_embed_faces(
        input_folder, output_folder,
        min_face_size=min_face_size,
        min_confidence=min_confidence,
        min_face_ratio=min_face_ratio,
        foreground_ratio_threshold=foreground_ratio_threshold,
        blur_threshold=blur_threshold
    )


def create_face_embeddings(output_folder):
    """
    Legacy wrapper - embeddings are now created during detection.
    This function just loads and returns existing embeddings.
    """
    embeddings_file = os.path.join(output_folder, "face_embeddings_insightface.pkl")

    if os.path.exists(embeddings_file):
        logger.info("Loading existing embeddings (created during detection)")
        with open(embeddings_file, "rb") as f:
            return pickle.load(f)

    logger.warning("No embeddings file found. Run detect_and_embed_faces first.")
    return {}


# ============================================================================
# Person Grouping and Organization
# ============================================================================

def _safe_normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _safe_normalize_matrix(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    return mat / safe_norms


def face_cosine_to_match_pct(cosine_sim: float) -> float:
    """Convert normalized ArcFace cosine similarity into calibrated [0, 100] match %.

    Calibrated so unrelated faces (cos <= 0.22) stay well below 40%, while
    strong same-person split clusters (cos >= 0.38) score >= 80%.
    """
    sim = float(cosine_sim)
    if math.isnan(sim) or sim <= 0.0:
        return 0.0
    if sim >= 0.995:
        return 100.0
    return min(99.0, 100.0 / (1.0 + math.exp(-11.5 * (sim - 0.2595))))


def compute_merge_suggestions(
    rep_embeddings: dict[str, Any],
    *,
    min_similarity_pct: float = 80.0,
    folder_counts: dict[str, int] | None = None,
    dismissed_pairs: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Find disjoint person-folder pairs whose representative-face similarity > ``min_similarity_pct``.

    Within each pair ``(left, right)``, the folder with more photos (ties broken
    alphabetically) is placed on the left so tile pairing stays static and deterministic.
    """
    if not rep_embeddings or len(rep_embeddings) < 2:
        return []

    counts = folder_counts or {}
    dismissed: set[tuple[str, str]] = {
        tuple(sorted((str(a), str(b)))) for a, b in (dismissed_pairs or ())
    }

    norm_vectors: dict[str, np.ndarray] = {}
    for folder_name, raw_vec in rep_embeddings.items():
        if folder_name == "all_group_photos" or raw_vec is None:
            continue
        if folder_counts is not None and folder_name not in counts:
            continue
        arr = np.asarray(raw_vec, dtype=np.float32).ravel()
        if arr.size == 0:
            continue
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            continue
        norm_vectors[folder_name] = arr / norm

    names = sorted(norm_vectors.keys())
    if len(names) < 2 or min_similarity_pct >= 100.0:
        return []

    if min_similarity_pct >= 99.0:
        cos_cutoff = 0.995 - 1e-4
    elif min_similarity_pct > 0.0:
        p = float(min_similarity_pct) / 100.0
        cos_cutoff = 0.2595 + math.log(p / (1.0 - p)) / 11.5 - 1e-4
    elif min_similarity_pct == 0.0:
        cos_cutoff = -1e-4
    else:
        cos_cutoff = -2.0

    # Group by embedding length (matching prior ``va.shape != vb.shape`` skip behavior)
    by_dim: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for name in names:
        vec = norm_vectors[name]
        by_dim[int(vec.size)].append((name, vec))

    candidates: list[tuple[float, int, str, str, float]] = []
    chunk_sz = 512
    for group in by_dim.values():
        g_len = len(group)
        if g_len < 2:
            continue
        g_names = [item[0] for item in group]
        mat = np.ascontiguousarray(np.vstack([item[1] for item in group]), dtype=np.float32)

        for i0 in range(0, g_len, chunk_sz):
            i1 = min(i0 + chunk_sz, g_len)
            sim_block = mat[i0:i1] @ mat.T
            rows, cols = np.where(sim_block > cos_cutoff)
            for r, c in zip(rows.tolist(), cols.tolist()):
                gi = i0 + r
                if gi >= c:
                    continue
                na = g_names[gi]
                nb = g_names[c]
                pair_key = (na, nb) if na <= nb else (nb, na)
                if pair_key in dismissed:
                    continue
                cos = float(sim_block[r, c])
                pct = face_cosine_to_match_pct(cos)
                if pct > min_similarity_pct:
                    ca = int(counts.get(na, 0))
                    cb = int(counts.get(nb, 0))
                    if (cb, na.lower()) > (ca, nb.lower()) and cb != ca:
                        left, right = nb, na
                    elif ca == cb and nb.lower() < na.lower():
                        left, right = nb, na
                    else:
                        left, right = na, nb
                    candidates.append((pct, ca + cb, left, right, cos))

    # Deterministic descending similarity, then combined count, then names
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2].lower(), item[3].lower()))

    used: set[str] = set()
    suggestions: list[dict[str, Any]] = []
    for pct, _total_cnt, left, right, cos in candidates:
        if left in used or right in used:
            continue
        used.add(left)
        used.add(right)
        suggestions.append(
            {
                "left": left,
                "right": right,
                "similarity_pct": round(pct, 1),
                "cosine": round(cos, 4),
            }
        )
    return suggestions


def compute_rep_embeddings_from_folder(
    processed_folder: str,
    *,
    prefer_gpu: bool = True,
    model_name: str = "buffalo_l",
) -> dict[str, list[float]]:
    """Extract & cache representative-face embeddings for an existing organized folder."""
    root = Path(processed_folder)
    if not root.is_dir():
        return {}

    rep_paths: dict[str, Path] = {}
    try:
        for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_dir():
                continue
            name = entry.name
            if name in ("all_group_photos", "face_detection_output", "__pycache__") or name.startswith("."):
                continue
            found: Path | None = None
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = entry / f"{name}_representative_face{ext}"
                if cand.is_file():
                    found = cand
                    break
            if found is None:
                for child in sorted(entry.iterdir()):
                    if child.is_file() and "_representative_face" in child.name:
                        found = child
                        break
            if found is not None:
                rep_paths[name] = found
    except OSError:
        return {}

    if not rep_paths:
        return {}

    try:
        app = initialize_face_analyzer(prefer_gpu=prefer_gpu, model_name=model_name)
    except Exception as exc:
        logger.warning("Could not initialize face analyzer for similarity check: %s", exc)
        return {}

    embeddings: dict[str, list[float]] = {}
    for folder_name, rep_path in rep_paths.items():
        try:
            raw = np.fromfile(str(rep_path), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size > 0 else None
            if img is None:
                bgr, _ = formats.load_image_bgr(str(rep_path))
                img = bgr
            if img is None:
                continue
            h, w = img.shape[:2]
            pad = max(h, w) // 2
            padded = cv2.copyMakeBorder(
                img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(20, 20, 20)
            )
            faces = app.get(padded)
            if not faces:
                continue
            best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emb = getattr(best, "embedding", None)
            if emb is None:
                continue
            norm = _safe_normalize_vector(np.asarray(emb, dtype=np.float32))
            if norm.size > 0 and float(np.linalg.norm(norm)) > 0:
                embeddings[folder_name] = norm.astype(np.float32).tolist()
        except Exception:
            continue

    if embeddings:
        pkl_path = root / "person_rep_embeddings.pkl"
        try:
            with pkl_path.open("wb") as fh:
                pickle.dump(embeddings, fh)
        except OSError:
            pass
    return embeddings


def _load_faces_for_reorganize(output_folder: str) -> tuple[list[str], np.ndarray, dict[str, dict[str, Any]]]:
    """Load detected faces from ``face_embeddings_insightface.pkl`` or ``checkpoint.sqlite``."""
    embeddings_file = os.path.join(output_folder, "face_embeddings_insightface.pkl")
    ckpt_file = get_checkpoint_path(output_folder)

    if os.path.exists(embeddings_file):
        with open(embeddings_file, "rb") as f:
            embeddings_dict = pickle.load(f)
        if not embeddings_dict:
            return [], np.empty((0, 0), dtype=np.float32), {}

        first_val = next(iter(embeddings_dict.values()))
        is_new_format = isinstance(first_val, dict) and "embedding" in first_val
        face_keys = list(embeddings_dict.keys())
        meta_by_key: dict[str, dict[str, Any]] = {}
        emb_list = []

        for idx, face_key in enumerate(face_keys):
            val = embeddings_dict[face_key]
            if is_new_format:
                emb = val["embedding"]
                src_path = val.get("source_path", "")
            else:
                emb = val
                image_folder = os.path.dirname(face_key)
                original_files = glob(os.path.join(image_folder, "original_*"))
                src_path = original_files[0] if original_files else ""

            arr = np.asarray(emb, dtype=np.float32)
            emb_list.append(arr)
            meta_by_key[face_key] = {
                "source_path": src_path,
                "face_index": idx,
                "bbox": (0.0, 0.0, 0.0, 0.0),
                "face_area": 0.0,
                "blur_value": 0.0,
                "crop_path": face_key if os.path.isfile(face_key) else "",
                "embedding": arr,
            }
        return face_keys, np.vstack(emb_list).astype(np.float32, copy=False), meta_by_key

    if ckpt_file.is_file():
        conn = sqlite3.connect(str(ckpt_file), timeout=30.0)
        try:
            rows = conn.execute(
                """
                SELECT face_id, source_path, face_index, x1, y1, x2, y2,
                       face_area, blur_value, det_score, embedding, crop_path
                FROM faces
                ORDER BY source_path ASC, face_index ASC, face_id ASC
                """
            ).fetchall()
            frontality_map: dict[tuple[str, int], float] = {}
            try:
                qrows = conn.execute(
                    "SELECT source_path, face_index, frontality FROM face_quality"
                ).fetchall()
                frontality_map = {(str(sp), int(fi)): float(fr) for sp, fi, fr in qrows}
            except sqlite3.Error:
                frontality_map = {}
        finally:
            conn.close()

        if not rows:
            return [], np.empty((0, 0), dtype=np.float32), {}

        face_keys = []
        meta_by_key = {}
        emb_list = []
        for row in rows:
            src_path = str(row[1])
            face_idx = int(row[2])
            crop_path = str(row[11] or "")
            key = crop_path if crop_path else f"{src_path}#face_{face_idx}_{int(row[0])}"
            arr = np.frombuffer(row[10], dtype=np.float32).copy()
            face_keys.append(key)
            emb_list.append(arr)
            meta_by_key[key] = {
                "source_path": src_path,
                "face_index": face_idx,
                "bbox": (float(row[3]), float(row[4]), float(row[5]), float(row[6])),
                "face_area": float(row[7]),
                "blur_value": float(row[8]),
                "det_score": float(row[9]),
                "frontality": frontality_map.get((src_path, face_idx), 1.0),
                "crop_path": crop_path,
                "embedding": arr,
            }
        return face_keys, np.vstack(emb_list).astype(np.float32, copy=False), meta_by_key

    return [], np.empty((0, 0), dtype=np.float32), {}


def _select_rep_face(
    person_face_paths: list[str],
    candidate_paths: list[str],
    meta_by_key: dict[str, dict[str, Any]],
) -> str:
    """Select the clearest, most frontal, centroid-aligned representative face."""
    if len(candidate_paths) == 1:
        return candidate_paths[0]

    emb_vecs = []
    for f in person_face_paths:
        raw_emb = meta_by_key[f].get("embedding")
        if raw_emb is not None:
            norm_vec = _safe_normalize_vector(np.asarray(raw_emb, dtype=np.float32))
            if norm_vec.size > 0 and float(np.linalg.norm(norm_vec)) > 0.0:
                emb_vecs.append(norm_vec)

    centroid = None
    if emb_vecs:
        mean_vec = np.mean(np.stack(emb_vecs, axis=0), axis=0)
        cnorm = float(np.linalg.norm(mean_vec))
        if cnorm > 0.0:
            centroid = mean_vec / cnorm

    has_quality = any(float(meta_by_key[f].get("blur_value", 0.0)) > 0.0 for f in candidate_paths)

    def _score_candidate(face_key: str) -> tuple[float, str, int, str]:
        rec = meta_by_key[face_key]
        sim = 1.0
        if centroid is not None and rec.get("embedding") is not None:
            vec = _safe_normalize_vector(np.asarray(rec["embedding"], dtype=np.float32))
            if vec.shape == centroid.shape and float(np.linalg.norm(vec)) > 0.0:
                sim = max(0.05, float(np.dot(vec, centroid)))

        if has_quality:
            det = max(0.1, float(rec.get("det_score") or 1.0))
            blur = max(1.0, float(rec.get("blur_value", 0.0)))
            sharp_factor = 0.40 + 0.60 * math.sqrt(min(blur, 220.0) / 220.0)
            bbox = rec.get("bbox", (0.0, 0.0, 0.0, 0.0))
            bw = float(bbox[2]) - float(bbox[0])
            bh = float(bbox[3]) - float(bbox[1])
            if bw > 0.0 and bh > 0.0:
                aspect = bh / bw
                aspect_factor = 1.0 if aspect <= 1.65 else max(0.5, 1.65 / aspect)
            else:
                aspect_factor = 1.0
            area = min(max(1.0, float(rec.get("face_area", 0.0))), 16000.0)
            front = max(0.0, min(1.0, float(rec.get("frontality", 1.0))))
            front_factor = 0.25 + 0.75 * front
            score = (sim ** 3) * (det ** 2) * sharp_factor * aspect_factor * (area ** 0.125) * front_factor
        else:
            crop_path = rec.get("crop_path", "")
            crop_sz = float(os.path.getsize(crop_path)) if crop_path and os.path.exists(crop_path) else 1.0
            score = (sim ** 3) * math.sqrt(max(1.0, crop_sz))

        return (
            score,
            str(rec.get("source_path", "")),
            -int(rec.get("face_index", 0)),
            face_key,
        )

    return max(candidate_paths, key=_score_candidate)


def _extract_deferred_representative_crop(
    person_id: str,
    dest_path: str,
    rec: dict[str, Any],
) -> bool:
    """Decode one source photo and write the representative face crop for a person folder."""
    src_path = rec.get("source_path", "")
    if not src_path:
        return False
    _, orig_img, _ = formats.load_image_bgr(src_path, max_size=0)
    if orig_img is None:
        return False

    orig_h, orig_w = orig_img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in rec["bbox"]]
    fw, fh = max(1, x2 - x1), max(1, y2 - y1)
    margin_h = int(0.4 * fh)
    margin_w = int(0.3 * fw)

    crop_y1 = max(0, y1 - margin_h)
    crop_y2 = min(orig_h, y2 + margin_h)
    crop_x1 = max(0, x1 - margin_w)
    crop_x2 = min(orig_w, x2 + margin_w)
    if crop_y2 <= crop_y1 or crop_x2 <= crop_x1:
        return False

    face_img = orig_img[crop_y1:crop_y2, crop_x1:crop_x2]
    return formats.save_image_bgr(dest_path, face_img)


def reorganize_by_person(
    output_folder,
    input_folder=None,
    similarity_threshold=0.55,
    max_profile_angle=45,
    session_id=None,
    final_output_folder=None,
    min_group_faces: int = 3,
    progress_callback=None,
    stop_event: threading.Event | None = None,
    progress_info_callback: Optional[Callable[[dict[str, Any]], None]] = None,
    force_ivf_k: Optional[int] = None,
):
    """
    Reorganizes the photos by person based on face embeddings from InsightFace.
    Uses improved handling for profile/side faces.
    Creates a special folder for group photos with ``min_group_faces`` or more faces.

    Args:
        output_folder (str): Path to the temp folder containing face crops/embeddings
        input_folder (str): Path to original input folder (where output will be created)
        similarity_threshold (float): Similarity threshold for matching faces (0-1)
        max_profile_angle (float): Maximum head pose angle to consider as same person
        session_id (str): Session ID to organize files under
        final_output_folder (str): Optional exact destination for organized photos
        min_group_faces (int): Minimum detected faces for ``all_group_photos`` (default: 3)
        progress_callback: Optional callback(current, total, message)
        stop_event: Optional cooperative cancellation event
        progress_info_callback: Optional rich telemetry callback receiving a status dict
        force_ivf_k: Optional override for IVF bucket count during clustering

    Returns:
        dict: A dictionary with person IDs as keys and lists of original image paths as values
        str: Path to the final output directory
    """
    if stop_event is not None and stop_event.is_set():
        logger.info("Person grouping cancelled before start.")
        return {}, ""

    logger.info("Reorganizing photos by person using InsightFace embeddings...")

    face_paths, face_embeddings, meta_by_key = _load_faces_for_reorganize(output_folder)
    if not face_paths:
        logger.warning("No face embeddings found in %s", output_folder)
        return {}, ""

    cluster_start = time.monotonic()

    def _on_cluster_progress(cur: int, tot: int, msg: str) -> None:
        if progress_info_callback is not None:
            elapsed = max(1e-6, time.monotonic() - cluster_start)
            progress_info_callback(
                {
                    "step": 2,
                    "substage": "cluster",
                    "phase": "clustering",
                    "current": int(cur),
                    "total": int(tot),
                    "unit": "percent",
                    "faces_found": len(face_paths),
                    "faces_total": len(face_paths),
                    "rate": len(face_paths) / elapsed if cur >= tot else 0.0,
                    "eta_seconds": None,
                    "message": msg,
                }
            )
        elif progress_callback is not None:
            progress_callback(cur, tot, msg)

    face_photo_ids = [meta_by_key[fp].get("source_path") or None for fp in face_paths]
    embs_mat = np.asarray(face_embeddings, dtype=np.float32)
    labels = cluster_face_embeddings(
        embs_mat,
        similarity_threshold=similarity_threshold,
        photo_ids=face_photo_ids,
        progress_callback=_on_cluster_progress,
        stop_event=stop_event,
        force_ivf_k=force_ivf_k,
    )
    if labels is None:
        logger.info("Person grouping cancelled during clustering.")
        return {}, ""

    persons: dict[str, list[str]] = {}
    for face_path, lbl in zip(face_paths, labels.tolist()):
        persons.setdefault(f"rename_{lbl}", []).append(face_path)

    logger.info("Found %d unique persons", len(persons))

    # Map face paths to original images
    face_to_original = {
        face_path: meta_by_key[face_path]["source_path"]
        for face_path in face_paths
        if meta_by_key[face_path]["source_path"]
    }

    # Create output directory
    base_dir = input_folder if input_folder else "."

    if final_output_folder:
        processed_folder = os.path.join(final_output_folder, session_id) if session_id else final_output_folder
    elif session_id:
        processed_folder = os.path.join(base_dir, "all_images_processed", session_id)
    else:
        processed_folder = os.path.join(base_dir, "all_images_processed")

    os.makedirs(processed_folder, exist_ok=True)

    # Group photos folder
    group_photos_folder = os.path.join(processed_folder, "all_group_photos")
    os.makedirs(group_photos_folder, exist_ok=True)

    # Track images with multiple faces
    image_face_counts = defaultdict(int)
    for face_path in face_paths:
        if face_path in face_to_original:
            image_face_counts[face_to_original[face_path]] += 1

    group_photos = {
        img_path: count
        for img_path, count in image_face_counts.items()
        if count >= min_group_faces
    }
    logger.info("Found %d images with %d or more detected faces", len(group_photos), min_group_faces)

    # Create person folders, copy/extract representative faces, and plan deterministic copy jobs
    persons_to_originals = {}
    person_rep_embeddings = {}
    total_persons = len(persons)
    deferred_rep_tasks: list[tuple[str, str, dict[str, Any]]] = []
    copy_jobs: list[tuple[str, str]] = []

    def _plan_folder_copies(src_paths: list[str], dest_dir: str, extra_reserved: set[str] | None = None) -> None:
        used_lower: set[str] = set(extra_reserved) if extra_reserved else set()
        try:
            with os.scandir(dest_dir) as it:
                for entry in it:
                    used_lower.add(entry.name.lower())
        except OSError:
            pass
        dest_abs = os.path.normcase(os.path.abspath(dest_dir))
        for src_path in src_paths:
            if not src_path or not os.path.isfile(src_path):
                continue
            src_abs = os.path.normcase(os.path.abspath(src_path))
            base_name = os.path.basename(src_path)
            cand_name = base_name
            if cand_name.lower() in used_lower:
                existing_abs = os.path.normcase(os.path.join(dest_abs, cand_name))
                if src_abs == existing_abs:
                    continue
                stem, ext = os.path.splitext(base_name)
                counter = 2
                cand_name = f"{stem}_{counter}{ext}"
                while cand_name.lower() in used_lower:
                    counter += 1
                    cand_name = f"{stem}_{counter}{ext}"
            used_lower.add(cand_name.lower())
            copy_jobs.append((src_path, os.path.join(dest_dir, cand_name)))

    for person_id, person_face_paths in persons.items():
        if stop_event is not None and stop_event.is_set():
            logger.info("Person grouping cancelled while preparing person folders.")
            return persons_to_originals, processed_folder

        original_paths = {
            face_to_original[face_path]
            for face_path in person_face_paths
            if face_path in face_to_original and face_to_original[face_path]
        }
        sorted_originals = sorted(original_paths)
        persons_to_originals[person_id] = sorted_originals

        person_folder = os.path.join(processed_folder, person_id)
        os.makedirs(person_folder, exist_ok=True)

        reserved_rep: set[str] = set()
        # Representative face
        if person_face_paths:
            try:
                existing_crops = [
                    f for f in person_face_paths
                    if meta_by_key[f]["crop_path"] and os.path.exists(meta_by_key[f]["crop_path"])
                ]
                rep_filename = f"{person_id}_representative_face.jpg"
                rep_face_dest = os.path.join(person_folder, rep_filename)
                reserved_rep.add(rep_filename.lower())

                if existing_crops:
                    rep_key = _select_rep_face(person_face_paths, existing_crops, meta_by_key)
                    shutil.copy2(meta_by_key[rep_key]["crop_path"], rep_face_dest)
                else:
                    rep_key = _select_rep_face(person_face_paths, person_face_paths, meta_by_key)
                    deferred_rep_tasks.append((person_id, rep_face_dest, meta_by_key[rep_key]))

                raw_emb = meta_by_key[rep_key].get("embedding")
                if raw_emb is not None:
                    emb_norm = _safe_normalize_vector(np.asarray(raw_emb, dtype=np.float32))
                    if emb_norm.size > 0 and float(np.linalg.norm(emb_norm)) > 0:
                        person_rep_embeddings[person_id] = emb_norm.astype(np.float32).tolist()
            except Exception as exc:
                logger.warning("Error creating representative face for %s: %s", person_id, exc)

        _plan_folder_copies(sorted_originals, person_folder, extra_reserved=reserved_rep)

    if deferred_rep_tasks and (stop_event is None or not stop_event.is_set()):
        rep_total = len(deferred_rep_tasks)
        rep_workers = min(8, os.cpu_count() or 4)
        rep_done = 0
        last_rep_emit = 0.0
        with ThreadPoolExecutor(max_workers=rep_workers) as rep_exec:
            fut_to_pid = {
                rep_exec.submit(_extract_deferred_representative_crop, pid, dst, rec): pid
                for pid, dst, rec in deferred_rep_tasks
            }
            for fut in as_completed(fut_to_pid):
                pid = fut_to_pid[fut]
                rep_done += 1
                try:
                    fut.result()
                except Exception as exc:
                    logger.warning("Failed extracting representative crop for %s: %s", pid, exc)
                now = time.monotonic()
                if progress_info_callback is not None and (rep_done == rep_total or now - last_rep_emit >= 0.1):
                    last_rep_emit = now
                    progress_info_callback(
                        {
                            "step": 2,
                            "substage": "rep_faces",
                            "phase": "rep_faces",
                            "current": rep_done,
                            "total": rep_total,
                            "unit": "faces",
                            "faces_found": len(face_paths),
                            "persons_found": total_persons,
                            "rate": 0.0,
                            "eta_seconds": None,
                            "message": f"Saving representative portraits ({rep_done:,} / {rep_total:,})...",
                        }
                    )

    # Plan group photos copies
    group_readme_path = os.path.join(group_photos_folder, "README.txt")
    with open(group_readme_path, "w", encoding="utf-8") as f:
        f.write("GROUP PHOTOS\n=============\n\n")
        f.write(f"This folder contains photos where {min_group_faces} or more faces were detected.\n")

    _plan_folder_copies(sorted(group_photos.keys()), group_photos_folder, extra_reserved={"readme.txt"})

    # Group copy jobs by source path so each source file stays hot in OS page cache
    copy_jobs.sort(key=lambda job: job[0])

    # Execute all independent full-file copies in parallel (never hard-links)
    total_files = len(copy_jobs)
    if total_files > 0:
        copy_start = time.monotonic()
        copied_files = 0
        last_copy_emit = 0.0
        copy_workers = 4

        def _do_copy(job: tuple[str, str]) -> str:
            src_p, dst_p = job
            shutil.copy2(src_p, dst_p)
            return dst_p

        with ThreadPoolExecutor(max_workers=copy_workers) as copy_exec:
            pending_iter = iter(copy_jobs)
            in_flight: dict[Any, tuple[str, str]] = {}
            max_queued = copy_workers * 8

            while len(in_flight) < max_queued:
                if stop_event is not None and stop_event.is_set():
                    break
                try:
                    job = next(pending_iter)
                except StopIteration:
                    break
                in_flight[copy_exec.submit(_do_copy, job)] = job

            while in_flight:
                if stop_event is not None and stop_event.is_set():
                    for fut in in_flight:
                        fut.cancel()
                    logger.info("Person grouping cancelled while copying photos.")
                    return persons_to_originals, processed_folder

                done_batch = next(as_completed(in_flight), None)
                if done_batch is None:
                    break
                job = in_flight.pop(done_batch)
                copied_files += 1
                try:
                    done_batch.result()
                except Exception as exc:
                    logger.warning("Error copying %s -> %s: %s", job[0], job[1], exc)

                while len(in_flight) < max_queued:
                    if stop_event is not None and stop_event.is_set():
                        break
                    try:
                        nxt = next(pending_iter)
                    except StopIteration:
                        break
                    in_flight[copy_exec.submit(_do_copy, nxt)] = nxt

                now = time.monotonic()
                if copied_files == total_files or now - last_copy_emit >= 0.08:
                    last_copy_emit = now
                    elapsed = max(1e-6, now - copy_start)
                    rate = copied_files / elapsed if elapsed > 0.1 else 0.0
                    eta = ((total_files - copied_files) / rate) if rate > 0.0 else None
                    msg = f"Copied {copied_files:,} / {total_files:,} photos"
                    if progress_callback:
                        progress_callback(copied_files, total_files, msg)
                    if progress_info_callback is not None:
                        progress_info_callback(
                            {
                                "step": 2,
                                "substage": "copy",
                                "phase": "copying",
                                "current": copied_files,
                                "total": total_files,
                                "unit": "files",
                                "faces_found": len(face_paths),
                                "persons_found": total_persons,
                                "rate": rate,
                                "eta_seconds": eta,
                                "message": msg,
                            }
                        )
    elif progress_callback:
        progress_callback(total_persons, max(1, total_persons), f"Organized {total_persons} people")

    # Save metadata
    persons_file = os.path.join(processed_folder, "persons_to_originals.pkl")
    with open(persons_file, "wb") as f:
        pickle.dump(persons_to_originals, f)

    if person_rep_embeddings:
        rep_emb_file = os.path.join(processed_folder, "person_rep_embeddings.pkl")
        with open(rep_emb_file, "wb") as f:
            pickle.dump(person_rep_embeddings, f)

    readme_path = os.path.join(processed_folder, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("PHOTO ORGANIZATION BY PERSON\n")
        f.write("===========================\n\n")
        f.write("Each folder contains:\n")
        f.write("1. A representative face image showing who this folder is about\n")
        f.write("2. All original photos where this person appears\n\n")
        f.write(f"The 'all_group_photos' folder contains photos with {min_group_faces} or more faces.\n")
        f.write("Folders are named 'rename_X' - rename them to actual person names.\n")

    logger.info("All images processed and organized at %s", processed_folder)
    return persons_to_originals, processed_folder


def clean_filenames(processed_folder, session_id=None):
    """
    Removes the 'original_' prefix from all filenames in the organized folders.
    (Legacy function: mostly unused now as we don't add prefix anymore,
    but kept for backward compatibility with old outputs)
    """
    if session_id:
        target_path = os.path.join(processed_folder, session_id)
    else:
        target_path = processed_folder

    logger.info("Cleaning filenames in: %s", target_path)

    if not os.path.exists(target_path):
        logger.warning("Directory %s does not exist", target_path)
        return 0

    renamed_count = 0

    try:
        top_entries = list(os.scandir(target_path))
    except OSError as exc:
        logger.warning("Error scanning %s: %s", target_path, exc)
        return 0

    for folder_entry in top_entries:
        if folder_entry.name == "all_group_photos" or not folder_entry.is_dir(follow_symlinks=False):
            continue
        folder_path = folder_entry.path
        try:
            with os.scandir(folder_path) as it:
                for file_entry in it:
                    filename = file_entry.name
                    if not filename.startswith("original_"):
                        continue
                    if "representative_face" in filename or "alt_" in filename:
                        continue
                    if not file_entry.is_file(follow_symlinks=False):
                        continue
                    old_path = file_entry.path
                    new_path = os.path.join(folder_path, filename[9:])
                    try:
                        if os.path.exists(new_path):
                            os.remove(old_path)
                        else:
                            os.rename(old_path, new_path)
                        renamed_count += 1
                    except Exception as exc:
                        logger.warning("Error renaming %s: %s", filename, exc)
        except OSError as exc:
            logger.warning("Error scanning folder %s: %s", folder_path, exc)

    logger.info("Renamed %d files", renamed_count)
    return renamed_count


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    from .logging_config import configure_logging

    configure_logging(enable_file=True)

    parser = argparse.ArgumentParser(description="Process photos for face detection and organization.")
    parser.add_argument("input_folder", type=str, help="Folder containing your images")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for processing")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")

    args = parser.parse_args()

    input_folder = args.input_folder
    output_folder = os.path.join(input_folder, "face_detection_output")

    # Single unified detection + embedding pass
    detect_and_embed_faces(
        input_folder,
        output_folder,
        min_face_size=50,
        min_confidence=0.7,
        min_face_ratio=0.005,
        foreground_ratio_threshold=0.05,
        blur_threshold=50,
        batch_size=args.batch_size,
        max_workers=args.workers
    )

    # Reorganize by person
    reorganize_by_person(output_folder, input_folder=input_folder, similarity_threshold=0.5)

    # Clean up filenames
    clean_filenames(os.path.join(input_folder, "all_images_processed"))


if __name__ == "__main__":
    main()
