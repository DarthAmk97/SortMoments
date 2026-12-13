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
from collections import defaultdict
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
import sys
import threading
from typing import Optional

import cv2
import numpy as np

from . import formats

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
        # Best first: DirectML, then CUDA, then CPU
        add_if_available("DmlExecutionProvider")
        add_if_available("CUDAExecutionProvider")

        if "DmlExecutionProvider" in providers:
            logger.info("Using DirectML (Windows GPU acceleration).")
        elif "CUDAExecutionProvider" in providers:
            logger.info("Using CUDA (NVIDIA GPU acceleration).")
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
    resolved = resolve_insightface_root(model_name)
    if resolved is None:
        return FaceAnalysis(name=model_name, providers=providers)

    resolved_path = Path(resolved)
    if (resolved_path / "models" / model_name).is_dir():
        logger.info("Using bundled InsightFace root: %s", resolved)
        return FaceAnalysis(name=model_name, root=resolved, providers=providers)

    if resolved_path.is_dir() and any(resolved_path.glob("*.onnx")):
        logger.info("Using legacy bundled InsightFace model dir: %s", resolved)
        return FaceAnalysis(name=str(resolved_path), providers=providers)

    legacy_candidate = resolved_path / model_name
    if legacy_candidate.is_dir() and any(legacy_candidate.glob("*.onnx")):
        logger.info("Using legacy bundled InsightFace model dir: %s", legacy_candidate)
        return FaceAnalysis(name=str(legacy_candidate), providers=providers)

    return FaceAnalysis(name=model_name, root=resolved, providers=providers)


def initialize_face_analyzer(det_size=(640, 640), prefer_gpu=True, model_name="buffalo_l"):
    """
    Initialize InsightFace FaceAnalysis with automatic GPU/CPU selection.

    Args:
        det_size: Detection input size (width, height). Smaller = faster but less accurate.
        prefer_gpu: Whether to prefer GPU execution providers when available.
        model_name: InsightFace model pack name.

    Returns:
        FaceAnalysis app instance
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


def filter_faces(faces, image, img_area, min_face_size=80, min_confidence=0.8,
                 min_face_ratio=0.01, foreground_ratio_threshold=0.1, blur_threshold=60):
    """
    Filter detected faces based on multiple criteria.
    Includes election system for when no faces pass strict criteria.

    Args:
        faces: List of InsightFace face objects
        image: Original image (BGR)
        img_area: Total image area in pixels
        min_face_size: Minimum face dimension in pixels
        min_confidence: Minimum detection confidence (0-1)
        min_face_ratio: Minimum face area relative to image
        foreground_ratio_threshold: Minimum ratio compared to largest face
        blur_threshold: Minimum Laplacian variance for sharpness

    Returns:
        list: Filtered face objects with additional metadata
    """
    if not faces:
        return []

    # Gather face information
    face_info = []
    for face in faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        face_area = w * h
        face_ratio = face_area / img_area
        score = face.det_score

        # Extract face region for blur check
        face_img = image[max(0, y1):min(image.shape[0], y2),
                        max(0, x1):min(image.shape[1], x2)]

        if face_img.size == 0 or face_img.shape[0] < 10 or face_img.shape[1] < 10:
            continue

        blur_value = calculate_blur_value(face_img)
        is_blurry = blur_value < blur_threshold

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
            not info["is_blurry"]
        )

        info["filtered"] = not passes_filter
        if passes_filter:
            filtered_faces.append(info)

    # Election system: if no faces pass, select best candidates
    if not filtered_faces:
        sorted_faces = sorted(face_info, key=lambda x: x["composite_score"], reverse=True)

        if len(sorted_faces) == 1:
            filtered_faces = [sorted_faces[0]]
        elif len(sorted_faces) == 2:
            filtered_faces = sorted_faces
        else:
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
    batch_size=8,
    max_workers=4,
    progress_callback=None,
    face_model=None,
    embedding_model=None,
    prefer_gpu=True,
    model_name="buffalo_l",
    det_size=(640, 640),
    recursive: bool = True,
    stop_event: threading.Event | None = None,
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
        max_workers: Number of parallel workers for image loading
        progress_callback: Optional callback(current, total, message)
        face_model: Optional custom detector with .get(image_rgb) or callable(image_rgb)
        embedding_model: Optional custom embedder with .embed(image_rgb, face) or callable
        prefer_gpu: Whether to prefer GPU execution providers when available
        model_name: InsightFace model pack name
        det_size: Detection input size (width, height)
        recursive: Whether to scan subdirectories recursively
        stop_event: Optional cooperative cancellation event

    Returns:
        dict: Face embeddings dictionary {face_path: {'embedding': emb, 'source_path': original_path}}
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

    embeddings_dict = {}
    processed_count = 0
    cancelled = False

    # Process in batches
    for batch_start in range(0, total_images, batch_size):
        if stop_event is not None and stop_event.is_set():
            logger.info("Face detection cancelled at batch %d/%d", processed_count, total_images)
            cancelled = True
            break

        batch_end = min(batch_start + batch_size, total_images)
        batch_paths = image_files[batch_start:batch_end]

        # Load images in parallel
        loaded_images = load_images_parallel(batch_paths, max_workers=max_workers)

        # Process each image in deterministic batch_paths order
        for img_path in batch_paths:
            if stop_event is not None and stop_event.is_set():
                logger.info("Face detection cancelled at image %d/%d", processed_count, total_images)
                cancelled = True
                break

            img_file = os.path.basename(img_path)
            loaded = loaded_images.get(img_path)
            if loaded is None:
                processed_count += 1
                logger.warning("Skipping unreadable image: %s", img_path)
                if progress_callback:
                    progress_callback(processed_count, total_images, f"Skipped {img_file}")
                continue

            processed_img, original_img, scale = loaded

            # Unique subfolder in output per processed image to handle duplicate filenames across subfolders
            rel_path_hash = hashlib.md5(img_path.encode("utf-8")).hexdigest()[:8]
            image_name = f"{Path(img_file).stem}_{rel_path_hash}"
            image_output_folder = os.path.join(output_folder, image_name)
            os.makedirs(image_output_folder, exist_ok=True)

            # Get image dimensions
            h, w = original_img.shape[:2]
            img_area = h * w

            # Detect faces and get embeddings (single pass!)
            img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            faces = list(_detect_faces_with_model(face_model, img_rgb) or [])

            if embedding_model is not None:
                for face in faces:
                    embedding = _embed_face_with_model(embedding_model, img_rgb, face)
                    if embedding is not None:
                        face.embedding = np.asarray(embedding)

            if not faces:
                try:
                    os.rmdir(image_output_folder)
                except OSError:
                    pass
                logger.debug("No faces detected in %s", img_file)
                processed_count += 1
                if progress_callback:
                    progress_callback(processed_count, total_images, f"Processed {img_file}")
                continue

            # Scale bounding boxes back to original size if downsampled
            if scale != 1.0:
                for face in faces:
                    face.bbox = face.bbox / scale

            # Filter faces
            filtered_faces = filter_faces(
                faces, original_img, img_area,
                min_face_size=min_face_size,
                min_confidence=min_confidence,
                min_face_ratio=min_face_ratio,
                foreground_ratio_threshold=foreground_ratio_threshold,
                blur_threshold=blur_threshold
            )

            if not filtered_faces:
                try:
                    os.rmdir(image_output_folder)
                except OSError:
                    pass
                logger.debug("No qualifying faces kept in %s", img_file)
                processed_count += 1
                if progress_callback:
                    progress_callback(processed_count, total_images, f"Processed {img_file}")
                continue

            logger.info("Kept %d faces out of %d detected in %s", len(filtered_faces), len(faces), img_file)

            # Save face crops and store embeddings
            face_stem = Path(img_file).stem
            for i, face_info in enumerate(filtered_faces):
                bbox = face_info["bbox"].astype(int)
                x1, y1, x2, y2 = bbox
                fw, fh = x2 - x1, y2 - y1

                # Add margin for face crop
                margin_h = int(0.4 * fh)
                margin_w = int(0.3 * fw)

                crop_y1 = max(0, y1 - margin_h)
                crop_y2 = min(original_img.shape[0], y2 + margin_h)
                crop_x1 = max(0, x1 - margin_w)
                crop_x2 = min(original_img.shape[1], x2 + margin_w)

                face_img = original_img[crop_y1:crop_y2, crop_x1:crop_x2]

                # Always save crops as .jpg via Unicode-safe save_image_bgr (handles HEIC/JXL/Unicode)
                face_filename = f"face_{i + 1}_{face_stem}.jpg"
                face_output_path = os.path.join(image_output_folder, face_filename)
                if formats.save_image_bgr(face_output_path, face_img):
                    embeddings_dict[face_output_path] = {
                        "embedding": face_info["embedding"],
                        "source_path": img_path,
                    }

            processed_count += 1

            if progress_callback:
                progress_callback(processed_count, total_images, f"Processed {img_file}")

        if cancelled:
            break

    # Save embeddings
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
    if len(names) < 2:
        return []

    candidates: list[tuple[float, int, str, str, float]] = []
    for i in range(len(names)):
        na = names[i]
        va = norm_vectors[na]
        for j in range(i + 1, len(names)):
            nb = names[j]
            vb = norm_vectors[nb]
            if va.shape != vb.shape:
                continue
            pair_key = tuple(sorted((na, nb)))
            if pair_key in dismissed:
                continue
            cos = float(np.dot(va, vb))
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
        app = initialize_face_analyzer(prefer_gpu=prefer_gpu)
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

    Returns:
        dict: A dictionary with person IDs as keys and lists of original image paths as values
        str: Path to the final output directory
    """
    if stop_event is not None and stop_event.is_set():
        logger.info("Person grouping cancelled before start.")
        return {}, ""

    logger.info("Reorganizing photos by person using InsightFace embeddings...")

    # Load embeddings
    embeddings_file = os.path.join(output_folder, "face_embeddings_insightface.pkl")
    if not os.path.exists(embeddings_file):
        logger.warning("InsightFace embeddings file not found: %s", embeddings_file)
        return {}, ""

    with open(embeddings_file, "rb") as f:
        embeddings_dict = pickle.load(f)

    if not embeddings_dict:
        logger.info("No embeddings found")
        return {}, ""

    # Check data format (handle legacy vs new format)
    first_val = next(iter(embeddings_dict.values()))
    is_new_format = isinstance(first_val, dict) and "embedding" in first_val

    # Extract face paths and embeddings
    face_paths = list(embeddings_dict.keys())

    if is_new_format:
        face_embeddings = np.array([v["embedding"] for v in embeddings_dict.values()])
    else:
        face_embeddings = np.array(list(embeddings_dict.values()))

    # Create a persons dictionary
    persons = {}  # person_id -> [face_paths]
    person_counter = 0

    # First pass: Group faces by similarity
    for i, (face_path, embedding) in enumerate(zip(face_paths, face_embeddings)):
        if stop_event is not None and stop_event.is_set():
            logger.info("Person grouping cancelled during clustering.")
            return {}, ""

        logger.debug("Processing face %d/%d", i + 1, len(face_paths))

        assigned_to_existing = False
        best_match_score = 0.0
        best_match_id = None

        embedding_norm = _safe_normalize_vector(embedding)

        for person_id, person_faces in persons.items():
            if is_new_format:
                person_embeddings = np.array([embeddings_dict[f]["embedding"] for f in person_faces])
            else:
                person_embeddings = np.array([embeddings_dict[f] for f in person_faces])

            person_embeddings_norm = _safe_normalize_matrix(person_embeddings)
            similarities = np.dot(person_embeddings_norm, embedding_norm)

            if len(similarities) > 3:
                top_similarities = np.sort(similarities)[-3:]
                avg_similarity = float(np.mean(top_similarities))
            else:
                avg_similarity = float(np.max(similarities))

            if avg_similarity > best_match_score:
                best_match_score = avg_similarity
                best_match_id = person_id

            if avg_similarity > similarity_threshold:
                persons[person_id].append(face_path)
                assigned_to_existing = True
                logger.debug("Assigned to existing person %s (similarity: %.3f)", person_id, avg_similarity)
                break

        if not assigned_to_existing:
            profile_threshold = similarity_threshold * 0.9

            if best_match_score > profile_threshold and best_match_id is not None:
                persons[best_match_id].append(face_path)
                logger.debug(
                    "Assigned to existing person %s as possible profile (similarity: %.3f)",
                    best_match_id,
                    best_match_score,
                )
            else:
                person_id = f"rename_{person_counter}"
                persons[person_id] = [face_path]
                person_counter += 1
                logger.debug("Created new person %s", person_id)

    logger.info("Found %d unique persons", len(persons))

    # Second pass: Merge small clusters
    small_cluster_threshold = 2
    merge_happened = True

    while merge_happened:
        if stop_event is not None and stop_event.is_set():
            logger.info("Person grouping cancelled during cluster merge.")
            return {}, ""

        merge_happened = False

        small_clusters = {pid: faces for pid, faces in persons.items() if len(faces) <= small_cluster_threshold}
        large_clusters = {pid: faces for pid, faces in persons.items() if len(faces) > small_cluster_threshold}

        for small_pid, small_faces in small_clusters.items():
            if small_pid not in persons:
                continue

            best_match_score = 0.0
            best_match_pid = None

            for large_pid, large_faces in large_clusters.items():
                if small_pid == large_pid:
                    continue

                max_sim = 0.0
                for small_face in small_faces:
                    if is_new_format:
                        small_emb = embeddings_dict[small_face]["embedding"]
                    else:
                        small_emb = embeddings_dict[small_face]

                    small_emb_norm = _safe_normalize_vector(small_emb)

                    for large_face in large_faces:
                        if is_new_format:
                            large_emb = embeddings_dict[large_face]["embedding"]
                        else:
                            large_emb = embeddings_dict[large_face]

                        large_emb_norm = _safe_normalize_vector(large_emb)
                        sim = float(np.dot(small_emb_norm, large_emb_norm))
                        max_sim = max(max_sim, sim)

                if max_sim > best_match_score:
                    best_match_score = max_sim
                    best_match_pid = large_pid

            profile_merge_threshold = similarity_threshold * 0.85
            if best_match_score > profile_merge_threshold and best_match_pid is not None:
                logger.debug(
                    "Merging small cluster %s into %s (similarity: %.3f)",
                    small_pid,
                    best_match_pid,
                    best_match_score,
                )
                persons[best_match_pid].extend(persons[small_pid])
                del persons[small_pid]
                merge_happened = True
                break

    # Map face paths to original images
    face_to_original = {}

    if is_new_format:
        for face_path in face_paths:
            face_to_original[face_path] = embeddings_dict[face_path]["source_path"]
    else:
        for face_path in face_paths:
            image_folder = os.path.dirname(face_path)
            original_files = glob(os.path.join(image_folder, "original_*"))
            if original_files:
                face_to_original[face_path] = original_files[0]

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

    # Create person folders and copy images deterministically
    persons_to_originals = {}
    person_rep_embeddings = {}
    total_persons = len(persons)

    for idx, (person_id, person_face_paths) in enumerate(persons.items(), start=1):
        if stop_event is not None and stop_event.is_set():
            logger.info("Person grouping cancelled while copying person folders.")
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

        # Representative face
        if person_face_paths:
            try:
                rep_face_path = max(
                    person_face_paths,
                    key=lambda f: (os.path.getsize(f) if os.path.exists(f) else 0, f),
                )
                rep_face_dest = os.path.join(person_folder, f"{person_id}_representative_face.jpg")
                shutil.copy2(rep_face_path, rep_face_dest)

                entry = embeddings_dict.get(rep_face_path)
                raw_emb = entry.get("embedding") if (is_new_format and isinstance(entry, dict)) else entry
                if raw_emb is not None:
                    emb_norm = _safe_normalize_vector(np.asarray(raw_emb, dtype=np.float32))
                    if emb_norm.size > 0 and float(np.linalg.norm(emb_norm)) > 0:
                        person_rep_embeddings[person_id] = emb_norm.astype(np.float32).tolist()
            except Exception as exc:
                logger.warning("Error creating representative face for %s: %s", person_id, exc)

        # Copy original images using deduplicating copy_unique
        for original_path in sorted_originals:
            if stop_event is not None and stop_event.is_set():
                logger.info("Person grouping cancelled while copying originals.")
                return persons_to_originals, processed_folder
            try:
                formats.copy_unique(original_path, person_folder)
            except Exception as exc:
                logger.warning("Error copying %s: %s", original_path, exc)

        logger.info("Copied %d images to folder %s", len(sorted_originals), person_id)
        if progress_callback:
            progress_callback(idx, total_persons, f"Organized {person_id}")

    # Handle group photos
    group_readme_path = os.path.join(group_photos_folder, "README.txt")
    with open(group_readme_path, "w", encoding="utf-8") as f:
        f.write("GROUP PHOTOS\n=============\n\n")
        f.write(f"This folder contains photos where {min_group_faces} or more faces were detected.\n")

    for original_path in sorted(group_photos.keys()):
        if stop_event is not None and stop_event.is_set():
            logger.info("Person grouping cancelled while copying group photos.")
            return persons_to_originals, processed_folder
        try:
            formats.copy_unique(original_path, group_photos_folder)
        except Exception as exc:
            logger.warning("Error copying group photo %s: %s", original_path, exc)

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

    for folder_name in os.listdir(target_path):
        folder_path = os.path.join(target_path, folder_name)

        if not os.path.isdir(folder_path) or folder_name == "all_group_photos":
            continue

        for filename in os.listdir(folder_path):
            if not os.path.isfile(os.path.join(folder_path, filename)):
                continue

            if "representative_face" in filename or "alt_" in filename:
                continue

            if filename.startswith("original_"):
                old_path = os.path.join(folder_path, filename)
                new_filename = filename[9:]
                new_path = os.path.join(folder_path, new_filename)

                try:
                    if os.path.exists(new_path):
                        os.remove(old_path)
                    else:
                        os.rename(old_path, new_path)
                    renamed_count += 1
                except Exception as exc:
                    logger.warning("Error renaming %s: %s", filename, exc)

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
