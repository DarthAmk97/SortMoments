"""Crash-safe SQLite checkpoint store for resumable face detection & embedding."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Optional, Sequence

import numpy as np

logger = logging.getLogger("sortmoments.checkpoint")

SCHEMA_VERSION = "1"
CHECKPOINT_FILENAME = "checkpoint.sqlite"


def compute_settings_hash(
    *,
    model_name: str,
    det_size: tuple[int, int],
    recursive: bool,
    min_face_size: int,
    min_confidence: float,
    min_face_ratio: float,
    foreground_ratio_threshold: float,
    blur_threshold: int | float,
) -> str:
    """Compute a deterministic hash for detection-affecting settings."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_name": str(model_name),
        "det_size": [int(det_size[0]), int(det_size[1])],
        "recursive": bool(recursive),
        "min_face_size": int(min_face_size),
        "min_confidence": round(float(min_confidence), 6),
        "min_face_ratio": round(float(min_face_ratio), 6),
        "foreground_ratio_threshold": round(float(foreground_ratio_threshold), 6),
        "blur_threshold": float(blur_threshold),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def get_checkpoint_path(output_folder: str | os.PathLike[str]) -> Path:
    return Path(output_folder) / CHECKPOINT_FILENAME


def inspect_checkpoint(
    output_folder: str | os.PathLike[str],
    *,
    settings_hash: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Inspect an existing checkpoint without modifying it.

    Returns ``None`` if no valid checkpoint exists.
    """
    ckpt_path = get_checkpoint_path(output_folder)
    if not ckpt_path.is_file():
        return None

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(ckpt_path), timeout=2.0)
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not {"meta", "processed_files", "faces"}.issubset(tables):
            return None

        meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        if meta.get("schema_version") != SCHEMA_VERSION:
            return None

        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(face_count), 0) FROM processed_files"
        ).fetchone()
        processed_count = int(row[0]) if row else 0
        face_count = int(row[1]) if row else 0

        stored_hash = meta.get("settings_hash", "")
        compatible = True if settings_hash is None else (stored_hash == settings_hash)

        return {
            "processed_count": processed_count,
            "face_count": face_count,
            "total_images": int(meta.get("total_images", 0) or 0),
            "completed": meta.get("completed", "0") == "1",
            "compatible": compatible,
            "settings_hash": stored_hash,
            "input_folder": meta.get("input_folder", ""),
            "checkpoint_path": str(ckpt_path),
        }
    except sqlite3.Error as exc:
        logger.debug("Ignoring unreadable checkpoint %s: %s", ckpt_path, exc)
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def remove_checkpoint_files(output_folder: str | os.PathLike[str]) -> None:
    """Remove checkpoint SQLite and any WAL/SHM sidecar files if present."""
    ckpt_path = get_checkpoint_path(output_folder)
    for suffix in ("", "-wal", "-shm", "-journal"):
        candidate = Path(f"{ckpt_path}{suffix}")
        try:
            if candidate.exists():
                candidate.unlink()
        except OSError as exc:
            logger.warning("Could not delete checkpoint file %s: %s", candidate, exc)


class DetectionCheckpoint:
    """Transactional SQLite store recording processed photos and detected face embeddings."""

    def __init__(
        self,
        output_folder: str | os.PathLike[str],
        *,
        settings_hash: str,
        total_images: int,
        input_folder: str,
        resume: bool = True,
    ) -> None:
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = get_checkpoint_path(self.output_folder)
        self.settings_hash = str(settings_hash)
        self.total_images = int(total_images)
        self.input_folder = str(input_folder)
        self._conn: Optional[sqlite3.Connection] = None
        self.resumed = False

        if not resume:
            remove_checkpoint_files(self.output_folder)
        else:
            info = inspect_checkpoint(self.output_folder, settings_hash=self.settings_hash)
            if info is None or not info["compatible"]:
                if self.ckpt_path.exists():
                    logger.info("Resetting incompatible checkpoint at %s", self.ckpt_path)
                remove_checkpoint_files(self.output_folder)
            else:
                self.resumed = info["processed_count"] > 0

        self._conn = sqlite3.connect(str(self.ckpt_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA temp_store=MEMORY")
        self._init_schema()

    def _init_schema(self) -> None:
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_files (
                    source_path TEXT PRIMARY KEY,
                    file_size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    face_count INTEGER NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS faces (
                    face_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_path TEXT NOT NULL,
                    face_index INTEGER NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    face_area REAL NOT NULL,
                    blur_value REAL NOT NULL,
                    det_score REAL NOT NULL,
                    embedding BLOB NOT NULL,
                    crop_path TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_faces_source ON faces(source_path)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS face_quality (
                    source_path TEXT NOT NULL,
                    face_index INTEGER NOT NULL,
                    frontality REAL NOT NULL DEFAULT 1.0,
                    PRIMARY KEY (source_path, face_index)
                )
                """
            )
            self._conn.executemany(
                "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                [
                    ("schema_version", SCHEMA_VERSION),
                    ("settings_hash", self.settings_hash),
                    ("total_images", str(self.total_images)),
                    ("input_folder", self.input_folder),
                ],
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('completed', '0')"
            )

    def __enter__(self) -> "DetectionCheckpoint":
        return self

    def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def load_processed_map(self) -> dict[str, tuple[int, int]]:
        """Return ``{source_path: (file_size, mtime_ns)}`` for already-processed images."""
        assert self._conn is not None
        rows = self._conn.execute(
            "SELECT source_path, file_size, mtime_ns FROM processed_files"
        ).fetchall()
        return {str(src): (int(sz), int(mt)) for src, sz, mt in rows}

    def record_batch(
        self,
        file_rows: Sequence[tuple[str, int, int, int, str]],
        face_rows: Sequence[tuple[str, int, float, float, float, float, float, float, float, bytes, str]],
        face_quality_rows: Sequence[tuple[str, int, float]] = (),
    ) -> None:
        """Persist a batch of processed files and their detected faces atomically."""
        if not file_rows and not face_rows and not face_quality_rows:
            return
        assert self._conn is not None
        with self._conn:
            if file_rows:
                # If a modified file is being re-processed, clear any stale face rows first
                paths_to_refresh = [(row[0],) for row in file_rows]
                self._conn.execute(
                    "CREATE TABLE IF NOT EXISTS face_quality (source_path TEXT NOT NULL, face_index INTEGER NOT NULL, frontality REAL NOT NULL DEFAULT 1.0, PRIMARY KEY (source_path, face_index))"
                )
                self._conn.executemany(
                    "DELETE FROM faces WHERE source_path = ?",
                    paths_to_refresh,
                )
                self._conn.executemany(
                    "DELETE FROM face_quality WHERE source_path = ?",
                    paths_to_refresh,
                )
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO processed_files(
                        source_path, file_size, mtime_ns, face_count, status
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    file_rows,
                )
            if face_rows:
                self._conn.executemany(
                    """
                    INSERT INTO faces(
                        source_path, face_index, x1, y1, x2, y2,
                        face_area, blur_value, det_score, embedding, crop_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    face_rows,
                )
            if face_quality_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO face_quality(
                        source_path, face_index, frontality
                    ) VALUES (?, ?, ?)
                    """,
                    face_quality_rows,
                )

    def mark_completed(self) -> None:
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('completed', '1')"
            )

    def load_all_faces(
        self,
        *,
        valid_source_paths: Optional[Iterable[str]] = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray]:
        """Load ordered face metadata records and a contiguous ``float32`` matrix."""
        assert self._conn is not None
        valid_set = set(valid_source_paths) if valid_source_paths is not None else None
        cursor = self._conn.execute(
            """
            SELECT face_id, source_path, face_index, x1, y1, x2, y2,
                   face_area, blur_value, det_score, embedding, crop_path
            FROM faces
            ORDER BY source_path ASC, face_index ASC, face_id ASC
            """
        )

        records: list[dict[str, Any]] = []
        emb_vectors: list[np.ndarray] = []
        for row in cursor:
            source_path = str(row[1])
            if valid_set is not None and source_path not in valid_set:
                continue
            emb = np.frombuffer(row[10], dtype=np.float32).copy()
            records.append(
                {
                    "face_id": int(row[0]),
                    "source_path": source_path,
                    "face_index": int(row[2]),
                    "bbox": (float(row[3]), float(row[4]), float(row[5]), float(row[6])),
                    "face_area": float(row[7]),
                    "blur_value": float(row[8]),
                    "det_score": float(row[9]),
                    "crop_path": str(row[11] or ""),
                }
            )
            emb_vectors.append(emb)

        if not records:
            return [], np.empty((0, 0), dtype=np.float32)

        emb_matrix = np.vstack(emb_vectors).astype(np.float32, copy=False)
        return records, emb_matrix
