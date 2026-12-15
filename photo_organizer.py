"""
Sort Moments - Desktop Application
Modern PyQt6 desktop workspace for organizing photos locally by detected faces.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import pickle
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# Ensure source checkout `src/` and root directory are importable
_PROJECT_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _PROJECT_ROOT / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PyQt6.QtCore import QRect, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent, QFont, QIcon, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.dialogs import (
    DiagnosticsDialog,
    ImageViewer,
    MergeConfirmDialog,
    ModelSwitcherDialog,
    RenamePersonDialog,
    open_path_in_system,
    show_error_with_diagnostics,
)
from ui.image_loader import (
    IMAGE_EXTENSIONS,
    FolderScanWorker,
    scan_folder_summary,
)
from ui.theme import COLORS, STYLESHEET, resource_path, ui_font
from ui.widgets import (
    DEFAULT_SETTINGS,
    PERSON_MERGE_MIME,
    DragDropOverlay,
    DropZone,
    FlowLayout,
    FolderView,
    KpiStrip,
    LiveProgressStrip,
    MergeSuggestionPairWidget,
    PersonCard,
    SettingsView,
    SidebarWidget,
    TopUtilityBar,
    accept_external_drop_event,
    extract_dropped_folder,
    format_person_display_name,
    is_running_as_admin,
    merge_person_folders_on_disk,
    rename_person_folder_on_disk,
)

# ---------------------------------------------------------------------------
# Pipeline & Logging Integration (with graceful fallbacks)
# ---------------------------------------------------------------------------

try:
    from sortmoments.logging_config import APP_VERSION, configure_logging, get_log_file_path
except ImportError:
    APP_VERSION = "1.1.0"

    def get_log_file_path() -> Path:
        if sys.platform == "win32":
            app_data = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
            log_dir = Path(app_data) / "SortMoments" / "logs"
        else:
            log_dir = Path.home() / ".sortmoments" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / "sortmoments.log"

    def configure_logging(enable_file: bool = True, level: int = logging.INFO) -> logging.Logger:
        logger = logging.getLogger("SortMoments")
        logger.setLevel(level)
        if not logger.handlers:
            formatter = logging.Formatter(
                "%(asctime)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            if enable_file:
                try:
                    fh = logging.FileHandler(get_log_file_path(), mode="a", encoding="utf-8")
                    fh.setLevel(level)
                    fh.setFormatter(formatter)
                    logger.addHandler(fh)
                except OSError:
                    pass
            if not logger.handlers:
                sh = logging.StreamHandler()
                sh.setFormatter(formatter)
                logger.addHandler(sh)
        return logger


def setup_logging() -> logging.Logger:
    """Configure application logging via sortmoments.logging_config."""
    configure_logging(enable_file=True, level=logging.INFO)
    app_logger = logging.getLogger("sortmoments.gui")
    app_logger.setLevel(logging.INFO)
    return app_logger


APP_LOGGER = setup_logging()

PROCESSING_AVAILABLE = False
IMPORT_ERROR: str | None = None

try:
    from sortmoments.model_packs import is_model_pack_installed
except ImportError:
    def is_model_pack_installed(model_name: str = "buffalo_l", **_kwargs: Any) -> bool:  # type: ignore[misc]
        return model_name == "buffalo_l"

try:
    from sortmoments.checkpoint import (
        compute_settings_hash,
        inspect_checkpoint,
        remove_checkpoint_files,
    )
except ImportError:
    def compute_settings_hash(**_kwargs: Any) -> str:  # type: ignore[misc]
        return ""

    def inspect_checkpoint(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:  # type: ignore[misc]
        return None

    def remove_checkpoint_files(*_args: Any, **_kwargs: Any) -> None:  # type: ignore[misc]
        return None

try:
    from sortmoments.pipeline import (
        clean_filenames,
        compute_merge_suggestions,
        compute_rep_embeddings_from_folder,
        detect_and_embed_faces,
        get_execution_providers,
        reorganize_by_person,
    )

    PROCESSING_AVAILABLE = True
except ImportError as exc_pipeline:
    try:
        from processphotos import (  # type: ignore[no-redef]
            clean_filenames,
            compute_merge_suggestions,
            compute_rep_embeddings_from_folder,
            detect_and_embed_faces,
            get_execution_providers,
            reorganize_by_person,
        )

        PROCESSING_AVAILABLE = True
    except ImportError as exc_legacy:
        IMPORT_ERROR = f"{exc_pipeline}; {exc_legacy}"

        def get_execution_providers(prefer_gpu: bool = True) -> list[str]:  # type: ignore[misc]
            return ["CPUExecutionProvider"]

        def compute_merge_suggestions(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:  # type: ignore[misc]
            return []

        def compute_rep_embeddings_from_folder(*_args: Any, **_kwargs: Any) -> dict[str, list[float]]:  # type: ignore[misc]
            return {}


def _call_with_supported_kwargs(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Pass only keyword arguments accepted by ``func`` (handles evolving signatures)."""
    try:
        sig = inspect.signature(func)
        accepts_varkw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )
        if accepts_varkw:
            return func(*args, **kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return func(*args, **filtered)
    except (TypeError, ValueError):
        return func(*args, **kwargs)


def detect_hardware_status(prefer_gpu: bool = True) -> tuple[str, bool]:
    """Return a concise (label, is_gpu) tuple describing the active ONNX execution provider."""
    if not prefer_gpu:
        return "CPU", False
    try:
        providers = list(get_execution_providers(prefer_gpu=True))
    except Exception:
        providers = ["CPUExecutionProvider"]

    if "DmlExecutionProvider" in providers:
        return "DirectML GPU", True
    if "CUDAExecutionProvider" in providers:
        return "CUDA GPU", True
    if "CoreMLExecutionProvider" in providers:
        return "CoreML GPU", True
    return "CPU", False


# ---------------------------------------------------------------------------
# Background Processing Thread
# ---------------------------------------------------------------------------

class ProcessingThread(QThread):
    """Background worker thread running face detection, grouping, and cleanup."""

    status_update = pyqtSignal(str)
    progress_update = pyqtSignal(int)
    detail_progress = pyqtSignal(int, int, int, str)  # step (1-3), current, total, message
    stage_progress = pyqtSignal(dict)  # honest weighted telemetry dict
    finished_success = pyqtSignal(str, int)  # processed_folder, person_count
    results_summary = pyqtSignal(dict)
    finished_error = pyqtSignal(str)
    finished_stopped = pyqtSignal()

    def __init__(
        self,
        input_folder: str,
        *,
        similarity_threshold: float = 0.50,
        recursive: bool = True,
        min_group_faces: int = 3,
        prefer_gpu: bool = True,
        model_name: str = "buffalo_l",
        resume: bool = True,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.input_folder = str(input_folder)
        self.similarity_threshold = float(similarity_threshold)
        self.recursive = bool(recursive)
        self.min_group_faces = int(min_group_faces)
        self.prefer_gpu = bool(prefer_gpu)
        self.model_name = str(model_name or "buffalo_l")
        self.resume = bool(resume)
        self._stop_requested = False
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Signal cooperative cancellation to the pipeline."""
        self._stop_requested = True
        self._stop_event.set()

    def _is_stopped(self) -> bool:
        return self._stop_requested or self._stop_event.is_set()

    @staticmethod
    def _compute_weighted_percent(substage: str, current: int, total: int, fallback: int) -> int:
        safe_total = max(1, int(total))
        ratio = max(0.0, min(1.0, float(current) / safe_total)) if total > 0 else 0.0
        if substage == "detect":
            return max(2, min(70, int(round(ratio * 70))))
        if substage in ("cluster", "clustering"):
            return max(70, min(80, 70 + int(round(ratio * 10))))
        if substage == "rep_faces":
            return max(80, min(83, 80 + int(round(ratio * 3))))
        if substage in ("copy", "copying"):
            return max(83, min(99, 83 + int(round(ratio * 16))))
        if substage == "finalize":
            return 99
        return max(0, min(100, int(fallback)))

    def run(self) -> None:
        APP_LOGGER.info(
            "Starting processing for folder=%s recursive=%s similarity=%.2f min_group_faces=%d prefer_gpu=%s resume=%s",
            self.input_folder,
            self.recursive,
            self.similarity_threshold,
            self.min_group_faces,
            self.prefer_gpu,
            self.resume,
        )
        output_folder = os.path.join(self.input_folder, "face_detection_output")
        last_stage_emit = 0.0
        last_substage = ""
        saw_detect_info = False
        saw_reorg_info = False

        def _emit_stage(info: dict[str, Any], *, force: bool = False) -> None:
            nonlocal last_stage_emit, last_substage
            now = time.monotonic()
            substage = str(info.get("substage", ""))
            cur = int(info.get("current", 0))
            tot = int(info.get("total", 0))
            if (
                not force
                and substage == last_substage
                and (tot <= 0 or cur < tot)
                and (now - last_stage_emit) < 0.10
            ):
                return
            last_stage_emit = now
            last_substage = substage
            self.stage_progress.emit(dict(info))

        try:
            if self._is_stopped():
                self.finished_stopped.emit()
                return

            # Step 1: Detect faces and compute embeddings
            self.status_update.emit("Detecting faces and creating embeddings...")
            self.detail_progress.emit(1, 0, 0, "Initializing face detection model...")
            self.progress_update.emit(2)
            _emit_stage(
                {
                    "step": 1,
                    "substage": "detect",
                    "current": 0,
                    "total": 0,
                    "unit": "photos",
                    "percent": 2,
                    "message": "Initializing face detection model...",
                    "faces_found": 0,
                    "resumed_count": 0,
                    "rate": 0.0,
                    "eta_seconds": None,
                },
                force=True,
            )
            os.makedirs(output_folder, exist_ok=True)
            detect_start_mono = time.monotonic()

            def _on_detect_progress(current: int, total: int, message: str) -> None:
                if self._is_stopped():
                    return
                pct = self._compute_weighted_percent("detect", int(current), int(total), 5)
                self.detail_progress.emit(1, int(current), int(total), str(message))
                self.progress_update.emit(pct)
                self.status_update.emit(str(message))
                if not saw_detect_info:
                    elapsed = max(1e-6, time.monotonic() - detect_start_mono)
                    rate = (int(current) / elapsed) if int(current) > 0 and elapsed > 0.2 else 0.0
                    eta = ((max(0, int(total) - int(current)) / rate) if rate > 0.0 and total > 0 else None)
                    _emit_stage(
                        {
                            "step": 1,
                            "substage": "detect",
                            "current": int(current),
                            "total": int(total),
                            "unit": "photos",
                            "percent": pct,
                            "message": str(message),
                            "faces_found": None,
                            "resumed_count": 0,
                            "rate": rate,
                            "eta_seconds": eta,
                        },
                        force=(total > 0 and int(current) >= int(total)),
                    )

            def _on_detect_info(info: dict[str, Any]) -> None:
                nonlocal saw_detect_info
                if self._is_stopped():
                    return
                saw_detect_info = True
                cur = int(info.get("current", 0))
                tot = int(info.get("total", 0))
                pct = self._compute_weighted_percent("detect", cur, tot, 5)
                payload = dict(info)
                payload.setdefault("step", 1)
                payload.setdefault("substage", "detect")
                payload["percent"] = pct
                _emit_stage(payload)

            embeddings_dict = _call_with_supported_kwargs(
                detect_and_embed_faces,
                self.input_folder,
                output_folder,
                min_face_size=50,
                min_confidence=0.7,
                min_face_ratio=0.005,
                foreground_ratio_threshold=0.05,
                blur_threshold=50,
                batch_size=16,
                max_workers=None,
                recursive=self.recursive,
                progress_callback=_on_detect_progress,
                progress_info_callback=_on_detect_info,
                stop_event=self._stop_event,
                prefer_gpu=self.prefer_gpu,
                model_name=self.model_name,
                save_crops=False,
                resume=self.resume,
            )

            if self._is_stopped():
                # Crash-safe resume: preserve checkpoint inside output_folder
                self.finished_stopped.emit()
                return

            face_count = len(embeddings_dict) if embeddings_dict else 0
            APP_LOGGER.info("Step 1 completed: %d faces embedded", face_count)
            self.progress_update.emit(70)

            # Step 2: Cluster faces by person and copy photos
            self.status_update.emit("Grouping photos by person...")
            self.detail_progress.emit(2, 0, 0, "Clustering detected faces by identity...")
            self.progress_update.emit(70)
            _emit_stage(
                {
                    "step": 2,
                    "substage": "cluster",
                    "current": 0,
                    "total": 100,
                    "unit": "percent",
                    "percent": 70,
                    "message": "Clustering detected faces by identity...",
                    "faces_found": face_count,
                    "rate": 0.0,
                    "eta_seconds": None,
                },
                force=True,
            )

            def _on_group_progress(current: int, total: int, message: str) -> None:
                if self._is_stopped():
                    return
                pct = self._compute_weighted_percent("copy", int(current), int(total), 83)
                self.detail_progress.emit(2, int(current), int(total), str(message))
                self.progress_update.emit(pct)
                self.status_update.emit(str(message))
                if not saw_reorg_info:
                    _emit_stage(
                        {
                            "step": 2,
                            "substage": "copy",
                            "current": int(current),
                            "total": int(total),
                            "unit": "files",
                            "percent": pct,
                            "message": str(message),
                            "faces_found": face_count,
                            "rate": 0.0,
                            "eta_seconds": None,
                        },
                        force=(total > 0 and int(current) >= int(total)),
                    )

            def _on_reorg_info(info: dict[str, Any]) -> None:
                nonlocal saw_reorg_info
                if self._is_stopped():
                    return
                saw_reorg_info = True
                sub = str(info.get("substage", info.get("phase", "copy")))
                cur = int(info.get("current", 0))
                tot = int(info.get("total", 0))
                pct = self._compute_weighted_percent(sub, cur, tot, 80)
                payload = dict(info)
                payload.setdefault("step", 2)
                payload["substage"] = sub
                payload["percent"] = pct
                payload.setdefault("faces_found", face_count)
                self.progress_update.emit(pct)
                msg = str(payload.get("message", ""))
                if msg:
                    self.status_update.emit(msg)
                _emit_stage(payload)

            persons_dict, processed_folder = _call_with_supported_kwargs(
                reorganize_by_person,
                output_folder,
                input_folder=self.input_folder,
                similarity_threshold=self.similarity_threshold,
                min_group_faces=self.min_group_faces,
                progress_callback=_on_group_progress,
                progress_info_callback=_on_reorg_info,
                stop_event=self._stop_event,
            )

            if self._is_stopped():
                # Keep checkpoint so user can still resume without re-running Step 1
                self.finished_stopped.emit()
                return

            person_count = len(persons_dict) if persons_dict else 0
            APP_LOGGER.info("Step 2 completed: %d person clusters", person_count)
            self.progress_update.emit(99)

            # Step 3: Cleanup filenames & remove intermediate folder ONLY after clean completion
            self.status_update.emit("Finalizing organized folders...")
            self.detail_progress.emit(3, 0, 0, "Cleaning filenames & finalizing...")
            self.progress_update.emit(99)
            _emit_stage(
                {
                    "step": 3,
                    "substage": "finalize",
                    "current": 99,
                    "total": 100,
                    "unit": "percent",
                    "percent": 99,
                    "message": "Cleaning filenames & finalizing...",
                    "faces_found": face_count,
                    "persons_found": person_count,
                    "rate": 0.0,
                    "eta_seconds": None,
                },
                force=True,
            )

            if processed_folder and os.path.exists(processed_folder):
                clean_filenames(processed_folder)

            if os.path.exists(output_folder):
                try:
                    remove_checkpoint_files(output_folder)
                    shutil.rmtree(output_folder)
                except OSError as exc:
                    APP_LOGGER.warning("Could not remove intermediate folder %s: %s", output_folder, exc)

            if self._is_stopped():
                self.finished_stopped.emit()
                return

            self.progress_update.emit(100)
            APP_LOGGER.info(
                "Processing complete: folder=%s persons=%d faces=%d",
                processed_folder,
                person_count,
                face_count,
            )
            self.results_summary.emit(
                {
                    "processed_folder": processed_folder or "",
                    "person_count": person_count,
                    "face_count": face_count,
                }
            )
            self.finished_success.emit(processed_folder or "", person_count)

        except Exception as exc:
            if self._is_stopped():
                APP_LOGGER.info("Processing stopped by user (checkpoint preserved)")
                self.finished_stopped.emit()
                return
            error_msg = str(exc) or exc.__class__.__name__
            APP_LOGGER.error("Processing failed: %s\n%s", error_msg, traceback.format_exc())
            self.finished_error.emit(error_msg)


class RepEmbeddingWorker(QThread):
    """Computes representative-face embeddings asynchronously when an older output lacks cache."""

    embeddings_ready = pyqtSignal(str, dict)  # processed_folder, embeddings_map

    def __init__(
        self,
        processed_folder: str,
        *,
        prefer_gpu: bool = True,
        model_name: str = "buffalo_l",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.processed_folder = processed_folder
        self.prefer_gpu = bool(prefer_gpu)
        self.model_name = str(model_name or "buffalo_l")

    def run(self) -> None:
        try:
            embeddings = compute_rep_embeddings_from_folder(
                self.processed_folder,
                prefer_gpu=self.prefer_gpu,
                model_name=self.model_name,
            )
            if embeddings:
                self.embeddings_ready.emit(self.processed_folder, embeddings)
        except Exception as exc:
            APP_LOGGER.debug("Background similarity check skipped for %s: %s", self.processed_folder, exc)


# ---------------------------------------------------------------------------
# Main Workspace View
# ---------------------------------------------------------------------------

class MainView(QWidget):
    """Primary workspace: empty-state DropZone or KPI Strip + People Gallery."""

    folder_selected = pyqtSignal(str, str)  # folder_name, folder_path
    input_folder_changed = pyqtSignal(str)
    scan_updated = pyqtSignal(str, dict)
    counts_updated = pyqtSignal(dict)
    processing_state_changed = pyqtSignal(bool)
    output_ready_changed = pyqtSignal(bool)
    diagnostics_requested = pyqtSignal(dict)
    merge_requested = pyqtSignal(str, str, str, str)  # src_name, src_path, tgt_name, tgt_path
    suggested_merge_requested = pyqtSignal(str, str, str, str, float, object)
    merge_threshold_changed = pyqtSignal(int)
    checkpoint_changed = pyqtSignal(object)

    INITIAL_CARDS_LIMIT = 120
    CARD_PAGE_SIZE = 80

    FILTER_TITLES = {
        "all": "All People",
        "multi": "Multi-Photo",
        "group": "Group Photos",
        "single": "Single Photos",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.selected_folder: str | None = None
        self.processed_folder: str | None = None
        self.processing_thread: ProcessingThread | None = None
        self.scan_worker: FolderScanWorker | None = None
        self.rep_embedding_worker: RepEmbeddingWorker | None = None
        self.settings: dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.last_scan_summary: dict[str, Any] = {}
        self.last_face_count: int = 0
        self.last_error_msg: str = ""
        self._suppress_merge_slider = False

        self.all_folders: list[tuple[str, str, int]] = []
        self.visible_cards: list[PersonCard] = []
        self._pending_cards: list[tuple[str, str, int]] = []
        self.rep_embeddings: dict[str, Any] = {}
        self.merge_suggestions: list[dict[str, Any]] = []
        self.dismissed_merge_pairs: set[tuple[str, str]] = set()
        self.active_filter: str = "all"
        self.search_query: str = ""

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._init_ui()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Empty-state container (shown before a folder is chosen)
        self.empty_container = QWidget()
        empty_layout = QVBoxLayout(self.empty_container)
        empty_layout.setContentsMargins(24, 24, 24, 24)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.drop_zone = DropZone(accept_drops=False)
        self.drop_zone.clicked.connect(self.browse_folder)
        self.drop_zone.folder_dropped.connect(self.set_folder)
        empty_layout.addWidget(self.drop_zone, alignment=Qt.AlignmentFlag.AlignCenter)

        root.addWidget(self.empty_container, stretch=1)

        # Active workspace container (shown after a folder is chosen or results loaded)
        self.workspace_container = QWidget()
        self.workspace_container.setVisible(False)
        ws_layout = QVBoxLayout(self.workspace_container)
        ws_layout.setContentsMargins(24, 18, 24, 18)
        ws_layout.setSpacing(14)

        self.progress_strip = LiveProgressStrip()
        self.progress_strip.diagnostics_requested.connect(self._emit_diagnostics_request)
        ws_layout.addWidget(self.progress_strip)

        self.kpi_strip = KpiStrip()
        ws_layout.addWidget(self.kpi_strip)

        # Gallery header (hidden until organized results exist)
        self.gallery_header_widget = QWidget()
        gallery_header = QHBoxLayout(self.gallery_header_widget)
        gallery_header.setContentsMargins(2, 4, 2, 0)
        gallery_header.setSpacing(10)

        self.gallery_title = QLabel("All People")
        self.gallery_title.setFont(ui_font(18, QFont.Weight.Bold))
        gallery_header.addWidget(self.gallery_title)

        self.results_count = QLabel("")
        self.results_count.setFont(ui_font(13))
        self.results_count.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.results_count.setAcceptDrops(False)
        gallery_header.addWidget(self.results_count)

        gallery_header.addStretch()

        self.gallery_controls_widget = QWidget()
        self.gallery_controls_widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        controls_layout = QHBoxLayout(self.gallery_controls_widget)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(10)

        merge_slider_lbl = QLabel("Merge >=")
        merge_slider_lbl.setFont(ui_font(12, QFont.Weight.Medium))
        merge_slider_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        merge_slider_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        merge_slider_lbl.setAcceptDrops(False)
        controls_layout.addWidget(merge_slider_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.merge_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.merge_threshold_slider.setRange(50, 98)
        self.merge_threshold_slider.setSingleStep(1)
        self.merge_threshold_slider.setPageStep(5)
        self.merge_threshold_slider.setValue(int(self.settings.get("merge_suggestion_threshold", 80)))
        self.merge_threshold_slider.setFixedWidth(96)
        self.merge_threshold_slider.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.merge_threshold_slider.setAcceptDrops(False)
        self.merge_threshold_slider.setToolTip("Adjust minimum similarity % for merge suggestions")
        self.merge_threshold_slider.valueChanged.connect(self._on_gallery_merge_slider_changed)
        controls_layout.addWidget(self.merge_threshold_slider, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.merge_threshold_pill = QLabel(f"{int(self.settings.get('merge_suggestion_threshold', 80))}%")
        self.merge_threshold_pill.setObjectName("SettingsValuePill")
        self.merge_threshold_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.merge_threshold_pill.setFixedHeight(26)
        self.merge_threshold_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.merge_threshold_pill.setAcceptDrops(False)
        controls_layout.addWidget(self.merge_threshold_pill, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.gallery_hint = QLabel("Drag to merge")
        self.gallery_hint.setFont(ui_font(12))
        self.gallery_hint.setStyleSheet(f"color: {COLORS['text_muted']};")
        self.gallery_hint.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.gallery_hint.setAcceptDrops(False)
        controls_layout.addWidget(self.gallery_hint, alignment=Qt.AlignmentFlag.AlignVCenter)

        gallery_header.addWidget(self.gallery_controls_widget)
        self.gallery_header_widget.setVisible(False)
        ws_layout.addWidget(self.gallery_header_widget)

        # Full-width centered empty / loading placeholder
        self.placeholder_label = QLabel("")
        self.placeholder_label.setFont(ui_font(13))
        self.placeholder_label.setStyleSheet(f"color: {COLORS['text_muted']}; padding: 48px 24px;")
        self.placeholder_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder_label.setWordWrap(True)
        self.placeholder_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.placeholder_label.setVisible(False)
        ws_layout.addWidget(self.placeholder_label, stretch=1)

        # Scrollable People Gallery (separated Suggested Merges section + PersonCard grid)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.results_widget = QWidget()
        self.results_widget.setObjectName("ResultsGridContainer")
        self.results_widget.setStyleSheet("#ResultsGridContainer { background: transparent; }")
        self.results_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        results_root = QVBoxLayout(self.results_widget)
        results_root.setContentsMargins(2, 0, 2, 12)
        results_root.setSpacing(14)

        self.suggestions_section = QWidget()
        self.suggestions_section.setVisible(False)
        sug_col = QVBoxLayout(self.suggestions_section)
        sug_col.setContentsMargins(0, 0, 0, 0)
        sug_col.setSpacing(10)

        sug_heading = QLabel("Suggested Merges")
        sug_heading.setFont(ui_font(13, QFont.Weight.DemiBold))
        sug_heading.setStyleSheet(f"color: {COLORS['text_secondary']};")
        sug_col.addWidget(sug_heading)

        self.suggestions_grid = QWidget()
        self.suggestions_grid.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.suggestions_layout = FlowLayout(self.suggestions_grid, margin=0, spacing=12)
        sug_col.addWidget(self.suggestions_grid)

        sug_divider = QFrame()
        sug_divider.setObjectName("SectionDivider")
        sug_divider.setFixedHeight(1)
        sug_col.addSpacing(4)
        sug_col.addWidget(sug_divider)
        results_root.addWidget(self.suggestions_section)

        self.cards_grid_widget = QWidget()
        self.cards_grid_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.results_layout = FlowLayout(self.cards_grid_widget, margin=0, spacing=16)
        results_root.addWidget(self.cards_grid_widget)
        results_root.addStretch()

        self.scroll_area.setWidget(self.results_widget)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self._on_scroll_value_changed)
        ws_layout.addWidget(self.scroll_area, stretch=1)

        root.addWidget(self.workspace_container, stretch=1)

        self._show_placeholder("Select a folder and click Start Organizing to group your photos by person.")

    # ------------------------------------------------------------------
    # Settings, Checkpoint & Folder Selection
    # ------------------------------------------------------------------

    def _current_settings_hash(self) -> str:
        return compute_settings_hash(
            model_name=str(self.settings.get("model_name", "buffalo_l")),
            det_size=(640, 640),
            recursive=bool(self.settings.get("recursive", True)),
            min_face_size=50,
            min_confidence=0.7,
            min_face_ratio=0.005,
            foreground_ratio_threshold=0.05,
            blur_threshold=50,
        )

    def check_resume_state(self) -> dict[str, Any] | None:
        """Inspect whether an incomplete compatible checkpoint exists for ``selected_folder``."""
        info: dict[str, Any] | None = None
        if self.selected_folder:
            output_folder = os.path.join(self.selected_folder, "face_detection_output")
            try:
                info = inspect_checkpoint(output_folder, settings_hash=self._current_settings_hash())
            except Exception as exc:
                APP_LOGGER.debug("Checkpoint inspection failed for %s: %s", output_folder, exc)
                info = None
        self.checkpoint_changed.emit(info)
        return info

    def _on_gallery_merge_slider_changed(self, value: int) -> None:
        val = max(50, min(98, int(value)))
        self.merge_threshold_pill.setText(f"{val}%")
        self.settings["merge_suggestion_threshold"] = val
        if not self._suppress_merge_slider:
            self.merge_threshold_changed.emit(val)
        if self.all_folders:
            self._render_filtered_cards()

    def update_settings(self, new_settings: dict[str, Any]) -> None:
        prev_recursive = self.settings.get("recursive", True)
        prev_merge = int(self.settings.get("merge_suggestion_threshold", 80))
        prev_model = str(self.settings.get("model_name", "buffalo_l"))
        self.settings.update(new_settings)
        new_merge = max(50, min(98, int(round(float(self.settings.get("merge_suggestion_threshold", 80))))))
        self.settings["merge_suggestion_threshold"] = new_merge
        new_model = str(self.settings.get("model_name") or "buffalo_l")
        self.settings["model_name"] = new_model

        if self.merge_threshold_slider.value() != new_merge:
            self._suppress_merge_slider = True
            try:
                self.merge_threshold_slider.setValue(new_merge)
                self.merge_threshold_pill.setText(f"{new_merge}%")
            finally:
                self._suppress_merge_slider = False
        elif prev_merge != new_merge:
            self.merge_threshold_pill.setText(f"{new_merge}%")

        min_group = int(self.settings.get("min_group_faces", 3))
        self.kpi_strip.set_min_group_faces(min_group)
        self.counts_updated.emit(self._compute_filter_counts())

        if prev_merge != new_merge and self.all_folders:
            self._render_filtered_cards()

        if self.selected_folder and prev_recursive != self.settings.get("recursive", True):
            self._start_async_scan(self.selected_folder)
        elif self.selected_folder and prev_model != new_model:
            self.check_resume_state()

    def browse_folder(self) -> None:
        start_dir = self.selected_folder or ""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Folder Containing Photos",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder: str) -> None:
        if not folder or not os.path.isdir(folder):
            return

        # Cancel any previous scan worker safely
        if self.scan_worker is not None and self.scan_worker.isRunning():
            self.scan_worker.cancel()

        self.selected_folder = os.path.normpath(folder)
        self.processed_folder = None
        self.last_face_count = 0
        self.last_error_msg = ""
        self.all_folders = []
        self.rep_embeddings = {}
        self.merge_suggestions = []
        self.dismissed_merge_pairs = set()
        self.clear_results()

        self.empty_container.setVisible(False)
        self.workspace_container.setVisible(True)
        self.progress_strip.reset_idle()
        self.kpi_strip.set_scanning()
        self.output_ready_changed.emit(False)
        self.counts_updated.emit({"all": 0, "multi": 0, "group": 0, "single": 0})
        self._show_placeholder("Scanning folder for supported images...")

        self.input_folder_changed.emit(self.selected_folder)
        self._start_async_scan(self.selected_folder)

    def _start_async_scan(self, folder_path: str) -> None:
        recursive = bool(self.settings.get("recursive", True))
        worker = FolderScanWorker(folder_path, recursive=recursive, parent=self)
        worker.scan_complete.connect(self._on_scan_complete)
        worker.scan_error.connect(self._on_scan_error)
        self.scan_worker = worker
        worker.start()

    def _on_scan_complete(self, folder_path: str, summary: dict[str, Any]) -> None:
        if os.path.normpath(folder_path) != self.selected_folder:
            return

        self.last_scan_summary = dict(summary)
        min_group = int(self.settings.get("min_group_faces", 3))
        self.kpi_strip.set_scan_metrics(summary, min_group_faces=min_group)
        self.scan_updated.emit(folder_path, summary)
        ckpt = self.check_resume_state()

        total = int(summary.get("total_images", 0))
        if not self.all_folders:
            if total > 0:
                if (
                    ckpt
                    and ckpt.get("compatible")
                    and not ckpt.get("completed")
                    and int(ckpt.get("processed_count", 0)) > 0
                ):
                    cached = int(ckpt.get("processed_count", 0))
                    faces_cached = int(ckpt.get("face_count", 0))
                    self._show_placeholder(
                        f"Paused run found: {cached:,} / {total:,} photos cached ({faces_cached:,} faces) — "
                        "click Resume Organizing to continue, or Start Fresh."
                    )
                else:
                    self._show_placeholder(
                        f"Ready to organize {total:,} photos — click Start Organizing in the top bar."
                    )
            else:
                self._show_placeholder(
                    "No supported photos found in this folder (check Subfolder setting or select another folder)."
                )

    def _on_scan_error(self, folder_path: str, error_msg: str) -> None:
        if os.path.normpath(folder_path) != self.selected_folder:
            return
        APP_LOGGER.warning("Folder scan error on %s: %s", folder_path, error_msg)
        self._show_placeholder(f"Could not scan folder: {error_msg}")

    def count_images(self, folder: str) -> int:
        """Return total supported image count in ``folder`` respecting recursive setting."""
        summary = scan_folder_summary(folder, recursive=bool(self.settings.get("recursive", True)))
        return int(summary.get("total_images", 0))

    def count_folder_images(self, folder_path: str) -> int:
        """Count images in a single organized person/group folder (excluding representative face)."""
        count = 0
        try:
            with os.scandir(folder_path) as it:
                for entry in it:
                    fname = entry.name
                    if "_representative_face" in fname:
                        continue
                    if os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS and entry.is_file():
                        count += 1
        except OSError:
            pass
        return count

    # ------------------------------------------------------------------
    # Processing Lifecycle
    # ------------------------------------------------------------------

    def start_processing(self, *, force_fresh: bool = False) -> None:
        if not self.selected_folder:
            return
        if not PROCESSING_AVAILABLE:
            show_error_with_diagnostics(
                self,
                "Missing Dependencies",
                f"Face processing dependencies could not be loaded:\n{IMPORT_ERROR}",
                extra_summary={"import_error": IMPORT_ERROR},
            )
            return
        if self.processing_thread and self.processing_thread.isRunning():
            return

        total = int(self.last_scan_summary.get("total_images", 0))
        if total <= 0:
            total = self.count_images(self.selected_folder)
        if total == 0:
            QMessageBox.warning(self, "No Photos Found", "No supported photos were found in the selected folder.")
            return

        if force_fresh:
            temp_out = os.path.join(self.selected_folder, "face_detection_output")
            try:
                remove_checkpoint_files(temp_out)
                if os.path.exists(temp_out):
                    shutil.rmtree(temp_out, ignore_errors=True)
            except OSError as exc:
                APP_LOGGER.warning("Could not remove checkpoint folder %s: %s", temp_out, exc)
            self.checkpoint_changed.emit(None)

        # Clear previous organized output cleanly before starting a run
        output_folder = os.path.join(self.selected_folder, "all_images_processed")
        if os.path.exists(output_folder):
            try:
                shutil.rmtree(output_folder)
            except OSError as exc:
                APP_LOGGER.warning("Could not delete previous output folder %s: %s", output_folder, exc)

        self.processed_folder = None
        self.all_folders = []
        self.last_face_count = 0
        self.last_error_msg = ""
        self.clear_results()
        self._show_placeholder("Organizing photos by face...")
        self.output_ready_changed.emit(False)
        self.processing_state_changed.emit(True)
        self.progress_strip.start_run()

        thread = ProcessingThread(
            self.selected_folder,
            similarity_threshold=float(self.settings.get("similarity_threshold", 0.50)),
            recursive=bool(self.settings.get("recursive", True)),
            min_group_faces=int(self.settings.get("min_group_faces", 3)),
            prefer_gpu=bool(self.settings.get("prefer_gpu", True)),
            model_name=str(self.settings.get("model_name", "buffalo_l")),
            resume=not force_fresh,
            parent=self,
        )
        thread.status_update.connect(self.on_status_update)
        thread.progress_update.connect(self.on_progress_update)
        thread.detail_progress.connect(self.on_detail_progress)
        thread.stage_progress.connect(self.on_stage_progress)
        thread.results_summary.connect(self.on_results_summary)
        thread.finished_success.connect(self.on_processing_success)
        thread.finished_error.connect(self.on_processing_error)
        thread.finished_stopped.connect(self.on_processing_stopped)
        self.processing_thread = thread
        thread.start()

    def stop_processing(self) -> None:
        if self.processing_thread and self.processing_thread.isRunning():
            self.processing_thread.request_stop()
            self.progress_strip.message_label.setText("Stopping gracefully (saving checkpoint)...")

    def on_status_update(self, message: str) -> None:
        self.progress_strip.message_label.setText(message)

    def on_progress_update(self, value: int) -> None:
        self.progress_strip.progress_bar.setValue(max(0, min(100, int(value))))

    def on_detail_progress(self, step: int, current: int, total: int, message: str) -> None:
        pct = self.progress_strip.progress_bar.value()
        self.progress_strip.update_progress(step, current, total, message, pct)

    def on_stage_progress(self, info: dict[str, Any]) -> None:
        self.progress_strip.update_stage_progress(info)
        faces_found = info.get("faces_found")
        if faces_found is not None and int(faces_found) > 0:
            self.last_face_count = int(faces_found)
            self.kpi_strip.faces_card.set_data(f"{int(faces_found):,}", "Detected & embedded")
        persons_found = info.get("persons_found")
        if persons_found is not None and int(persons_found) > 0:
            self.kpi_strip.people_card.set_data(f"{int(persons_found):,}", "Identified clusters")

    def on_results_summary(self, summary: dict[str, Any]) -> None:
        self.last_face_count = int(summary.get("face_count", 0))

    def on_processing_success(self, processed_folder: str, person_count: int) -> None:
        self.processing_state_changed.emit(False)
        self.processed_folder = processed_folder or None
        self.check_resume_state()

        if self.processed_folder and os.path.exists(self.processed_folder):
            self.output_ready_changed.emit(True)
            displayed = self.load_person_folders(self.processed_folder)
            has_group = any(name == "all_group_photos" for name, _, _ in self.all_folders)
            people_word = "person" if displayed == 1 else "people"
            group_part = ", 1 group folder" if has_group else ""
            self.progress_strip.set_completed(
                f"Organized into {displayed} {people_word}{group_part} ({self.last_face_count:,} faces)"
            )
        else:
            self.output_ready_changed.emit(False)
            self.progress_strip.set_completed("Scan complete — no faces met the detection threshold")
            self._show_placeholder("No recognizable faces were detected in the selected photos.")

    def on_processing_error(self, error_msg: str) -> None:
        self.processing_state_changed.emit(False)
        self.last_error_msg = error_msg
        self.progress_strip.set_error(error_msg)
        self.check_resume_state()
        show_error_with_diagnostics(
            self,
            "Organization Failed",
            f"Processing failed:\n\n{error_msg}",
            extra_summary={
                "last_error": error_msg,
                "selected_folder": self.selected_folder or "",
                "settings": self.settings,
            },
        )

    def on_processing_stopped(self) -> None:
        self.processing_state_changed.emit(False)
        ckpt = self.check_resume_state()
        total = int(self.last_scan_summary.get("total_images", 0))
        if (
            ckpt
            and ckpt.get("compatible")
            and not ckpt.get("completed")
            and int(ckpt.get("processed_count", 0)) > 0
        ):
            cached = int(ckpt.get("processed_count", 0))
            self.progress_strip.set_stopped(
                f"Paused at {cached:,} / {total:,} photos — click Resume Organizing to continue"
            )
            self._show_placeholder(
                f"Paused with {cached:,} / {total:,} photos saved. Click Resume Organizing to continue, or Start Fresh."
            )
        else:
            self.progress_strip.set_stopped("Organization stopped by user")
            self._show_placeholder(
                f"Stopped. Ready to organize {total:,} photos whenever you want to run again."
            )

    def _emit_diagnostics_request(self) -> None:
        self.diagnostics_requested.emit(
            {
                "last_error": self.last_error_msg,
                "selected_folder": self.selected_folder or "",
                "settings": self.settings,
            }
        )

    # ------------------------------------------------------------------
    # Gallery Loading, Filtering & Renaming
    # ------------------------------------------------------------------

    def clear_results(self) -> None:
        self.visible_cards = []
        self._pending_cards = []
        for lay in (self.suggestions_layout, self.results_layout):
            while lay.count():
                item = lay.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.hide()
                    widget.setParent(None)
                    widget.deleteLater()
        self.suggestions_section.setVisible(False)
        self.suggestions_grid.setMinimumHeight(0)
        self.cards_grid_widget.setMinimumHeight(0)
        self.results_widget.update()

    def _show_placeholder(self, text: str) -> None:
        self.clear_results()
        has_folders = bool(self.all_folders)
        self.gallery_header_widget.setVisible(has_folders)
        self.gallery_controls_widget.setVisible(False)
        self.scroll_area.setVisible(False)
        self.placeholder_label.setText(text)
        self.placeholder_label.setVisible(True)

    def _compute_filter_counts(self) -> dict[str, int]:
        person_folders = [entry for entry in self.all_folders if entry[0] != "all_group_photos"]
        group_folders = [entry for entry in self.all_folders if entry[0] == "all_group_photos"]
        return {
            "all": len(self.all_folders),
            "multi": sum(1 for _, _, cnt in person_folders if cnt > 1),
            "group": sum(cnt for _, _, cnt in group_folders),
            "single": sum(1 for _, _, cnt in person_folders if cnt == 1),
        }

    def load_person_folders(self, processed_folder: str) -> int:
        """Scan organized person/group folders, update KPIs/sidebar counts, and render."""
        self.processed_folder = processed_folder
        self.empty_container.setVisible(False)
        self.workspace_container.setVisible(True)
        self.all_folders = []

        if not processed_folder or not os.path.exists(processed_folder):
            self.counts_updated.emit({"all": 0, "multi": 0, "group": 0, "single": 0})
            self._show_placeholder("No organized results folder found.")
            return 0

        self.output_ready_changed.emit(True)

        folders: list[tuple[str, str, int]] = []
        try:
            with os.scandir(processed_folder) as it:
                for entry in it:
                    item = entry.name
                    if item in ("face_detection_output", "__pycache__") or item.startswith("."):
                        continue
                    if not entry.is_dir(follow_symlinks=False):
                        continue
                    image_count = self.count_folder_images(entry.path)
                    if image_count > 0:
                        folders.append((item, entry.path, image_count))
        except OSError as exc:
            APP_LOGGER.warning("Failed listing processed folder %s: %s", processed_folder, exc)

        # People sorted by count descending, group bucket at end of "All People"
        folders.sort(key=lambda x: (x[0] == "all_group_photos", -x[2], x[0].lower()))
        self.all_folders = folders
        self.rep_embeddings = self._load_rep_embeddings(processed_folder)

        counts = self._compute_filter_counts()
        self.counts_updated.emit(counts)

        # Update KPI strip cleanly
        person_count = sum(1 for name, _, _ in folders if name != "all_group_photos")
        total_photos = int(self.last_scan_summary.get("total_images", 0))
        if total_photos == 0:
            # Fallback if loaded directly without prior scan
            unique_names: set[str] = set()
            for _, fpath, _ in folders:
                try:
                    with os.scandir(fpath) as fit:
                        for fentry in fit:
                            fname = fentry.name
                            if "_representative_face" not in fname and os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS:
                                unique_names.add(fname)
                except OSError:
                    pass
            total_photos = len(unique_names)

        self.kpi_strip.set_run_metrics(
            photos=total_photos,
            faces=self.last_face_count,
            people=person_count,
            groups=counts["group"],
            min_group_faces=int(self.settings.get("min_group_faces", 3)),
        )

        self._render_filtered_cards()

        # If loaded without cached embeddings, extract from representative faces asynchronously
        if not self.rep_embeddings and person_count >= 2 and PROCESSING_AVAILABLE:
            rep_ready_count = 0
            for fname, fpath, _ in folders:
                if fname == "all_group_photos":
                    continue
                if any((Path(fpath) / f"{fname}_representative_face{ext}").is_file() for ext in (".jpg", ".jpeg", ".png")):
                    rep_ready_count += 1
                    if rep_ready_count >= 2:
                        break
            if rep_ready_count >= 2:
                self._start_rep_embedding_worker(processed_folder)

        return person_count

    @staticmethod
    def _load_rep_embeddings(processed_folder: str) -> dict[str, Any]:
        emb_path = os.path.join(processed_folder, "person_rep_embeddings.pkl")
        if not os.path.isfile(emb_path):
            return {}
        try:
            with open(emb_path, "rb") as fh:
                data = pickle.load(fh)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _start_rep_embedding_worker(self, processed_folder: str) -> None:
        if self.rep_embedding_worker is not None and self.rep_embedding_worker.isRunning():
            return
        prefer_gpu = bool(self.settings.get("prefer_gpu", True))
        model_name = str(self.settings.get("model_name", "buffalo_l"))
        worker = RepEmbeddingWorker(
            processed_folder,
            prefer_gpu=prefer_gpu,
            model_name=model_name,
            parent=self,
        )
        worker.embeddings_ready.connect(self._on_rep_embeddings_ready)
        self.rep_embedding_worker = worker
        worker.start()

    def _on_rep_embeddings_ready(self, processed_folder: str, embeddings: dict[str, Any]) -> None:
        if processed_folder != self.processed_folder or not embeddings:
            return
        self.rep_embeddings = dict(embeddings)
        self._render_filtered_cards()

    def _on_suggestion_dismissed(self, left_name: str, right_name: str) -> None:
        self.dismissed_merge_pairs.add(tuple(sorted((left_name, right_name))))
        self._render_filtered_cards()

    def _make_person_card(
        self,
        folder_name: str,
        folder_path: str,
        image_count: int,
        *,
        card_width: int = PersonCard.CARD_WIDTH,
        card_height: int = PersonCard.CARD_HEIGHT,
    ) -> PersonCard:
        card = PersonCard(
            folder_name,
            folder_path,
            image_count,
            card_width=card_width,
            card_height=card_height,
        )
        card.clicked.connect(self.folder_selected.emit)
        card.rename_requested.connect(self._on_card_rename_requested)
        card.merge_requested.connect(self.merge_requested.emit)
        self.visible_cards.append(card)
        return card

    def set_filter(self, filter_key: str) -> None:
        if filter_key not in self.FILTER_TITLES:
            filter_key = "all"
        self.active_filter = filter_key
        if self.all_folders:
            self._render_filtered_cards()
        else:
            title = self.FILTER_TITLES[filter_key]
            if filter_key == "group":
                title = f"Group Photos ({int(self.settings.get('min_group_faces', 3))}+)"
            self.gallery_title.setText(title)

    def set_search_query(self, query: str) -> None:
        self.search_query = (query or "").strip().lower()
        if self.all_folders:
            self._render_filtered_cards()

    def _matches_active_filter(self, folder_name: str, image_count: int) -> bool:
        if self.active_filter == "multi":
            return folder_name != "all_group_photos" and image_count > 1
        if self.active_filter == "group":
            return folder_name == "all_group_photos" and image_count > 0
        if self.active_filter == "single":
            return folder_name != "all_group_photos" and image_count == 1
        return True

    def _render_filtered_cards(self) -> None:
        self.clear_results()

        min_group = int(self.settings.get("min_group_faces", 3))
        if self.active_filter == "group":
            self.gallery_title.setText(f"Group Photos ({min_group}+)")
        else:
            self.gallery_title.setText(self.FILTER_TITLES.get(self.active_filter, "All People"))

        filtered: list[tuple[str, str, int]] = []
        for folder_name, folder_path, image_count in self.all_folders:
            if not self._matches_active_filter(folder_name, image_count):
                continue
            if self.search_query:
                display = format_person_display_name(folder_name).lower()
                if self.search_query not in folder_name.lower() and self.search_query not in display:
                    continue
            filtered.append((folder_name, folder_path, image_count))

        if not filtered:
            self.merge_suggestions = []
            noun = "item"
            self.results_count.setText(f"•  0 items")
            if self.search_query:
                self._show_placeholder(f"No people match \"{self.search_query}\".")
            else:
                self._show_placeholder("No folders in this view.")
            return

        folder_lookup = {name: (fpath, cnt) for name, fpath, cnt in filtered}
        visible_counts = {name: cnt for name, _, cnt in filtered}
        merge_threshold = float(self.settings.get("merge_suggestion_threshold", 80))
        suggestions = compute_merge_suggestions(
            self.rep_embeddings,
            min_similarity_pct=merge_threshold,
            folder_counts=visible_counts,
            dismissed_pairs=self.dismissed_merge_pairs,
        )
        self.merge_suggestions = suggestions

        noun = "item" if len(filtered) == 1 else "items"
        if suggestions:
            self.results_count.setText(
                f"•  {len(filtered)} {noun}  •  {len(suggestions)} suggested merge"
                + ("" if len(suggestions) == 1 else "s")
            )
        else:
            self.results_count.setText(f"•  {len(filtered)} {noun}")

        self.placeholder_label.setVisible(False)
        self.scroll_area.setVisible(True)
        self.gallery_header_widget.setVisible(True)
        self.gallery_controls_widget.setVisible(True)

        paired_names: set[str] = set()
        for sug in suggestions:
            left_name = sug["left"]
            right_name = sug["right"]
            if left_name not in folder_lookup or right_name not in folder_lookup:
                continue
            l_path, l_cnt = folder_lookup[left_name]
            r_path, r_cnt = folder_lookup[right_name]
            left_card = self._make_person_card(
                left_name, l_path, l_cnt, card_width=160, card_height=200
            )
            right_card = self._make_person_card(
                right_name, r_path, r_cnt, card_width=160, card_height=200
            )
            pair_widget = MergeSuggestionPairWidget(left_card, right_card, sug["similarity_pct"])
            pair_widget.merge_clicked.connect(self.suggested_merge_requested.emit)
            pair_widget.dismiss_clicked.connect(self._on_suggestion_dismissed)
            self.suggestions_layout.addWidget(pair_widget)
            paired_names.add(left_name)
            paired_names.add(right_name)

        self.suggestions_section.setVisible(self.suggestions_layout.count() > 0)

        unpaired = [
            (folder_name, folder_path, image_count)
            for folder_name, folder_path, image_count in filtered
            if folder_name not in paired_names
        ]
        initial_batch = unpaired[: self.INITIAL_CARDS_LIMIT]
        self._pending_cards = unpaired[self.INITIAL_CARDS_LIMIT :]

        for folder_name, folder_path, image_count in initial_batch:
            card = self._make_person_card(folder_name, folder_path, image_count)
            self.results_layout.addWidget(card)

        self._update_layout()
        QTimer.singleShot(0, self._update_layout)

    def _on_scroll_value_changed(self, value: int) -> None:
        if not self._pending_cards:
            return
        sb = self.scroll_area.verticalScrollBar()
        if sb.maximum() <= 0 or value >= sb.maximum() - 400:
            self._maybe_load_more_cards()

    def _maybe_load_more_cards(self) -> int:
        if not self._pending_cards:
            return 0
        batch = self._pending_cards[: self.CARD_PAGE_SIZE]
        self._pending_cards = self._pending_cards[self.CARD_PAGE_SIZE :]
        for folder_name, folder_path, image_count in batch:
            card = self._make_person_card(folder_name, folder_path, image_count)
            self.results_layout.addWidget(card)
        self.results_layout.invalidate()
        self.results_widget.adjustSize()
        self.results_widget.updateGeometry()
        self._update_layout()
        return len(batch)

    def _on_card_rename_requested(self, folder_name: str, folder_path: str) -> None:
        if folder_name == "all_group_photos":
            return
        dlg = RenamePersonDialog(format_person_display_name(folder_name), parent=self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        new_name = dlg.new_name()
        if not new_name:
            return
        try:
            rename_person_folder_on_disk(folder_path, folder_name, new_name)
        except Exception as exc:
            QMessageBox.warning(self, "Rename Person", str(exc))
            return
        self.refresh_folders()

    def open_output_folder(self) -> None:
        if self.processed_folder and os.path.exists(self.processed_folder):
            try:
                open_path_in_system(self.processed_folder)
            except Exception as exc:
                QMessageBox.warning(self, "Open Output", f"Could not open output folder:\n{exc}")

    def refresh_folders(self) -> None:
        if self.processed_folder:
            self.load_person_folders(self.processed_folder)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._update_layout)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_layout()

    def _update_layout(self) -> None:
        vw = max(100, self.scroll_area.viewport().width() - 4)
        if self.suggestions_section.isVisible() and self.suggestions_layout.count() > 0:
            self.suggestions_layout.setGeometry(QRect(0, 0, vw, 0))
            self.suggestions_grid.setMinimumHeight(max(0, self.suggestions_layout.heightForWidth(vw)))
            self.suggestions_layout.invalidate()
            self.suggestions_grid.adjustSize()
            self.suggestions_grid.updateGeometry()
        else:
            self.suggestions_grid.setMinimumHeight(0)

        if self.results_layout.count() > 0:
            self.results_layout.setGeometry(QRect(0, 0, vw, 0))
            self.cards_grid_widget.setMinimumHeight(max(0, self.results_layout.heightForWidth(vw)))
            self.results_layout.invalidate()
            self.cards_grid_widget.adjustSize()
            self.cards_grid_widget.updateGeometry()
        else:
            self.cards_grid_widget.setMinimumHeight(0)

        self.results_widget.adjustSize()
        self.results_widget.updateGeometry()


# ---------------------------------------------------------------------------
# Main Application Window
# ---------------------------------------------------------------------------

class SortMomentsApp(QMainWindow):
    """Sort Moments Astra 6.3 desktop workspace."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Sort Moments")
        self.setMinimumSize(1100, 750)
        self.resize(1300, 850)
        self.setAcceptDrops(True)

        self.app_directory = str(_PROJECT_ROOT)
        self._config_data = self._load_config_data()

        self.cleanup_temp_folders_on_startup()
        self._init_ui()
        self._apply_initial_settings()
        self._check_dependencies()
        if is_running_as_admin():
            APP_LOGGER.warning(
                "Running with Administrator privileges — Windows UIPI blocks Explorer drag-and-drop into elevated apps."
            )

    # ------------------------------------------------------------------
    # Configuration & Temp Cleanup
    # ------------------------------------------------------------------

    def get_config_path(self) -> str:
        """Return writable per-user config path (overridable via SM_CONFIG_PATH)."""
        override = os.environ.get("SM_CONFIG_PATH")
        if override:
            return override
        if sys.platform == "win32":
            base = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SortMoments"
        else:
            base = Path.home() / ".sortmoments"
        base.mkdir(parents=True, exist_ok=True)
        return str(base / "config.json")

    def _legacy_config_path(self) -> str:
        return os.path.join(self.app_directory, ".sort_moments_config.json")

    def _load_config_data(self) -> dict[str, Any]:
        for path in (self.get_config_path(), self._legacy_config_path()):
            if path and os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    if isinstance(data, dict):
                        return data
                except Exception:
                    pass
        return {}

    def _save_config_data(self) -> None:
        config_path = self.get_config_path()
        try:
            Path(config_path).parent.mkdir(parents=True, exist_ok=True)
            with open(config_path, "w", encoding="utf-8") as fh:
                json.dump(self._config_data, fh, indent=2)
        except Exception as exc:
            APP_LOGGER.warning("Could not save config to %s: %s", config_path, exc)

    def load_last_used_folder(self) -> str | None:
        return self._config_data.get("last_used_folder")

    def save_last_used_folder(self, folder_path: str) -> None:
        self._config_data["last_used_folder"] = folder_path
        self._save_config_data()

    def cleanup_temp_folders_on_startup(self) -> None:
        all_images_processed_path = os.path.join(self.app_directory, "all_images_processed")
        if os.path.exists(all_images_processed_path):
            shutil.rmtree(all_images_processed_path, ignore_errors=True)

    def cleanup_temp_folders_on_close(self) -> None:
        all_images_processed_path = os.path.join(self.app_directory, "all_images_processed")
        if os.path.exists(all_images_processed_path):
            shutil.rmtree(all_images_processed_path, ignore_errors=True)

    def closeEvent(self, event) -> None:
        if hasattr(self, "_attention_timer") and self._attention_timer is not None:
            self._attention_timer.stop()
        if hasattr(self, "sidebar") and hasattr(self.sidebar, "stop_animations"):
            self.sidebar.stop_animations()
        if hasattr(self, "main_view"):
            if self.main_view.scan_worker and self.main_view.scan_worker.isRunning():
                self.main_view.scan_worker.cancel()
                self.main_view.scan_worker.wait(5000)
            if self.main_view.processing_thread and self.main_view.processing_thread.isRunning():
                self.main_view.processing_thread.request_stop()
                self.main_view.processing_thread.wait(5000)
            if self.main_view.rep_embedding_worker and self.main_view.rep_embedding_worker.isRunning():
                self.main_view.rep_embedding_worker.wait(15000)
        self.cleanup_temp_folders_on_close()
        event.accept()

    # ------------------------------------------------------------------
    # Workspace Shell Construction
    # ------------------------------------------------------------------

    def _init_ui(self) -> None:
        central = QWidget()
        central.setObjectName("RootWorkspace")
        self.setCentralWidget(central)

        root_row = QHBoxLayout(central)
        root_row.setContentsMargins(0, 0, 0, 0)
        root_row.setSpacing(0)

        # Left 228px Sidebar
        short_ver = "v" + ".".join(APP_VERSION.split(".")[:2])
        self.sidebar = SidebarWidget(version_text=short_ver)
        self.sidebar.filter_selected.connect(self.apply_sidebar_filter)
        self.sidebar.settings_clicked.connect(self.show_settings)
        self.sidebar.diagnostics_clicked.connect(lambda: self.show_diagnostics())
        self.sidebar.model_switch_clicked.connect(self.open_model_switcher)
        root_row.addWidget(self.sidebar)

        # Right Column: Top Bar + Stacked Views
        right_col = QWidget()
        right_col.setObjectName("ContentColumn")
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self.top_bar = TopUtilityBar()
        right_layout.addWidget(self.top_bar)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.main_view = MainView()
        self.stack.addWidget(self.main_view)

        self.folder_view = FolderView()
        self.stack.addWidget(self.folder_view)

        self.settings_view = SettingsView()
        self.stack.addWidget(self.settings_view)

        right_layout.addWidget(self.stack, stretch=1)
        root_row.addWidget(right_col, stretch=1)

        # Whole-window drag & drop overlay
        self.drag_overlay = DragDropOverlay(central)

        # Wire signals
        self.top_bar.browse_clicked.connect(self.main_view.browse_folder)
        self.top_bar.search_changed.connect(self.apply_search_filter)
        self.top_bar.open_output_clicked.connect(self.main_view.open_output_folder)
        self.top_bar.start_clicked.connect(self._on_start_requested)
        self.top_bar.start_fresh_clicked.connect(self._on_start_fresh_requested)
        self.top_bar.stop_clicked.connect(self._on_stop_requested)

        self.main_view.folder_selected.connect(self.show_folder)
        self.main_view.input_folder_changed.connect(self._on_input_folder_changed)
        self.main_view.scan_updated.connect(self._on_scan_updated)
        self.main_view.counts_updated.connect(self._on_counts_updated)
        self.main_view.processing_state_changed.connect(self.top_bar.set_processing)
        self.main_view.output_ready_changed.connect(self.top_bar.set_output_enabled)
        self.main_view.diagnostics_requested.connect(self.show_diagnostics)
        self.main_view.merge_requested.connect(self.handle_merge_request)
        self.main_view.suggested_merge_requested.connect(self.handle_merge_request)
        self.main_view.merge_threshold_changed.connect(self._on_gallery_merge_threshold_changed)
        self.main_view.checkpoint_changed.connect(self._on_checkpoint_changed)

        self.folder_view.back_clicked.connect(self.show_main)
        self.folder_view.folder_renamed.connect(self.on_folder_renamed)

        self.settings_view.back_clicked.connect(self.show_main)
        self.settings_view.settings_changed.connect(self._on_settings_changed)
        self.settings_view.model_switch_requested.connect(self.open_model_switcher)

    def _apply_initial_settings(self) -> None:
        saved_settings = dict(DEFAULT_SETTINGS)
        if isinstance(self._config_data.get("settings"), dict):
            saved_settings.update(self._config_data["settings"])
        self.settings_view.set_settings(saved_settings)
        self.main_view.update_settings(saved_settings)
        self._refresh_hardware_pill(
            bool(saved_settings.get("prefer_gpu", True)),
            model_name=str(saved_settings.get("model_name", "buffalo_l")),
        )

    def _refresh_hardware_pill(self, prefer_gpu: bool, model_name: str | None = None) -> None:
        label, is_gpu = detect_hardware_status(prefer_gpu=prefer_gpu)
        active_model = str(model_name or self.main_view.settings.get("model_name", "buffalo_l"))
        self.sidebar.update_hardware_status(label, is_gpu=is_gpu, model_name=active_model)

    def _check_dependencies(self) -> None:
        if not PROCESSING_AVAILABLE:
            APP_LOGGER.warning("Processing dependencies missing: %s", IMPORT_ERROR)

    # ------------------------------------------------------------------
    # Signal Handlers & Navigation
    # ------------------------------------------------------------------

    def set_folder(self, folder_path: str) -> None:
        """Load a new source folder cleanly from anywhere in the window."""
        if self.main_view.processing_thread and self.main_view.processing_thread.isRunning():
            return
        self.folder_view.clear_content()
        self.stack.setCurrentWidget(self.main_view)
        self.sidebar.set_active_nav(self.main_view.active_filter)
        self.main_view.set_folder(folder_path)

    def _on_input_folder_changed(self, folder_path: str) -> None:
        self.save_last_used_folder(folder_path)
        self.top_bar.set_folder_display(folder_path, "Scanning...")
        self.top_bar.set_resume_available(0)
        self.top_bar.set_can_start(False)

    def _on_checkpoint_changed(self, info: dict[str, Any] | None) -> None:
        if (
            info
            and info.get("compatible")
            and not info.get("completed")
            and int(info.get("processed_count", 0)) > 0
        ):
            self.top_bar.set_resume_available(
                int(info.get("processed_count", 0)),
                int(info.get("total_images", 0)),
            )
        else:
            self.top_bar.set_resume_available(0)

    def _on_scan_updated(self, folder_path: str, summary: dict[str, Any]) -> None:
        total = int(summary.get("total_images", 0))
        sub_cnt = int(summary.get("subfolder_count", 0))
        by_ext = summary.get("by_extension") or {}

        parts = [f"{total:,} photo" + ("" if total == 1 else "s")]
        if sub_cnt > 0:
            parts.append(f"{sub_cnt} subfolder" + ("" if sub_cnt == 1 else "s"))
        if by_ext:
            exts = "/".join(ext.lstrip(".").upper() for ext in sorted(by_ext.keys())[:3])
            if len(by_ext) > 3:
                exts += "+"
            parts.append(exts)

        self.top_bar.set_folder_display(folder_path, " • ".join(parts))
        self.top_bar.set_can_start(total > 0 and PROCESSING_AVAILABLE)

    def _on_counts_updated(self, counts: dict[str, int]) -> None:
        min_group = int(self.main_view.settings.get("min_group_faces", 3))
        self.sidebar.update_counts(counts, min_group_faces=min_group)

    def _on_start_requested(self) -> None:
        model_name = str(self.main_view.settings.get("model_name", "buffalo_l"))
        if model_name != "buffalo_l" and not is_model_pack_installed(model_name):
            if not self.open_model_switcher(preselect=model_name):
                return
        self.show_main()
        self.main_view.start_processing()

    def open_model_switcher(self, preselect: str | None = None) -> bool:
        if self.main_view.processing_thread and self.main_view.processing_thread.isRunning():
            QMessageBox.information(
                self,
                "Organization Running",
                "Stop the current run before switching the AI face recognition model.",
            )
            return False

        current = str(self.main_view.settings.get("model_name", "buffalo_l"))
        dlg = ModelSwitcherDialog(current_model=current, parent=self)
        if preselect and preselect != current:
            dlg._select_model(preselect)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return False

        chosen = dlg.selected_model()
        updated = dict(self.main_view.settings)
        updated["model_name"] = chosen
        self._config_data["settings"] = updated
        self._save_config_data()
        self.settings_view.set_settings(updated)
        self.main_view.update_settings(updated)
        self._refresh_hardware_pill(bool(updated.get("prefer_gpu", True)), model_name=chosen)
        return True

    def _on_start_fresh_requested(self) -> None:
        self.show_main()
        self.main_view.start_processing(force_fresh=True)

    def _on_stop_requested(self) -> None:
        self.top_bar.set_stopping()
        self.main_view.stop_processing()

    def _on_gallery_merge_threshold_changed(self, threshold_pct: int) -> None:
        settings_copy = dict(self.main_view.settings)
        settings_copy["merge_suggestion_threshold"] = int(threshold_pct)
        self._config_data["settings"] = settings_copy
        self._save_config_data()
        self.settings_view.set_settings(settings_copy)

    def _on_settings_changed(self, new_settings: dict[str, Any]) -> None:
        self._config_data["settings"] = dict(new_settings)
        self._save_config_data()
        self.main_view.update_settings(new_settings)
        self._refresh_hardware_pill(
            bool(new_settings.get("prefer_gpu", True)),
            model_name=str(new_settings.get("model_name", "buffalo_l")),
        )

    def apply_sidebar_filter(self, filter_key: str) -> None:
        if self.stack.currentWidget() is not self.main_view:
            self.folder_view.clear_content()
            self.stack.setCurrentWidget(self.main_view)
        self.sidebar.set_active_nav(filter_key)
        self.main_view.set_filter(filter_key)

    def apply_search_filter(self, query: str) -> None:
        if query and self.stack.currentWidget() is not self.main_view:
            self.show_main()
        self.main_view.set_search_query(query)

    def show_folder(self, folder_name: str, folder_path: str) -> None:
        self.folder_view.clear_content()
        self.stack.setCurrentWidget(self.folder_view)
        QTimer.singleShot(0, lambda: self.folder_view.load_folder(folder_path, folder_name))

    def show_main(self) -> None:
        self.folder_view.clear_content()
        self.stack.setCurrentWidget(self.main_view)
        self.sidebar.set_active_nav(self.main_view.active_filter)
        QTimer.singleShot(0, self.main_view.refresh_folders)

    def show_settings(self) -> None:
        self.folder_view.clear_content()
        self.sidebar.set_active_nav("settings")
        self.stack.setCurrentWidget(self.settings_view)

    def show_diagnostics(self, extra_summary: dict[str, Any] | None = None) -> None:
        extra = dict(extra_summary or {})
        if "selected_folder" not in extra and self.main_view.selected_folder:
            extra["selected_folder"] = self.main_view.selected_folder
        extra.setdefault("settings", self.main_view.settings)
        dlg = DiagnosticsDialog(extra_summary=extra, parent=self)
        dlg.exec()

    def on_folder_renamed(self, _old_path: str, _new_path: str) -> None:
        pass

    def handle_merge_request(
        self,
        source_name: str,
        source_path: str,
        target_name: str,
        target_path: str,
        similarity_pct: float | None = None,
        pair_widget: Any = None,
    ) -> None:
        """Merge source person folder into target person folder with optional confirmation."""
        if not source_path or not target_path:
            return
        if os.path.normpath(source_path) == os.path.normpath(target_path):
            return
        if source_name == "all_group_photos" or target_name == "all_group_photos":
            return

        src_display = format_person_display_name(source_name)
        tgt_display = format_person_display_name(target_name)
        src_count = self.main_view.count_folder_images(source_path)
        tgt_count = self.main_view.count_folder_images(target_path)

        keep_rep = "target"
        should_confirm = bool(self.main_view.settings.get("confirm_before_merge", True))
        if should_confirm:
            dlg = MergeConfirmDialog(
                source_name=src_display,
                source_path=source_path,
                source_count=src_count,
                target_name=tgt_display,
                target_path=target_path,
                target_count=tgt_count,
                similarity_pct=similarity_pct,
                parent=self,
            )
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            keep_rep = getattr(dlg, "selected_cover", "target")
            if dlg.dont_ask_again:
                updated = dict(self.main_view.settings)
                updated["confirm_before_merge"] = False
                self._config_data["settings"] = updated
                self._save_config_data()
                self.settings_view.set_settings(updated)
                self.main_view.update_settings(updated)

        def _finalize_merge() -> None:
            if not os.path.isdir(source_path) or not os.path.isdir(target_path):
                return
            try:
                stats = merge_person_folders_on_disk(source_path, target_path, keep_rep=keep_rep)
            except Exception as exc:
                APP_LOGGER.error("Failed to merge %s into %s: %s", source_path, target_path, exc)
                QMessageBox.critical(self, "Merge Failed", f"Could not merge folders:\n{exc}")
                return

            APP_LOGGER.info(
                "Merged %s (%d moved, %d duplicate(s) skipped, cover=%s) into %s",
                source_name,
                stats["moved"],
                stats["duplicates_skipped"],
                keep_rep,
                target_name,
            )
            self.main_view.refresh_folders()
            self.main_view.progress_strip.set_completed(
                f"Merged {src_display} into {tgt_display} ({stats['moved']} moved)"
            )

        if (
            pair_widget is not None
            and isinstance(pair_widget, MergeSuggestionPairWidget)
            and pair_widget.isVisible()
        ):
            pair_widget.play_merge_slide(_finalize_merge)
        else:
            _finalize_merge()

    # ------------------------------------------------------------------
    # Whole-Window Drag & Drop
    # ------------------------------------------------------------------

    def _extract_dropped_folder(self, mime_data) -> str | None:
        return extract_dropped_folder(mime_data)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData() and event.mimeData().hasFormat(PERSON_MERGE_MIME):
            event.ignore()
            return
        if self.main_view.processing_thread and self.main_view.processing_thread.isRunning():
            event.ignore()
            return
        folder = self._extract_dropped_folder(event.mimeData())
        if folder:
            self.drag_overlay.set_has_existing_folder(bool(self.main_view.selected_folder))
            self.drag_overlay.setGeometry(self.centralWidget().rect())
            self.drag_overlay.raise_()
            self.drag_overlay.setVisible(True)
            accept_external_drop_event(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData() and event.mimeData().hasFormat(PERSON_MERGE_MIME):
            event.ignore()
            return
        if self.main_view.processing_thread and self.main_view.processing_thread.isRunning():
            self.drag_overlay.setVisible(False)
            event.ignore()
            return
        if self._extract_dropped_folder(event.mimeData()):
            if not self.drag_overlay.isVisible():
                self.drag_overlay.set_has_existing_folder(bool(self.main_view.selected_folder))
                self.drag_overlay.setGeometry(self.centralWidget().rect())
                self.drag_overlay.raise_()
                self.drag_overlay.setVisible(True)
            accept_external_drop_event(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.drag_overlay.setVisible(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.drag_overlay.setVisible(False)
        if event.mimeData() and event.mimeData().hasFormat(PERSON_MERGE_MIME):
            event.ignore()
            return
        if self.main_view.processing_thread and self.main_view.processing_thread.isRunning():
            event.ignore()
            return
        folder = self._extract_dropped_folder(event.mimeData())
        if folder:
            self.set_folder(folder)
            accept_external_drop_event(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "drag_overlay") and self.centralWidget() is not None:
            self.drag_overlay.setGeometry(self.centralWidget().rect())


def _load_app_icon() -> QIcon:
    """Load the borderless Sort Moments application icon across platforms."""
    if sys.platform == "win32":
        candidates = ("logo.ico", "logo.png", "logo.svg")
    elif sys.platform == "darwin":
        candidates = ("logo.icns", "logo.png", "logo.svg")
    else:
        candidates = ("logo.svg", "logo.png", "logo.ico")

    for name in candidates:
        path = resource_path(name)
        if path.exists():
            icon = QIcon(str(path))
            if not icon.isNull():
                return icon
    return QIcon()


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "SortMoments.Desktop.App"
            )
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)

    app_icon = _load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg_primary"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["bg_card"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["bg_tertiary"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    app.setPalette(palette)

    window = SortMomentsApp()
    if not app_icon.isNull():
        window.setWindowIcon(app_icon)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
