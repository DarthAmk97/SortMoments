"""
Sort Moments dialogs: upgraded in-app Lightbox (ImageViewer),
Diagnostics & Logs dialog, quick Rename dialog, and error dialog.
"""

from __future__ import annotations

import getpass
import json
import logging
import os
import platform
import re
import subprocess
import sys
import threading
import urllib.parse
import webbrowser
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from PyQt6.QtCore import QRectF, QSize, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QFont, QKeyEvent, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.image_loader import IMAGE_EXTENSIONS, get_image_metadata, load_qimage
from ui.theme import COLORS, CheckmarkBox, create_vector_icon, create_vector_pixmap, mono_font, ui_font

GITHUB_ISSUES_NEW_URL = "https://github.com/DarthAmk97/SortMoments/issues/new"


# ---------------------------------------------------------------------------
# Cross-platform system launcher helpers
# ---------------------------------------------------------------------------

def open_path_in_system(path: str | os.PathLike[str]) -> None:
    """Open a file or folder in the OS default viewer / file explorer safely."""
    target = os.path.normpath(str(path))
    if sys.platform == "win32":
        os.startfile(target)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])  # noqa: S603,S607
    else:
        subprocess.Popen(["xdg-open", target])  # noqa: S603,S607


def show_in_file_explorer(path: str | os.PathLike[str]) -> None:
    """Reveal a file inside its parent folder in Explorer / Finder."""
    target = os.path.normpath(str(path))
    if sys.platform == "win32":
        if os.path.isfile(target):
            subprocess.Popen(["explorer", "/select,", target])  # noqa: S603,S607
        else:
            os.startfile(target)  # noqa: S606
    elif sys.platform == "darwin":
        if os.path.isfile(target):
            subprocess.Popen(["open", "-R", target])  # noqa: S603,S607
        else:
            subprocess.Popen(["open", target])  # noqa: S603,S607
    else:
        parent = target if os.path.isdir(target) else os.path.dirname(target)
        subprocess.Popen(["xdg-open", parent])  # noqa: S603,S607


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size formatter."""
    if size_bytes <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB"]
    val = float(size_bytes)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{size_bytes} B"


# ---------------------------------------------------------------------------
# Logging / diagnostics facade with graceful fallback to sortmoments.logging_config
# ---------------------------------------------------------------------------

def _get_logging_config_module():
    try:
        from sortmoments import logging_config

        return logging_config
    except ImportError:
        return None


def _fallback_log_file_path() -> Path:
    if sys.platform == "win32":
        app_data = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
        log_dir = Path(app_data) / "SortMoments" / "logs"
    else:
        log_dir = Path.home() / ".sortmoments" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "sortmoments.log"


def _fallback_redact_text(text: str) -> str:
    if not text:
        return ""
    redacted = text
    home_str = str(Path.home())
    if home_str:
        redacted = redacted.replace(home_str, "<USER_HOME>")
        redacted = redacted.replace(home_str.replace("\\", "/"), "<USER_HOME>")
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    if user:
        redacted = re.sub(rf"([\\/]){re.escape(user)}([\\/])", r"\1<USER>\2", redacted, flags=re.IGNORECASE)
    redacted = re.sub(r"[A-Za-z]:\\Users\\[^\\\s\"']+", r"<USER_HOME>", redacted)
    redacted = re.sub(r"/(?:Users|home)/[^/\s\"']+", r"<USER_HOME>", redacted)
    return redacted


def _fallback_collect_diagnostics(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    providers = ["CPUExecutionProvider"]
    try:
        from sortmoments.pipeline import get_execution_providers

        providers = list(get_execution_providers(prefer_gpu=True))
    except Exception:
        try:
            import onnxruntime as ort

            providers = list(ort.get_available_providers())
        except Exception:
            pass

    summary: dict[str, Any] = {
        "app_version": "1.1.0",
        "os": platform.platform(),
        "python": platform.python_version(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "onnxruntime_version": None,
        "available_providers": providers,
        "selected_providers": providers,
        "insightface_version": None,
        "model_root": "~/.insightface",
        "plugins": {"pillow_heif": False, "pillow_jxl": False},
        "extra": dict(extra) if extra else {},
    }
    return summary


def _fallback_recent_logs(limit: int = 400) -> list[str]:
    log_file = _fallback_log_file_path()
    # Also check legacy log file name if primary is empty
    candidates = [log_file, log_file.parent / "sort_moments_error.log"]
    for candidate in candidates:
        if candidate.exists():
            try:
                lines = candidate.read_text(encoding="utf-8", errors="replace").splitlines()
                if lines:
                    return lines[-limit:]
            except OSError:
                pass
    return []


def _fallback_format_markdown(
    summary: dict[str, Any],
    recent_logs: Sequence[str],
    redact: bool = True,
) -> str:
    lines = ["## Sort Moments Diagnostics", ""]
    lines.append("### Environment")
    for key, val in summary.items():
        val_str = json.dumps(val) if isinstance(val, (dict, list)) else str(val)
        if redact:
            val_str = _fallback_redact_text(val_str)
        lines.append(f"- **{key}**: `{val_str}`")
    lines.append("")
    lines.append("### Recent Logs")
    lines.append("```text")
    log_text = "\n".join(recent_logs) if recent_logs else "(no log entries)"
    if redact:
        log_text = _fallback_redact_text(log_text)
    lines.append(log_text)
    lines.append("```")
    return "\n".join(lines)


def _fallback_export_zip(
    output_zip_path: str | os.PathLike[str],
    extra_summary: dict[str, Any] | None = None,
    redact: bool = True,
) -> Path:
    out_path = Path(output_zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = _fallback_collect_diagnostics(extra_summary)
    recent_logs = _fallback_recent_logs(limit=1000)
    md = _fallback_format_markdown(summary, recent_logs, redact=redact)

    summary_json = json.dumps(summary, indent=2, default=str)
    logs_text = "\n".join(recent_logs)
    if redact:
        summary_json = _fallback_redact_text(summary_json)
        logs_text = _fallback_redact_text(logs_text)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diagnostics_summary.md", md)
        zf.writestr("environment.json", summary_json)
        zf.writestr("recent_logs.log", logs_text)
    return out_path


def get_diagnostics_api() -> dict[str, Any]:
    """Return unified diagnostics callables (preferring sortmoments.logging_config)."""
    lc = _get_logging_config_module()
    if lc is not None:
        return {
            "app_version": getattr(lc, "APP_VERSION", "1.1.0"),
            "get_log_file_path": lc.get_log_file_path,
            "get_recent_log_lines": lc.get_recent_log_lines,
            "redact_sensitive_text": lc.redact_sensitive_text,
            "collect_system_diagnostics": lc.collect_system_diagnostics,
            "format_diagnostic_markdown": lc.format_diagnostic_markdown,
            "export_diagnostic_bundle": lc.export_diagnostic_bundle,
        }
    return {
        "app_version": "1.1.0",
        "get_log_file_path": _fallback_log_file_path,
        "get_recent_log_lines": _fallback_recent_logs,
        "redact_sensitive_text": _fallback_redact_text,
        "collect_system_diagnostics": _fallback_collect_diagnostics,
        "format_diagnostic_markdown": _fallback_format_markdown,
        "export_diagnostic_bundle": _fallback_export_zip,
    }


# ---------------------------------------------------------------------------
# Upgraded In-App Lightbox (ImageViewer)
# ---------------------------------------------------------------------------

class ImageViewer(QDialog):
    """In-app Lightbox viewer with Left/Right navigation, metadata bar, and EXIF/HEIC/JXL support."""

    def __init__(
        self,
        image_path: str | Sequence[str],
        current_index: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if isinstance(image_path, (list, tuple)):
            self.image_paths = [str(p) for p in image_path]
        else:
            self.image_paths = [str(image_path)]

        if not self.image_paths:
            self.image_paths = []
            self.current_index = 0
        else:
            self.current_index = max(0, min(int(current_index), len(self.image_paths) - 1))

        self._cached_qimage = None
        self.setWindowTitle("Image Viewer")
        self.setModal(True)
        self.setMinimumSize(860, 600)
        self.resize(1120, 760)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._init_ui()
        self._load_current_image()

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top bar
        top_bar = QFrame()
        top_bar.setObjectName("LightboxTopBar")
        top_bar.setFixedHeight(52)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(18, 0, 14, 0)
        top_layout.setSpacing(10)

        self.filename_label = QLabel("")
        self.filename_label.setFont(ui_font(14, QFont.Weight.DemiBold))
        top_layout.addWidget(self.filename_label)

        self.counter_pill = QLabel("")
        self.counter_pill.setObjectName("LightboxMetaPill")
        top_layout.addWidget(self.counter_pill)

        top_layout.addStretch()

        self.explorer_btn = QPushButton("Show in Explorer")
        self.explorer_btn.setProperty("variant", "secondary")
        self.explorer_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.explorer_btn.clicked.connect(self.show_in_explorer)
        top_layout.addWidget(self.explorer_btn)

        self.system_viewer_btn = QPushButton("Open in System Viewer")
        self.system_viewer_btn.setProperty("variant", "secondary")
        self.system_viewer_btn.setIcon(create_vector_icon("external", 14, COLORS["text_secondary"]))
        self.system_viewer_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.system_viewer_btn.clicked.connect(self.open_in_system_viewer)
        top_layout.addWidget(self.system_viewer_btn)

        close_btn = QPushButton()
        close_btn.setProperty("variant", "secondary")
        close_btn.setIcon(create_vector_icon("close", 14, COLORS["text_secondary"]))
        close_btn.setAccessibleName("Close viewer")
        close_btn.setFixedSize(34, 34)
        close_btn.setToolTip("Close (Esc)")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.close)
        top_layout.addWidget(close_btn)

        root.addWidget(top_bar)

        # Stage (Left button + Image canvas + Right button)
        stage = QWidget()
        stage.setStyleSheet(f"background-color: {COLORS['bg_canvas']};")
        stage_layout = QHBoxLayout(stage)
        stage_layout.setContentsMargins(16, 16, 16, 16)
        stage_layout.setSpacing(12)

        self.prev_btn = QPushButton("")
        self.prev_btn.setObjectName("LightboxNavButton")
        self.prev_btn.setIcon(create_vector_icon("arrow_left", 16, COLORS["text_primary"], 1.8))
        self.prev_btn.setIconSize(QSize(16, 16))
        self.prev_btn.setAccessibleName("Previous photo")
        self.prev_btn.setFixedSize(40, 40)
        self.prev_btn.setToolTip("Previous photo (Left Arrow)")
        self.prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_btn.clicked.connect(self.prev_image)
        stage_layout.addWidget(self.prev_btn)

        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(1, 1)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        stage_layout.addWidget(self.image_label, stretch=1)

        self.next_btn = QPushButton("")
        self.next_btn.setObjectName("LightboxNavButton")
        self.next_btn.setIcon(create_vector_icon("arrow_right", 16, COLORS["text_primary"], 1.8))
        self.next_btn.setIconSize(QSize(16, 16))
        self.next_btn.setAccessibleName("Next photo")
        self.next_btn.setFixedSize(40, 40)
        self.next_btn.setToolTip("Next photo (Right Arrow)")
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.clicked.connect(self.next_image)
        stage_layout.addWidget(self.next_btn)

        root.addWidget(stage, stretch=1)

        # Bottom metadata bar
        bottom_bar = QFrame()
        bottom_bar.setObjectName("LightboxBottomBar")
        bottom_bar.setFixedHeight(42)
        bottom_layout = QHBoxLayout(bottom_bar)
        bottom_layout.setContentsMargins(18, 0, 18, 0)
        bottom_layout.setSpacing(12)

        self.format_badge = QLabel("IMAGE")
        self.format_badge.setObjectName("LightboxMetaPill")
        bottom_layout.addWidget(self.format_badge)

        self.dimensions_label = QLabel("")
        self.dimensions_label.setFont(ui_font(12, QFont.Weight.Medium))
        self.dimensions_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        bottom_layout.addWidget(self.dimensions_label)

        self.size_label = QLabel("")
        self.size_label.setFont(ui_font(12))
        self.size_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        bottom_layout.addWidget(self.size_label)

        bottom_layout.addStretch()

        self.path_label = QLabel("")
        self.path_label.setFont(ui_font(11))
        self.path_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        bottom_layout.addWidget(self.path_label)

        root.addWidget(bottom_bar)

    def current_path(self) -> str:
        if not self.image_paths:
            return ""
        return self.image_paths[self.current_index]

    def _load_current_image(self) -> None:
        path = self.current_path()
        total = len(self.image_paths)
        has_multi = total > 1

        self.prev_btn.setVisible(has_multi)
        self.next_btn.setVisible(has_multi)
        self.prev_btn.setEnabled(has_multi and self.current_index > 0)
        self.next_btn.setEnabled(has_multi and self.current_index < total - 1)
        self.counter_pill.setVisible(has_multi)
        if has_multi:
            self.counter_pill.setText(f"{self.current_index + 1} / {total}")

        if not path:
            self.filename_label.setText("No image")
            self.image_label.setText("No image selected")
            self._cached_qimage = None
            return

        name = os.path.basename(path)
        self.filename_label.setText(name)
        self.setWindowTitle(f"{name} — Sort Moments")

        meta = get_image_metadata(path)
        self.format_badge.setText(meta.get("format", "IMAGE"))
        w, h = meta.get("width", 0), meta.get("height", 0)
        self.dimensions_label.setText(f"{w} × {h} px" if w > 0 and h > 0 else "Unknown dimensions")
        self.size_label.setText(format_file_size(int(meta.get("size_bytes", 0))))

        elided_path = path if len(path) <= 72 else "..." + path[-69:]
        self.path_label.setText(elided_path)
        self.path_label.setToolTip(path)

        # Decode with max cap 2400px for crisp viewing & instant window resizing
        qimg = load_qimage(path, target_size=(2400, 2400), crop_square=False)
        self._cached_qimage = qimg
        self._render_scaled_image()

    def _render_scaled_image(self) -> None:
        if self._cached_qimage is None or self._cached_qimage.isNull():
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Unable to preview this image format.")
            return

        self.image_label.setText("")
        avail_w = max(200, self.image_label.width() - 12)
        avail_h = max(200, self.image_label.height() - 12)
        scaled = self._cached_qimage.scaled(
            avail_w,
            avail_h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(QPixmap.fromImage(scaled))

    def prev_image(self) -> None:
        if self.current_index > 0:
            self.current_index -= 1
            self._load_current_image()

    def next_image(self) -> None:
        if self.current_index < len(self.image_paths) - 1:
            self.current_index += 1
            self._load_current_image()

    def open_in_system_viewer(self) -> None:
        path = self.current_path()
        if path and os.path.exists(path):
            try:
                open_path_in_system(path)
            except Exception as exc:
                QMessageBox.warning(self, "Open Image", f"Could not open image in system viewer:\n{exc}")

    def show_in_explorer(self) -> None:
        path = self.current_path()
        if path and os.path.exists(path):
            try:
                show_in_file_explorer(path)
            except Exception as exc:
                QMessageBox.warning(self, "Show in Explorer", f"Could not reveal file:\n{exc}")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_scaled_image()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._render_scaled_image)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_Left:
            self.prev_image()
        elif key == Qt.Key.Key_Right:
            self.next_image()
        else:
            super().keyPressEvent(event)


# ---------------------------------------------------------------------------
# Diagnostics & Logs Dialog
# ---------------------------------------------------------------------------

class DiagnosticsDialog(QDialog):
    """Diagnostics & Logs modal reachable from sidebar and error dialogs."""

    def __init__(
        self,
        extra_summary: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.extra_summary = dict(extra_summary or {})
        self.api = get_diagnostics_api()
        self.summary_data: dict[str, Any] = {}
        self.recent_logs: list[str] = []

        self.setWindowTitle("Diagnostics & Logs — Sort Moments")
        self.setModal(True)
        self.setMinimumSize(840, 580)
        self.resize(940, 650)

        self._init_ui()
        self.refresh_diagnostics()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        # Title row
        header_row = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title = QLabel("Diagnostics & Logs")
        title.setFont(ui_font(18, QFont.Weight.Bold))
        title_col.addWidget(title)

        subtitle = QLabel("Environment details and recent logs. Personal folder paths are redacted by default.")
        subtitle.setFont(ui_font(12))
        subtitle.setStyleSheet(f"color: {COLORS['text_secondary']};")
        title_col.addWidget(subtitle)
        header_row.addLayout(title_col, stretch=1)

        self.status_feedback_label = QLabel("")
        self.status_feedback_label.setFont(ui_font(12, QFont.Weight.DemiBold))
        self.status_feedback_label.setStyleSheet(f"color: {COLORS['success_hover']};")
        header_row.addWidget(self.status_feedback_label)

        layout.addLayout(header_row)

        # Environment Summary Card
        summary_card = QFrame()
        summary_card.setObjectName("DiagnosticsSummaryCard")
        self.summary_grid = QGridLayout(summary_card)
        self.summary_grid.setContentsMargins(16, 12, 16, 12)
        self.summary_grid.setHorizontalSpacing(20)
        self.summary_grid.setVerticalSpacing(6)

        self.env_labels: dict[str, QLabel] = {}
        fields = [
            ("app_version", "App Version"),
            ("platform", "Platform"),
            ("python_version", "Python"),
            ("execution_providers", "ONNX Providers"),
            ("log_file", "Log File"),
        ]
        for row_idx, (key, caption) in enumerate(fields):
            k_lbl = QLabel(caption)
            k_lbl.setFont(ui_font(12, QFont.Weight.DemiBold))
            k_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
            k_lbl.setFixedWidth(120)

            v_lbl = QLabel("—")
            v_lbl.setFont(ui_font(12))
            v_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            v_lbl.setWordWrap(True)

            self.summary_grid.addWidget(k_lbl, row_idx, 0)
            self.summary_grid.addWidget(v_lbl, row_idx, 1)
            self.env_labels[key] = v_lbl
        self.summary_grid.setColumnStretch(1, 1)
        layout.addWidget(summary_card)

        # Controls row
        controls = QHBoxLayout()
        controls.setSpacing(12)

        self.redact_checkbox = CheckmarkBox("Redact personal paths")
        self.redact_checkbox.setChecked(True)
        self.redact_checkbox.toggled.connect(self._render_view)
        controls.addWidget(self.redact_checkbox)

        controls.addStretch()

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setProperty("variant", "secondary")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.clicked.connect(self.refresh_diagnostics)
        controls.addWidget(refresh_btn)

        layout.addLayout(controls)

        # Monospace scrollable log viewer
        self.log_viewer = QPlainTextEdit()
        self.log_viewer.setObjectName("DiagnosticsLogViewer")
        self.log_viewer.setReadOnly(True)
        self.log_viewer.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.log_viewer.setFont(mono_font(11))
        layout.addWidget(self.log_viewer, stretch=1)

        # Action bar
        actions = QHBoxLayout()
        actions.setSpacing(10)

        self.copy_btn = QPushButton("Copy Summary (Markdown)")
        self.copy_btn.setProperty("variant", "primary")
        self.copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.copy_btn.clicked.connect(self.copy_summary_markdown)
        actions.addWidget(self.copy_btn)

        self.export_btn = QPushButton("Export Diagnostic ZIP")
        self.export_btn.setProperty("variant", "secondary")
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.clicked.connect(self._prompt_export_zip)
        actions.addWidget(self.export_btn)

        self.issue_btn = QPushButton("Open GitHub Issue")
        self.issue_btn.setProperty("variant", "secondary")
        self.issue_btn.setIcon(create_vector_icon("external", 14, COLORS["text_secondary"]))
        self.issue_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.issue_btn.clicked.connect(self.open_github_issue)
        actions.addWidget(self.issue_btn)

        self.open_logs_btn = QPushButton("Open Logs Folder")
        self.open_logs_btn.setProperty("variant", "secondary")
        self.open_logs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_logs_btn.clicked.connect(self.open_logs_folder)
        actions.addWidget(self.open_logs_btn)

        actions.addStretch()

        close_btn = QPushButton("Close")
        close_btn.setProperty("variant", "secondary")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.close)
        actions.addWidget(close_btn)

        layout.addLayout(actions)

    def is_redacted(self) -> bool:
        return bool(self.redact_checkbox.isChecked())

    def refresh_diagnostics(self) -> None:
        self.api = get_diagnostics_api()
        self.summary_data = dict(self.api["collect_system_diagnostics"](extra=self.extra_summary or None))
        self.recent_logs = list(self.api["get_recent_log_lines"](limit=400))
        self._render_view()

    def _maybe_redact(self, text: str) -> str:
        if self.is_redacted():
            return str(self.api["redact_sensitive_text"](text))
        return text

    def _render_view(self) -> None:
        summary = self.summary_data
        providers = (
            summary.get("selected_providers")
            or summary.get("available_providers")
            or summary.get("execution_providers")
            or []
        )
        providers_str = ", ".join(str(p) for p in providers) if isinstance(providers, (list, tuple)) else str(providers)
        plugins = summary.get("plugins") or {}
        plugin_parts: list[str] = []
        if isinstance(plugins, dict):
            if plugins.get("pillow_heif"):
                plugin_parts.append("HEIF")
            if plugins.get("pillow_jxl"):
                plugin_parts.append("JXL")
        plugin_note = ", ".join(plugin_parts)
        ort_ver = summary.get("onnxruntime_version")
        prov_display = f"{providers_str} (ort {ort_ver})" if ort_ver and providers_str else (providers_str or "CPUExecutionProvider")
        if plugin_note:
            prov_display = f"{prov_display} · {plugin_note} enabled"

        mapping = {
            "app_version": str(summary.get("app_version", self.api.get("app_version", "1.1.0"))),
            "platform": str(summary.get("os") or summary.get("platform") or platform.platform()),
            "python_version": str(summary.get("python") or summary.get("python_version") or platform.python_version()),
            "execution_providers": prov_display,
            "log_file": str(summary.get("log_file") or self.api["get_log_file_path"]()),
        }
        for key, lbl in self.env_labels.items():
            lbl.setText(self._maybe_redact(mapping.get(key, "—")))

        if self.recent_logs:
            log_text = "\n".join(self.recent_logs)
            self.log_viewer.setPlainText(self._maybe_redact(log_text))
        else:
            self.log_viewer.setPlainText("No log entries recorded yet.")

        # Scroll to newest log entries at the bottom
        scrollbar = self.log_viewer.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def build_markdown_summary(self) -> str:
        """Build formatted Markdown diagnostics string respecting the redact checkbox."""
        return str(
            self.api["format_diagnostic_markdown"](
                self.summary_data,
                self.recent_logs,
                redact=self.is_redacted(),
            )
        )

    def copy_summary_markdown(self) -> str:
        """Copy formatted Markdown diagnostics summary to the system clipboard."""
        markdown = self.build_markdown_summary()
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(markdown)
        self._show_feedback("Copied summary to clipboard")
        return markdown

    def export_zip(self, output_zip_path: str | os.PathLike[str]) -> Path:
        """Export diagnostic ZIP bundle to the specified path."""
        result = self.api["export_diagnostic_bundle"](
            output_zip_path,
            extra_summary=self.extra_summary or None,
            redact=self.is_redacted(),
        )
        self._show_feedback(f"Exported {Path(result).name}")
        return Path(result)

    def _prompt_export_zip(self) -> None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        default_name = f"sortmoments-diagnostics-{timestamp}.zip"
        default_dir = str(Path.home() / default_name)
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Diagnostic Bundle",
            default_dir,
            "ZIP Archives (*.zip)",
        )
        if not chosen:
            return
        try:
            self.export_zip(chosen)
        except Exception as exc:
            QMessageBox.critical(self, "Export Failed", f"Could not export diagnostics ZIP:\n{exc}")

    def build_github_issue_url(self) -> str:
        """Construct a pre-filled GitHub issue URL with redacted diagnostics."""
        # Always redact personal paths when pre-filling a public GitHub issue URL
        md = str(
            self.api["format_diagnostic_markdown"](
                self.summary_data,
                self.recent_logs[-40:],
                redact=True,
            )
        )
        if len(md) > 1600:
            md = md[:1600] + "\n...\n(Attach full diagnostic ZIP exported from Diagnostics & Logs.)"
        title = urllib.parse.quote("Bug report: Sort Moments desktop")
        body = urllib.parse.quote(f"### Describe the issue\n\n\n### Diagnostics\n{md}")
        return f"{GITHUB_ISSUES_NEW_URL}?title={title}&body={body}"

    def open_github_issue(self) -> None:
        url = self.build_github_issue_url()
        if not QDesktopServices.openUrl(QUrl(url)):
            webbrowser.open(url)

    def open_logs_folder(self) -> None:
        log_path = Path(self.summary_data.get("log_file") or self.api["get_log_file_path"]())
        log_dir = log_path.parent
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            open_path_in_system(log_dir)
        except Exception as exc:
            QMessageBox.warning(self, "Open Logs Folder", f"Could not open logs folder:\n{exc}")

    def _show_feedback(self, message: str) -> None:
        self.status_feedback_label.setText(message)
        QTimer.singleShot(3000, lambda: self.status_feedback_label.setText(""))


# ---------------------------------------------------------------------------
# Quick Rename Person Dialog
# ---------------------------------------------------------------------------

class RenamePersonDialog(QDialog):
    """Lightweight modal dialog for renaming a person cluster folder from a card."""

    def __init__(self, current_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Rename Person")
        self.setModal(True)
        self.setFixedWidth(400)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("Rename Person Folder")
        title.setFont(ui_font(15, QFont.Weight.Bold))
        layout.addWidget(title)

        hint = QLabel("Enter a display name for this person's organized folder:")
        hint.setFont(ui_font(12))
        hint.setStyleSheet(f"color: {COLORS['text_secondary']};")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.name_input = QLineEdit(current_name)
        self.name_input.selectAll()
        self.name_input.returnPressed.connect(self.accept)
        layout.addWidget(self.name_input)

        btn_row = QHBoxLayout()
        btn_row.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("variant", "ghost")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Save Name")
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)

        layout.addLayout(btn_row)

    def new_name(self) -> str:
        return self.name_input.text().strip()


# ---------------------------------------------------------------------------
# Person Folder Merge Confirmation Dialog
# ---------------------------------------------------------------------------

def _round_pixmap(pixmap: QPixmap, size: int, radius: float = 8.0) -> QPixmap:
    """Clip a square preview pixmap to smooth rounded corners."""
    rounded = QPixmap(size, size)
    rounded.fill(Qt.GlobalColor.transparent)
    painter = QPainter(rounded)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0.0, 0.0, float(size), float(size)), radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, pixmap)
    painter.end()
    return rounded


def _load_person_preview_pixmap(folder_path: str, folder_name: str, size: int = 68) -> QPixmap:
    """Load a crisp rounded preview pixmap for a person folder."""
    if folder_path and os.path.isdir(folder_path):
        candidates = [
            os.path.join(folder_path, f"{folder_name}_representative_face.jpg"),
            os.path.join(folder_path, f"{folder_name}_representative_face.png"),
        ]
        try:
            for fname in sorted(os.listdir(folder_path)):
                if "_representative_face" in fname:
                    continue
                if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                    candidates.append(os.path.join(folder_path, fname))
                    break
        except OSError:
            pass

        for path in candidates:
            if os.path.exists(path):
                qimg = load_qimage(path, target_size=(size, size), crop_to_fill=True)
                if not qimg.isNull():
                    return _round_pixmap(QPixmap.fromImage(qimg), size=size, radius=8.0)
    return create_vector_pixmap("person", size=30, color=COLORS["text_muted"])


class MergeConfirmDialog(QDialog):
    """Modal confirmation dialog when merging two person folders."""

    def __init__(
        self,
        source_name: str,
        source_path: str,
        source_count: int,
        target_name: str,
        target_path: str,
        target_count: int,
        similarity_pct: float | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.source_name = source_name
        self.source_path = source_path
        self.target_name = target_name
        self.target_path = target_path
        self._selected_cover = "target"

        self.setWindowTitle("Merge People — Sort Moments")
        self.setModal(True)
        self.setFixedWidth(468)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Merge People?")
        title.setFont(ui_font(18, QFont.Weight.Bold))
        title_row.addWidget(title)
        title_row.addStretch()
        if similarity_pct is not None and similarity_pct > 0:
            match_pill = QLabel(f"{int(round(similarity_pct))}% match")
            match_pill.setObjectName("PairMatchLabel")
            title_row.addWidget(match_pill)
        layout.addLayout(title_row)

        subtitle = QLabel(f"Combine {source_name} and {target_name} into {target_name}?")
        subtitle.setFont(ui_font(13))
        subtitle.setStyleSheet(f"color: {COLORS['text_secondary']};")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # Flat side-by-side selectable cover cards (zero card-in-card nesting)
        p_row = QHBoxLayout()
        p_row.setContentsMargins(0, 2, 0, 2)
        p_row.setSpacing(12)

        self._cover_options: dict[str, tuple[QFrame, QLabel]] = {}
        self.source_cover_card, src_pill = self._build_person_preview(
            source_path, Path(source_path).name, source_name, source_count, key="source"
        )
        self._cover_options["source"] = (self.source_cover_card, src_pill)
        p_row.addWidget(self.source_cover_card, stretch=1)

        arrow_lbl = QLabel()
        arrow_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        arrow_lbl.setPixmap(create_vector_pixmap("arrow_right", size=18, color=COLORS["accent_ink"], stroke_width=2.0))
        p_row.addWidget(arrow_lbl)

        self.target_cover_card, tgt_pill = self._build_person_preview(
            target_path, Path(target_path).name, target_name, target_count, key="target"
        )
        self._cover_options["target"] = (self.target_cover_card, tgt_pill)
        p_row.addWidget(self.target_cover_card, stretch=1)

        layout.addLayout(p_row)
        self.set_selected_cover("target")

        note = QLabel(
            "Duplicate files are skipped automatically, and the merged source folder is removed."
        )
        note.setFont(ui_font(12))
        note.setStyleSheet(f"color: {COLORS['text_muted']};")
        note.setWordWrap(True)
        layout.addWidget(note)

        self.dont_ask_checkbox = CheckmarkBox("Do not ask again next time")
        self.dont_ask_checkbox.setFont(ui_font(13))
        layout.addWidget(self.dont_ask_checkbox)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("variant", "secondary")
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self.cancel_btn)

        self.merge_btn = QPushButton("Merge Folders")
        self.merge_btn.setProperty("variant", "primary")
        self.merge_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.merge_btn.setDefault(True)
        self.merge_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.merge_btn)

        layout.addLayout(btn_row)

    def _build_person_preview(
        self,
        folder_path: str,
        raw_name: str,
        display_name: str,
        count: int,
        *,
        key: str,
    ) -> tuple[QFrame, QLabel]:
        box = QFrame()
        box.setObjectName("MergeCoverOption")
        box.setProperty("selected", "false")
        box.setCursor(Qt.CursorShape.PointingHandCursor)
        box.mousePressEvent = lambda evt, k=key: (
            self.set_selected_cover(k) if evt.button() == Qt.MouseButton.LeftButton else None
        )

        col = QVBoxLayout(box)
        col.setContentsMargins(14, 14, 14, 14)
        col.setSpacing(6)
        col.setAlignment(Qt.AlignmentFlag.AlignCenter)

        thumb = QLabel()
        thumb.setFixedSize(68, 68)
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        thumb.setPixmap(_load_person_preview_pixmap(folder_path, raw_name, size=68))
        col.addWidget(thumb, alignment=Qt.AlignmentFlag.AlignCenter)

        name_lbl = QLabel(display_name)
        name_lbl.setFont(ui_font(13, QFont.Weight.DemiBold))
        name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        col.addWidget(name_lbl)

        noun = "photo" if count == 1 else "photos"
        cnt_lbl = QLabel(f"{count} {noun}")
        cnt_lbl.setFont(ui_font(12))
        cnt_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        cnt_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cnt_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        col.addWidget(cnt_lbl)

        cover_pill = QLabel("Set as cover")
        cover_pill.setObjectName("CoverPill")
        cover_pill.setProperty("status", "ready")
        cover_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cover_pill.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        col.addWidget(cover_pill, alignment=Qt.AlignmentFlag.AlignCenter)
        return box, cover_pill

    def set_selected_cover(self, key: str) -> None:
        self._selected_cover = "source" if key == "source" else "target"
        for opt_key, (card, pill) in self._cover_options.items():
            is_sel = opt_key == self._selected_cover
            card.setProperty("selected", "true" if is_sel else "false")
            pill.setText("Selected cover" if is_sel else "Set as cover")
            pill.setProperty("status", "selected" if is_sel else "ready")
            pill.setVisible(True)
            pill.style().unpolish(pill)
            pill.style().polish(pill)
            card.style().unpolish(card)
            card.style().polish(card)

    @property
    def selected_cover(self) -> str:
        return self._selected_cover

    @property
    def dont_ask_again(self) -> bool:
        return bool(self.dont_ask_checkbox.isChecked())


# ---------------------------------------------------------------------------
# Error Dialog with direct Diagnostics shortcut
# ---------------------------------------------------------------------------

def show_error_with_diagnostics(
    parent: QWidget | None,
    title: str,
    message: str,
    extra_summary: dict[str, Any] | None = None,
) -> None:
    """Show a critical error dialog with a direct button to open Diagnostics & Logs."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle(title)
    box.setText(message)
    box.setInformativeText("Open Diagnostics & Logs to copy or export a redacted report.")

    diag_btn = box.addButton("Open Diagnostics & Logs", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Close)
    box.exec()

    if box.clickedButton() == diag_btn:
        dlg = DiagnosticsDialog(extra_summary=extra_summary, parent=parent)
        dlg.exec()


# ---------------------------------------------------------------------------
# AI Model Switcher & Selective On-Demand Downloader
# ---------------------------------------------------------------------------

try:
    from sortmoments.model_packs import (
        MODEL_PACKS,
        SUPPORTED_MODEL_NAMES,
        download_model_pack,
        is_model_pack_installed,
    )
except ImportError:
    SUPPORTED_MODEL_NAMES = ("buffalo_l", "antelopev2")  # type: ignore[assignment]
    MODEL_PACKS = {  # type: ignore[assignment]
        "buffalo_l": {
            "name": "buffalo_l",
            "display_name": "buffalo_l",
            "subtitle": "Fast & Balanced (ResNet50) • Bundled Offline",
            "description": "Default lightweight backbone bundled offline (~182 MB).",
            "download_size_mb": 182,
            "bundled": True,
        },
        "antelopev2": {
            "name": "antelopev2",
            "display_name": "antelopev2",
            "subtitle": "Higher Accuracy (ResNet100) • ~236 MB Download",
            "description": "Stronger glintr100 ResNet100 recognition backbone.",
            "download_size_mb": 236,
            "bundled": False,
        },
    }

    def is_model_pack_installed(model_name: str = "buffalo_l", **_kwargs: Any) -> bool:  # type: ignore[misc]
        return model_name == "buffalo_l"

    def download_model_pack(*_args: Any, **_kwargs: Any) -> Path:  # type: ignore[misc]
        raise RuntimeError("Model download backend unavailable")


class ModelDownloadWorker(QThread):
    """Background worker downloading required ONNX weights for a model pack."""

    progress = pyqtSignal(float, float, str)  # done_mb, total_mb, message
    finished_ok = pyqtSignal(str, str)  # model_name, dest_dir
    finished_error = pyqtSignal(str)
    finished_cancelled = pyqtSignal()

    def __init__(
        self,
        model_name: str,
        *,
        target_root: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_name = str(model_name)
        self.target_root = target_root
        self._stop_event = threading.Event()

    def request_cancel(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            def _on_prog(done_bytes: int, total_bytes: int, message: str) -> None:
                done_mb = float(done_bytes) / (1024.0 * 1024.0)
                total_mb = float(total_bytes) / (1024.0 * 1024.0) if total_bytes > 0 else 0.0
                self.progress.emit(done_mb, total_mb, str(message))

            dest = download_model_pack(
                self.model_name,
                target_root=self.target_root,
                progress_callback=_on_prog,
                stop_event=self._stop_event,
            )
            if self._stop_event.is_set():
                self.finished_cancelled.emit()
                return
            self.finished_ok.emit(self.model_name, str(dest))
        except InterruptedError:
            self.finished_cancelled.emit()
        except Exception as exc:
            if self._stop_event.is_set():
                self.finished_cancelled.emit()
                return
            self.finished_error.emit(str(exc) or exc.__class__.__name__)


class ModelSwitcherDialog(QDialog):
    """Modal picker allowing users to switch between ``buffalo_l`` and ``antelopev2``."""

    def __init__(
        self,
        current_model: str = "buffalo_l",
        *,
        target_root: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("AI Face Recognition Backend")
        self.setModal(True)
        self.resize(520, 410)
        self.setAcceptDrops(False)

        self._current_model = current_model if current_model in MODEL_PACKS else "buffalo_l"
        self._selected_model = self._current_model
        self._target_root = target_root
        self._worker: ModelDownloadWorker | None = None
        self._is_downloading = False
        self._card_widgets: dict[str, tuple[QFrame, QLabel]] = {}

        self._init_ui()
        self._select_model(self._selected_model)

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        title = QLabel("Choose AI Face Model")
        title.setFont(ui_font(18, QFont.Weight.Bold))
        layout.addWidget(title)

        sub = QLabel(
            "buffalo_l is ready offline. Download antelopev2 (~236 MB) once for higher accuracy; "
            "switching models refreshes the face cache."
        )
        sub.setFont(ui_font(12))
        sub.setStyleSheet(f"color: {COLORS['text_secondary']};")
        sub.setWordWrap(True)
        layout.addWidget(sub)

        for model_key in SUPPORTED_MODEL_NAMES:
            spec = MODEL_PACKS[model_key]
            card, status_pill = self._build_pack_card(model_key, spec)
            self._card_widgets[model_key] = (card, status_pill)
            layout.addWidget(card)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("WorkspaceProgressBar")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setFont(ui_font(12))
        self.status_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.status_label.setWordWrap(True)
        self.status_label.setVisible(False)
        layout.addWidget(self.status_label)

        layout.addStretch()

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        btn_row.addStretch()

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setProperty("variant", "secondary")
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        btn_row.addWidget(self.cancel_btn)

        self.primary_btn = QPushButton("Switch Model")
        self.primary_btn.setProperty("variant", "primary")
        self.primary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.primary_btn.setDefault(True)
        self.primary_btn.clicked.connect(self._on_primary_clicked)
        btn_row.addWidget(self.primary_btn)

        layout.addLayout(btn_row)

    def _is_installed(self, model_key: str) -> bool:
        return is_model_pack_installed(model_key, insightface_root=self._target_root)

    def _build_pack_card(self, model_key: str, spec: dict[str, Any]) -> tuple[QFrame, QLabel]:
        box = QFrame()
        box.setObjectName("MergeCoverOption")
        box.setProperty("selected", "false")
        box.setCursor(Qt.CursorShape.PointingHandCursor)
        box.setAcceptDrops(False)
        box.mousePressEvent = lambda evt, k=model_key: (
            self._select_model(k) if (evt.button() == Qt.MouseButton.LeftButton and not self._is_downloading) else None
        )

        col = QVBoxLayout(box)
        col.setContentsMargins(14, 12, 14, 12)
        col.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(8)
        name_lbl = QLabel(str(spec["display_name"]))
        name_lbl.setFont(ui_font(14, QFont.Weight.Bold))
        name_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        top.addWidget(name_lbl)

        if model_key == "buffalo_l":
            sub_text = "Fast & Balanced · Bundled Offline"
            desc_text = "Default face model ready offline for fast sorting across large libraries."
        elif model_key == "antelopev2":
            installed = self._is_installed(model_key)
            sub_text = "Higher Accuracy (ResNet100)" if installed else "Higher Accuracy · ~236 MB Download"
            desc_text = "Stronger recognition model for tricky lighting, side angles, and large family events."
        else:
            sub_text = str(spec["subtitle"])
            desc_text = str(spec["description"])

        sub_lbl = QLabel(sub_text)
        sub_lbl.setFont(ui_font(12, QFont.Weight.Medium))
        sub_lbl.setStyleSheet(f"color: {COLORS['text_secondary']};")
        sub_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        top.addWidget(sub_lbl, stretch=1)

        status_pill = QLabel("")
        status_pill.setObjectName("CoverPill")
        status_pill.setProperty("status", "ready")
        status_pill.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        top.addWidget(status_pill)
        col.addLayout(top)

        desc_lbl = QLabel(desc_text)
        desc_lbl.setFont(ui_font(12))
        desc_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
        desc_lbl.setWordWrap(True)
        desc_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        col.addWidget(desc_lbl)

        return box, status_pill

    def _set_primary_variant(self, variant: str) -> None:
        if self.primary_btn.property("variant") != variant:
            self.primary_btn.setProperty("variant", variant)
            self.primary_btn.style().unpolish(self.primary_btn)
            self.primary_btn.style().polish(self.primary_btn)

    def _refresh_cards_and_cta(self) -> None:
        for key, (card, pill) in self._card_widgets.items():
            installed = self._is_installed(key)
            is_sel = key == self._selected_model
            is_cur = key == self._current_model
            card.setProperty("selected", "true" if is_sel else "false")
            if is_cur and installed:
                pill.setText("Active")
                pill.setProperty("status", "active")
            elif installed:
                pill.setText("Ready")
                pill.setProperty("status", "ready")
            else:
                size_mb = int(MODEL_PACKS[key].get("download_size_mb", 0))
                pill.setText(f"Download ~{size_mb} MB")
                pill.setProperty("status", "download")
            pill.style().unpolish(pill)
            pill.style().polish(pill)
            card.style().unpolish(card)
            card.style().polish(card)

        if self._is_downloading:
            self.primary_btn.setEnabled(False)
            self._set_primary_variant("primary")
            self.primary_btn.setText("Downloading...")
            self.cancel_btn.setText("Cancel Download")
            return

        self.cancel_btn.setText("Cancel")
        self.primary_btn.setEnabled(True)
        if self._is_installed(self._selected_model):
            if self._selected_model == self._current_model:
                self._set_primary_variant("secondary")
                self.primary_btn.setText("Done")
            else:
                self._set_primary_variant("primary")
                self.primary_btn.setText(f"Switch to {self._selected_model}")
        else:
            size_mb = int(MODEL_PACKS[self._selected_model].get("download_size_mb", 0))
            self._set_primary_variant("primary")
            self.primary_btn.setText(f"Download & Switch (~{size_mb} MB)")

    def _select_model(self, model_key: str) -> None:
        if model_key in self._card_widgets:
            self._selected_model = model_key
        self._refresh_cards_and_cta()

    def _on_primary_clicked(self) -> None:
        if self._is_downloading:
            return
        if self._is_installed(self._selected_model):
            self.accept()
            return

        self._is_downloading = True
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_label.setText(f"Starting download for {self._selected_model}...")
        self.status_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.status_label.setVisible(True)
        self._refresh_cards_and_cta()

        worker = ModelDownloadWorker(self._selected_model, target_root=self._target_root, parent=self)
        worker.progress.connect(self._on_download_progress)
        worker.finished_ok.connect(self._on_download_finished)
        worker.finished_error.connect(self._on_download_error)
        worker.finished_cancelled.connect(self._on_download_cancelled)
        self._worker = worker
        worker.start()

    def _on_download_progress(self, done_mb: float, total_mb: float, message: str) -> None:
        if total_mb > 0.0:
            pct = max(0, min(100, int(round((done_mb / total_mb) * 100.0))))
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(pct)
            self.status_label.setText(f"{message} ({pct}%)")
        else:
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(message)

    def _on_download_finished(self, model_name: str, _dest_dir: str) -> None:
        self._is_downloading = False
        self._selected_model = model_name
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_label.setText(f"{model_name} downloaded and ready.")
        self._refresh_cards_and_cta()
        self.accept()

    def _on_download_error(self, error_msg: str) -> None:
        self._is_downloading = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        self.status_label.setStyleSheet(f"color: {COLORS['danger']};")
        self.status_label.setText(f"Download failed: {error_msg}")
        self._refresh_cards_and_cta()

    def _on_download_cancelled(self) -> None:
        self._is_downloading = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        self.status_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.status_label.setText("Download cancelled.")
        self._refresh_cards_and_cta()

    def _on_cancel_clicked(self) -> None:
        if self._is_downloading:
            self._stop_worker()
            self._on_download_cancelled()
            return
        self.reject()

    def _stop_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(5000)

    def reject(self) -> None:
        self._stop_worker()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop_worker()
        super().closeEvent(event)

    def selected_model(self) -> str:
        return self._selected_model
