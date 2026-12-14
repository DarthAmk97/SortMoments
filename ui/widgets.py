"""
Sort Moments Astra 6.3 workspace widgets:
- FlowLayout (responsive wrapping grid)
- SidebarWidget (brand, library filters with live badges, tools, hardware pill)
- TopUtilityBar (source folder pill, search input, Open Output, Start/Stop CTA)
- DropZone & DragDropOverlay (QPainter vector artwork, whole-window drag & drop)
- KpiStrip (4-up metric strip) & LiveProgressStrip (wired to pipeline callbacks)
- PersonCard (196x248, 16:13 painter-clipped thumbnail, hover Rename)
- ImageThumbnail & FolderView (breadcrumb header, lazy multi-format grid, Lightbox trigger)
- SettingsView (similarity slider, recursive toggle, group min faces, GPU toggle, reset)
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any

from PyQt6.QtCore import (
    QByteArray,
    QEasingCurve,
    QMimeData,
    QParallelAnimationGroup,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    QVariantAnimation,
    pyqtSignal,
)
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QDrag,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLayout,
    QLayoutItem,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from PyQt6.QtWidgets import QLabel

from ui.dialogs import ImageViewer, open_path_in_system
from ui.image_loader import IMAGE_EXTENSIONS, ThumbnailWorker, load_qimage
from ui.theme import (
    COLORS,
    ToggleSwitch,
    create_folder_stack_pixmap,
    create_status_dot_pixmap,
    create_vector_icon,
    create_vector_pixmap,
    resource_path,
    ui_font,
)


def format_person_display_name(folder_name: str) -> str:
    """Convert raw folder identifier into a human-friendly display name."""
    if folder_name == "all_group_photos":
        return "Group Photos"
    if folder_name.startswith("rename_"):
        suffix = folder_name.split("_", 1)[1]
        return f"Person {suffix}"
    return folder_name


def sanitize_folder_name(name: str) -> str:
    """Sanitize a user-entered person name into a valid folder name."""
    return "".join(c for c in name if c.isalnum() or c in (" ", "-", "_")).strip()


def _remap_processed_metadata_key(processed_root: Path, old_key: str, new_key: str) -> None:
    """Best-effort key rename across persons_to_originals.pkl and person_rep_embeddings.pkl."""
    if not old_key or not new_key or old_key == new_key:
        return
    for pkl_name in ("persons_to_originals.pkl", "person_rep_embeddings.pkl"):
        pkl_path = processed_root / pkl_name
        if not pkl_path.is_file():
            continue
        try:
            with pkl_path.open("rb") as fh:
                mapping = pickle.load(fh)
            if isinstance(mapping, dict) and old_key in mapping:
                val = mapping.pop(old_key)
                mapping.setdefault(new_key, val)
                with pkl_path.open("wb") as fh:
                    pickle.dump(mapping, fh)
        except Exception:
            pass


def rename_person_folder_on_disk(folder_path: str, old_folder_name: str, new_name: str) -> tuple[str, str]:
    """Rename a person folder and its representative face image cleanly."""
    safe_name = sanitize_folder_name(new_name)
    if not safe_name:
        raise ValueError("Please enter a valid folder name using letters, numbers, spaces, '-' or '_'.")

    parent_dir = os.path.dirname(folder_path)
    new_path = os.path.join(parent_dir, safe_name)
    if new_path == folder_path:
        return folder_path, old_folder_name

    if os.path.exists(new_path):
        raise FileExistsError(f"A folder named '{safe_name}' already exists.")

    os.rename(folder_path, new_path)

    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        old_rep = os.path.join(new_path, f"{old_folder_name}_representative_face{ext}")
        new_rep = os.path.join(new_path, f"{safe_name}_representative_face{ext}")
        if os.path.exists(old_rep) and not os.path.exists(new_rep):
            os.rename(old_rep, new_rep)

    _remap_processed_metadata_key(Path(parent_dir), old_folder_name, safe_name)
    return new_path, safe_name


PERSON_MERGE_MIME = "application/x-sortmoments-person-folder"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _move_unique_file(src: Path, dest_dir: Path) -> tuple[bool, int]:
    """Move ``src`` into ``dest_dir``, skipping byte-identical duplicates and avoiding overwrites.

    Returns ``(moved, skipped_duplicate)``.
    """
    candidate = dest_dir / src.name
    if candidate.exists():
        try:
            if candidate.stat().st_size == src.stat().st_size and _file_sha256(candidate) == _file_sha256(src):
                src.unlink(missing_ok=True)
                return False, 1
        except OSError:
            pass

        stem, suffix = src.stem, src.suffix
        counter = 2
        while True:
            candidate = dest_dir / f"{stem}_{counter}{suffix}"
            if not candidate.exists():
                break
            try:
                if candidate.stat().st_size == src.stat().st_size and _file_sha256(candidate) == _file_sha256(src):
                    src.unlink(missing_ok=True)
                    return False, 1
            except OSError:
                pass
            counter += 1

    shutil.move(str(src), str(candidate))
    return True, 0


def merge_person_folders_on_disk(
    source_path: str,
    target_path: str,
    *,
    keep_rep: str = "target",
) -> dict[str, Any]:
    """Merge ``source_path`` person folder into ``target_path`` safely on disk.

    ``keep_rep`` controls whether ``"target"`` or ``"source"`` supplies the kept
    representative face cover image and embedding when both folders have one.
    """
    src_dir = Path(source_path)
    tgt_dir = Path(target_path)
    if not src_dir.is_dir() or not tgt_dir.is_dir():
        raise FileNotFoundError("Source or target person folder no longer exists.")
    if src_dir.resolve() == tgt_dir.resolve():
        raise ValueError("Cannot merge a person folder into itself.")
    if src_dir.name == "all_group_photos" or tgt_dir.name == "all_group_photos":
        raise ValueError("Group Photos folder cannot be merged.")

    use_source_rep = keep_rep == "source"
    moved_count = 0
    duplicates_skipped = 0
    rep_files: list[Path] = []

    for entry in sorted(src_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file():
            continue
        if "_representative_face" in entry.name:
            rep_files.append(entry)
            continue
        moved, skipped = _move_unique_file(entry, tgt_dir)
        moved_count += moved
        duplicates_skipped += skipped

    existing_tgt_reps = [
        p for p in tgt_dir.iterdir()
        if p.is_file() and "_representative_face" in p.name
    ]
    if use_source_rep and rep_files:
        for old_rep in existing_tgt_reps:
            old_rep.unlink(missing_ok=True)
        chosen = rep_files[0]
        dest_rep = tgt_dir / f"{tgt_dir.name}_representative_face{chosen.suffix.lower()}"
        shutil.move(str(chosen), str(dest_rep))
        for extra in rep_files[1:]:
            extra.unlink(missing_ok=True)
    else:
        target_has_rep = bool(existing_tgt_reps)
        for rep in rep_files:
            if not target_has_rep:
                dest_rep = tgt_dir / f"{tgt_dir.name}_representative_face{rep.suffix.lower()}"
                shutil.move(str(rep), str(dest_rep))
                target_has_rep = True
            else:
                rep.unlink(missing_ok=True)

    shutil.rmtree(src_dir, ignore_errors=True)

    # Best-effort update of persons_to_originals.pkl and person_rep_embeddings.pkl
    if src_dir.parent == tgt_dir.parent:
        pkl_path = tgt_dir.parent / "persons_to_originals.pkl"
        if pkl_path.exists():
            try:
                with pkl_path.open("rb") as fh:
                    mapping = pickle.load(fh)
                if isinstance(mapping, dict):
                    src_originals = list(mapping.pop(src_dir.name, []) or [])
                    tgt_originals = list(mapping.get(tgt_dir.name, []) or [])
                    seen = set(tgt_originals)
                    for p in src_originals:
                        if p not in seen:
                            tgt_originals.append(p)
                            seen.add(p)
                    mapping[tgt_dir.name] = tgt_originals
                    with pkl_path.open("wb") as fh:
                        pickle.dump(mapping, fh)
            except Exception:
                pass

        emb_path = tgt_dir.parent / "person_rep_embeddings.pkl"
        if emb_path.exists():
            try:
                with emb_path.open("rb") as fh:
                    emb_map = pickle.load(fh)
                if isinstance(emb_map, dict):
                    src_emb = emb_map.pop(src_dir.name, None)
                    if use_source_rep and src_emb is not None:
                        emb_map[tgt_dir.name] = src_emb
                    elif tgt_dir.name not in emb_map and src_emb is not None:
                        emb_map[tgt_dir.name] = src_emb
                    with emb_path.open("wb") as fh:
                        pickle.dump(emb_map, fh)
            except Exception:
                pass

    target_count = sum(
        1
        for p in tgt_dir.iterdir()
        if p.is_file() and "_representative_face" not in p.name and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return {
        "moved": moved_count,
        "duplicates_skipped": duplicates_skipped,
        "target_count": target_count,
        "source_name": src_dir.name,
        "target_name": tgt_dir.name,
    }


# ---------------------------------------------------------------------------
# Responsive FlowLayout
# ---------------------------------------------------------------------------

class FlowLayout(QLayout):
    """Responsive wrapping layout for person cards and photo thumbnails."""

    def __init__(self, parent: QWidget | None = None, margin: int = 0, spacing: int = 16) -> None:
        super().__init__(parent)
        self.setContentsMargins(margin, margin, margin, margin)
        self._spacing = spacing
        self._items: list[QLayoutItem] = []

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> QLayoutItem | None:
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def spacing(self) -> int:
        return self._spacing if self._spacing >= 0 else 16

    def setSpacing(self, spacing: int) -> None:
        self._spacing = spacing

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, max(1, width), 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x = effective.x()
        y = effective.y()
        line_height = 0
        space = self.spacing()

        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue

            item_size = item.sizeHint()
            next_x = x + item_size.width() + space
            if next_x - space > effective.right() and line_height > 0:
                x = effective.x()
                y = y + line_height + space
                next_x = x + item_size.width() + space
                line_height = 0

            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), item_size))

            x = next_x
            line_height = max(line_height, item_size.height())

        return y + line_height - rect.y() + margins.bottom()


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------

class SidebarNavButton(QPushButton):
    """Sidebar pill button with vector icon, label, and optional count badge."""

    def __init__(
        self,
        key: str,
        label: str,
        icon_kind: str,
        show_badge: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("", parent)
        self.key = key
        self.icon_kind = icon_kind
        self.setProperty("navItem", "true")
        self.setProperty("active", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(36)
        self.setAccessibleName(label)

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 0, 8, 0)
        row.setSpacing(8)

        self.icon_label = QLabel()
        self.icon_label.setFixedSize(16, 16)
        self.icon_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self.icon_label)

        self.text_label = QLabel(label)
        self.text_label.setFont(ui_font(13, QFont.Weight.Medium))
        self.text_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(self.text_label, stretch=1)

        self.count_badge: QLabel | None = None
        if show_badge:
            self.count_badge = QLabel("0")
            self.count_badge.setObjectName("NavCountBadge")
            self.count_badge.setProperty("active", "false")
            self.count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.count_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            row.addWidget(self.count_badge)

        self.set_active(False)

    def set_label(self, text: str) -> None:
        self.text_label.setText(text)
        self.setAccessibleName(text)

    def set_count(self, count: int) -> None:
        if self.count_badge is not None:
            self.count_badge.setText(str(max(0, int(count))))

    def set_active(self, active: bool) -> None:
        val = "true" if active else "false"
        self.setProperty("active", val)
        self.style().unpolish(self)
        self.style().polish(self)

        icon_color = COLORS["accent_hover"] if active else COLORS["text_secondary"]
        self.icon_label.setPixmap(create_vector_pixmap(self.icon_kind, size=15, color=icon_color))
        self.text_label.setStyleSheet(
            f"color: {COLORS['text_primary'] if active else COLORS['text_secondary']};"
        )
        self.text_label.setFont(
            ui_font(13, QFont.Weight.DemiBold if active else QFont.Weight.Medium)
        )

        if self.count_badge is not None:
            self.count_badge.setProperty("active", val)
            self.count_badge.style().unpolish(self.count_badge)
            self.count_badge.style().polish(self.count_badge)


class SidebarWidget(QFrame):
    """Fixed 228px workspace sidebar with brand, library filters, tools, and GPU pill."""

    filter_selected = pyqtSignal(str)
    settings_clicked = pyqtSignal()
    diagnostics_clicked = pyqtSignal()
    model_switch_clicked = pyqtSignal()

    def __init__(self, version_text: str = "v1.1", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(228)
        self.nav_buttons: dict[str, SidebarNavButton] = {}
        self._active_key = "all"
        self._current_model_name = "buffalo_l"
        self._badge_anim: QVariantAnimation | None = None
        self._badge_rest_x = 4
        self._badge_rest_y = 3
        self._init_ui(version_text)

    def _init_ui(self, version_text: str) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(6)

        # Brand Mark
        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(4, 2, 4, 12)
        brand_row.setSpacing(10)

        logo_label = QLabel()
        logo_label.setFixedSize(28, 28)
        logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_label.setStyleSheet("background: transparent; border: none;")
        dpr = max(1.0, float(self.devicePixelRatioF()))
        target_px = max(28, int(round(28 * dpr)))
        pix = QPixmap()
        svg_path = resource_path("logo.svg")
        if svg_path.exists():
            svg_icon = QIcon(str(svg_path))
            if not svg_icon.isNull():
                pix = svg_icon.pixmap(QSize(28, 28), dpr)
        if pix.isNull():
            logo_path = resource_path("logo.png")
            if logo_path.exists():
                raw_pix = QPixmap(str(logo_path))
                if not raw_pix.isNull():
                    pix = raw_pix.scaled(
                        target_px,
                        target_px,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    pix.setDevicePixelRatio(dpr)
        if not pix.isNull():
            logo_label.setPixmap(pix)
        brand_row.addWidget(logo_label)

        brand_title = QLabel("Sort Moments")
        brand_title.setFont(ui_font(14, QFont.Weight.Bold))
        brand_row.addWidget(brand_title)

        version_pill = QLabel(version_text)
        version_pill.setObjectName("VersionPill")
        brand_row.addWidget(version_pill)
        brand_row.addStretch()

        layout.addLayout(brand_row)

        # LIBRARY Section
        lib_hdr = QLabel("LIBRARY")
        lib_hdr.setObjectName("SidebarSectionLabel")
        layout.addWidget(lib_hdr)

        library_items = [
            ("all", "All People", "people"),
            ("multi", "Multi-Photo", "multi_photo"),
            ("group", "Group Photos (3+)", "group"),
            ("single", "Single Photos", "person"),
        ]
        for key, label, icon_kind in library_items:
            btn = SidebarNavButton(key, label, icon_kind, show_badge=True)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_filter_clicked(k))
            layout.addWidget(btn)
            self.nav_buttons[key] = btn

        layout.addSpacing(12)

        # TOOLS Section
        tools_hdr = QLabel("TOOLS")
        tools_hdr.setObjectName("SidebarSectionLabel")
        layout.addWidget(tools_hdr)

        settings_btn = SidebarNavButton("settings", "Settings", "settings", show_badge=False)
        settings_btn.clicked.connect(self._on_settings_clicked)
        layout.addWidget(settings_btn)
        self.nav_buttons["settings"] = settings_btn

        diag_btn = SidebarNavButton("diagnostics", "Diagnostics & Logs", "diagnostics", show_badge=False)
        diag_btn.clicked.connect(self.diagnostics_clicked.emit)
        layout.addWidget(diag_btn)
        self.nav_buttons["diagnostics"] = diag_btn

        layout.addSpacing(12)

        tips_hdr = QLabel("QUICK TIPS")
        tips_hdr.setObjectName("SidebarSectionLabel")
        layout.addWidget(tips_hdr)

        self.tips_card = QFrame()
        self.tips_card.setObjectName("SidebarTipsCard")
        tips_layout = QVBoxLayout(self.tips_card)
        tips_layout.setContentsMargins(11, 10, 11, 10)
        tips_layout.setSpacing(8)

        tips = [
            ("merge", "Merge people", "Drag a card onto another to combine"),
            ("folder", "Drop anywhere", "Drop a folder or photo onto window"),
            ("person", "Quick rename", "Hover a card or edit folder title"),
            ("arrow_right", "Lightbox keys", "Use \u2190 / \u2192 arrows, Esc to close"),
        ]
        for icon_kind, tip_title, tip_desc in tips:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)

            icon_lbl = QLabel()
            icon_lbl.setFixedSize(14, 14)
            icon_lbl.setPixmap(create_vector_pixmap(icon_kind, size=13, color=COLORS["accent_hover"], stroke_width=1.5))
            row.addWidget(icon_lbl, alignment=Qt.AlignmentFlag.AlignTop)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(1)

            t_lbl = QLabel(tip_title)
            t_lbl.setFont(ui_font(11, QFont.Weight.DemiBold))
            t_lbl.setStyleSheet(f"color: {COLORS['text_primary']};")
            text_col.addWidget(t_lbl)

            d_lbl = QLabel(tip_desc)
            d_lbl.setFont(ui_font(10))
            d_lbl.setStyleSheet(f"color: {COLORS['text_muted']};")
            d_lbl.setWordWrap(True)
            text_col.addWidget(d_lbl)

            row.addLayout(text_col, stretch=1)
            tips_layout.addLayout(row)

        layout.addWidget(self.tips_card)

        layout.addStretch()

        # Hardware Status Pill pinned at bottom
        hw_pill = QFrame()
        hw_pill.setObjectName("HardwareStatusPill")
        hw_layout = QHBoxLayout(hw_pill)
        hw_layout.setContentsMargins(10, 8, 10, 8)
        hw_layout.setSpacing(7)

        self.hw_dot_label = QLabel()
        self.hw_dot_label.setFixedSize(8, 8)
        hw_layout.addWidget(self.hw_dot_label)

        self.hw_text_label = QLabel("CPU")
        self.hw_text_label.setFont(ui_font(11, QFont.Weight.Medium))
        self.hw_text_label.setStyleSheet(f"color: {COLORS['text_primary']};")
        hw_layout.addWidget(self.hw_text_label, stretch=1)

        self._model_badge_host = QWidget(hw_pill)
        self._model_badge_host.setAcceptDrops(False)
        self._model_badge_host.setStyleSheet("background: transparent;")

        self.model_badge = QPushButton("buffalo_l \u25be", self._model_badge_host)
        self.model_badge.setObjectName("ModelBadge")
        self.model_badge.setProperty("pulse", "false")
        self.model_badge.setAcceptDrops(False)
        self.model_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_badge.clicked.connect(self.model_switch_clicked.emit)
        self._sync_model_badge_geometry()

        hw_layout.addWidget(self._model_badge_host)

        layout.addWidget(hw_pill)

        self.set_active_nav("all")
        self.update_hardware_status("CPU", is_gpu=False)

    def _sync_model_badge_geometry(self) -> None:
        hint = self.model_badge.sizeHint()
        bw = max(hint.width(), 56)
        bh = max(hint.height(), 20)
        self._model_badge_host.setFixedSize(bw + self._badge_rest_x * 2, bh + self._badge_rest_y * 2)
        self.model_badge.setGeometry(self._badge_rest_x, self._badge_rest_y, bw, bh)

    def _set_badge_pulse(self, enabled: bool) -> None:
        self.model_badge.setProperty("pulse", "true" if enabled else "false")
        self.model_badge.style().unpolish(self.model_badge)
        self.model_badge.style().polish(self.model_badge)

    def trigger_model_badge_attention(self) -> None:
        """Briefly pop and wiggle the bottom-left model badge to draw user attention."""
        self.stop_animations()
        self._set_badge_pulse(True)
        anim = QVariantAnimation(self)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.setDuration(1100)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def _on_tick(val: Any) -> None:
            t = float(val)
            dx = int(round(4.0 * math.sin(t * 6.0 * math.pi) * (1.0 - t)))
            dy = int(round(-3.0 * math.sin(t * math.pi)))
            self.model_badge.move(self._badge_rest_x + dx, self._badge_rest_y + dy)

        def _on_done() -> None:
            self.model_badge.move(self._badge_rest_x, self._badge_rest_y)
            self._set_badge_pulse(False)

        anim.valueChanged.connect(_on_tick)
        anim.finished.connect(_on_done)
        self._badge_anim = anim
        anim.start()

    def stop_animations(self) -> None:
        if self._badge_anim is not None:
            self._badge_anim.stop()
            self._badge_anim.deleteLater()
            self._badge_anim = None
        self.model_badge.move(self._badge_rest_x, self._badge_rest_y)
        self._set_badge_pulse(False)

    def _on_filter_clicked(self, key: str) -> None:
        self.set_active_nav(key)
        self.filter_selected.emit(key)

    def _on_settings_clicked(self) -> None:
        self.set_active_nav("settings")
        self.settings_clicked.emit()

    def set_active_nav(self, key: str) -> None:
        self._active_key = key
        for btn_key, btn in self.nav_buttons.items():
            if btn_key == "diagnostics":
                continue
            btn.set_active(btn_key == key)

    def update_counts(self, counts: dict[str, int], min_group_faces: int = 3) -> None:
        for key in ("all", "multi", "group", "single"):
            if key in self.nav_buttons:
                self.nav_buttons[key].set_count(counts.get(key, 0))
        if "group" in self.nav_buttons:
            self.nav_buttons["group"].set_label(f"Group Photos ({min_group_faces}+)")

    def update_hardware_status(self, label: str, is_gpu: bool, model_name: str = "buffalo_l") -> None:
        dot_color = COLORS["success"] if is_gpu else COLORS["text_secondary"]
        self.hw_dot_label.setPixmap(create_status_dot_pixmap(dot_color, diameter=8))
        self.hw_text_label.setText(label)
        self._current_model_name = str(model_name or "buffalo_l")
        self.model_badge.setText(f"{self._current_model_name} \u25be")
        self.model_badge.setToolTip(
            f"Active AI face model: {self._current_model_name}\n"
            "Click to swap or download backend (buffalo_l / antelopev2)"
        )
        self._sync_model_badge_geometry()


# ---------------------------------------------------------------------------
# Slim Top Utility Bar (56px)
# ---------------------------------------------------------------------------

class TopUtilityBar(QFrame):
    """56px top bar with source folder pill, search input, Open Output, and Start/Stop CTA."""

    browse_clicked = pyqtSignal()
    search_changed = pyqtSignal(str)
    open_output_clicked = pyqtSignal()
    start_clicked = pyqtSignal()
    start_fresh_clicked = pyqtSignal()
    stop_clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("TopBar")
        self.setFixedHeight(56)
        self._full_folder_path = ""
        self._is_processing = False
        self._can_start = False
        self._resume_available = False
        self._resumed_cached_count = 0
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(20, 8, 20, 8)
        layout.setSpacing(10)

        # Source folder pill
        self.source_pill = QFrame()
        self.source_pill.setObjectName("SourceFolderPill")
        self.source_pill.setFixedHeight(36)
        pill_layout = QHBoxLayout(self.source_pill)
        pill_layout.setContentsMargins(10, 0, 6, 0)
        pill_layout.setSpacing(8)

        folder_icon = QLabel()
        folder_icon.setPixmap(create_vector_pixmap("folder", size=14, color=COLORS["text_secondary"]))
        folder_icon.setFixedSize(16, 16)
        pill_layout.addWidget(folder_icon)

        self.folder_path_label = QLabel("No folder selected")
        self.folder_path_label.setFont(ui_font(12, QFont.Weight.Medium))
        self.folder_path_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        self.folder_path_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        pill_layout.addWidget(self.folder_path_label, stretch=1)

        self.summary_badge = QLabel("")
        self.summary_badge.setObjectName("SourceBadge")
        self.summary_badge.setVisible(False)
        pill_layout.addWidget(self.summary_badge)

        self.change_btn = QPushButton("Select")
        self.change_btn.setProperty("variant", "ghost")
        self.change_btn.setFixedHeight(26)
        self.change_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.change_btn.clicked.connect(self.browse_clicked.emit)
        pill_layout.addWidget(self.change_btn)

        layout.addWidget(self.source_pill, stretch=1)

        # Search input
        self.search_input = QLineEdit()
        self.search_input.setObjectName("SearchInput")
        self.search_input.setPlaceholderText("Search people...")
        self.search_input.setClearButtonEnabled(True)
        self.search_input.setAcceptDrops(False)
        self.search_input.setFixedHeight(36)
        self.search_input.setMinimumWidth(165)
        self.search_input.setMaximumWidth(235)
        self.search_input.addAction(
            create_vector_icon("search", 14, COLORS["text_muted"]),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.search_input.textChanged.connect(self.search_changed.emit)
        layout.addWidget(self.search_input)

        # Open Output button
        self.open_output_btn = QPushButton("Open Output")
        self.open_output_btn.setProperty("variant", "secondary")
        self.open_output_btn.setFixedHeight(36)
        self.open_output_btn.setEnabled(False)
        self.open_output_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_output_btn.clicked.connect(self.open_output_clicked.emit)
        layout.addWidget(self.open_output_btn)

        # Optional Start Fresh CTA (visible only when a resumable checkpoint exists)
        self.start_fresh_btn = QPushButton("Start Fresh")
        self.start_fresh_btn.setProperty("variant", "secondary")
        self.start_fresh_btn.setFixedHeight(36)
        self.start_fresh_btn.setAcceptDrops(False)
        self.start_fresh_btn.setVisible(False)
        self.start_fresh_btn.setEnabled(False)
        self.start_fresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_fresh_btn.setToolTip("Discard saved checkpoint and scan from scratch")
        self.start_fresh_btn.clicked.connect(self.start_fresh_clicked.emit)
        layout.addWidget(self.start_fresh_btn)

        # Single primary CTA button (Start Organizing / Resume Organizing <-> Stop)
        self.action_btn = QPushButton("Start Organizing")
        self.action_btn.setProperty("variant", "success")
        self.action_btn.setFixedHeight(36)
        self.action_btn.setMinimumWidth(134)
        self.action_btn.setEnabled(False)
        self.action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.action_btn.clicked.connect(self._on_action_clicked)
        layout.addWidget(self.action_btn)

    def _on_action_clicked(self) -> None:
        if self._is_processing:
            self.stop_clicked.emit()
        else:
            self.start_clicked.emit()

    def set_folder_display(self, folder_path: str, badge_text: str = "") -> None:
        self._full_folder_path = folder_path
        if folder_path:
            self.folder_path_label.setStyleSheet(f"color: {COLORS['text_primary']};")
            self.folder_path_label.setToolTip(folder_path)
            self.change_btn.setText("Change")
        else:
            self.folder_path_label.setStyleSheet(f"color: {COLORS['text_muted']};")
            self.folder_path_label.setToolTip("")
            self.change_btn.setText("Select")

        if badge_text:
            self.summary_badge.setText(badge_text)
            self.summary_badge.setVisible(True)
        else:
            self.summary_badge.setVisible(False)
        self._update_elided_path()
        QTimer.singleShot(0, self._update_elided_path)

    def set_summary_badge(self, badge_text: str) -> None:
        if badge_text:
            self.summary_badge.setText(badge_text)
            self.summary_badge.setVisible(True)
        else:
            self.summary_badge.setVisible(False)
        self._update_elided_path()
        QTimer.singleShot(0, self._update_elided_path)

    def set_output_enabled(self, enabled: bool) -> None:
        self.open_output_btn.setEnabled(bool(enabled))

    def set_can_start(self, can_start: bool) -> None:
        self._can_start = bool(can_start)
        if not self._is_processing:
            self.action_btn.setEnabled(self._can_start)
            self.start_fresh_btn.setEnabled(self._can_start)

    def set_resume_available(self, resumed_count: int, total_images: int = 0) -> None:
        self._resumed_cached_count = max(0, int(resumed_count or 0))
        self._resume_available = self._resumed_cached_count > 0
        if not self._is_processing:
            if self._resume_available:
                self.action_btn.setText("Resume Organizing")
                if total_images > 0:
                    self.action_btn.setToolTip(
                        f"Resume from {self._resumed_cached_count:,} / {total_images:,} cached photos"
                    )
                else:
                    self.action_btn.setToolTip(
                        f"Resume from {self._resumed_cached_count:,} cached photos"
                    )
                self.start_fresh_btn.setVisible(True)
                self.start_fresh_btn.setEnabled(self._can_start)
            else:
                self.action_btn.setText("Start Organizing")
                self.action_btn.setToolTip("")
                self.start_fresh_btn.setVisible(False)

    def set_processing(self, is_processing: bool) -> None:
        self._is_processing = bool(is_processing)
        if self._is_processing:
            self.action_btn.setText("Stop")
            self.action_btn.setProperty("variant", "danger")
            self.action_btn.setEnabled(True)
            self.change_btn.setEnabled(False)
            self.start_fresh_btn.setVisible(False)
            self.start_fresh_btn.setEnabled(False)
        else:
            self.action_btn.setText("Resume Organizing" if self._resume_available else "Start Organizing")
            self.action_btn.setProperty("variant", "success")
            self.action_btn.setEnabled(self._can_start)
            self.change_btn.setEnabled(True)
            self.start_fresh_btn.setVisible(self._resume_available)
            self.start_fresh_btn.setEnabled(self._can_start)

        self.action_btn.style().unpolish(self.action_btn)
        self.action_btn.style().polish(self.action_btn)

    def set_stopping(self) -> None:
        if self._is_processing:
            self.action_btn.setText("Stopping...")
            self.action_btn.setEnabled(False)

    def _update_elided_path(self) -> None:
        if not self._full_folder_path:
            self.folder_path_label.setText("No folder selected")
            return
        avail = max(90, self.folder_path_label.width() - 4)
        fm = QFontMetrics(self.folder_path_label.font())
        elided = fm.elidedText(self._full_folder_path, Qt.TextElideMode.ElideMiddle, avail)
        self.folder_path_label.setText(elided)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided_path()


# ---------------------------------------------------------------------------
# DropZone & Whole-Window DragDropOverlay
# ---------------------------------------------------------------------------

def is_running_as_admin() -> bool:
    """Return True on Windows when the process holds an elevated Administrator token."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def accept_external_drop_event(event) -> None:
    """Accept an external drag/drop event preferring CopyAction when supported."""
    if event.possibleActions() & Qt.DropAction.CopyAction:
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
    else:
        event.acceptProposedAction()


def _resolve_local_folder(candidate: str) -> str | None:
    cleaned = candidate.strip().strip('"').strip("'")
    if not cleaned:
        return None
    if cleaned.lower().startswith("file://"):
        cleaned = QUrl(cleaned).toLocalFile()
    if not cleaned:
        return None
    norm = os.path.normpath(cleaned)
    if os.path.isdir(norm):
        return norm
    if os.path.isfile(norm):
        return os.path.dirname(norm)
    return None


def extract_dropped_folder(mime_data) -> str | None:
    """Resolve dropped folder URL (or parent folder of a dropped local file)."""
    if not mime_data:
        return None
    if mime_data.hasUrls():
        for url in mime_data.urls():
            resolved = _resolve_local_folder(url.toLocalFile())
            if resolved:
                return resolved
    if mime_data.hasText():
        for line in mime_data.text().strip().splitlines():
            resolved = _resolve_local_folder(line)
            if resolved:
                return resolved
    return None


class DropZone(QFrame):
    """Architectural empty-state drop zone with custom QPainter vector art."""

    clicked = pyqtSignal()
    folder_dropped = pyqtSignal(str)

    SUPPORTED_FORMAT_BADGES = ("JPG", "PNG", "BMP", "WebP", "HEIC / HEIF", "JXL")

    def __init__(self, parent: QWidget | None = None, *, accept_drops: bool = True) -> None:
        super().__init__(parent)
        self.setAcceptDrops(accept_drops)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumSize(460, 290)
        self.setMaximumWidth(620)
        self.setProperty("dragActive", "false")
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setContentsMargins(36, 36, 36, 36)
        layout.setSpacing(12)

        icon_label = QLabel()
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_label.setPixmap(create_folder_stack_pixmap(84, 68))
        icon_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(icon_label)

        layout.addSpacing(4)

        headline = QLabel("Drop a photo folder here")
        headline.setFont(ui_font(18, QFont.Weight.Bold))
        headline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        headline.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(headline)

        subtitle = QLabel("or click to browse — scans nested subfolders recursively")
        subtitle.setFont(ui_font(13))
        subtitle.setStyleSheet(f"color: {COLORS['text_secondary']};")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(subtitle)

        layout.addSpacing(4)

        chips_row = QHBoxLayout()
        chips_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chips_row.setSpacing(6)
        for fmt in self.SUPPORTED_FORMAT_BADGES:
            chip = QLabel(fmt)
            chip.setObjectName("FormatChip")
            chip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            chips_row.addWidget(chip)
        layout.addLayout(chips_row)

        note = QLabel("100% local AI processing — your original photos stay untouched")
        note.setFont(ui_font(11))
        note.setStyleSheet(f"color: {COLORS['text_muted']};")
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        note.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(note)

        self.admin_warning_label = QLabel(
            "Running as Administrator — Windows blocks drag-and-drop from File Explorer. "
            "Launch normally from Explorer or click here to browse."
        )
        self.admin_warning_label.setFont(ui_font(11))
        self.admin_warning_label.setWordWrap(True)
        self.admin_warning_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.admin_warning_label.setStyleSheet(
            "color: #f59e0b; "
            "background-color: rgba(245, 158, 11, 0.10); "
            "border: 1px solid rgba(245, 158, 11, 0.30); "
            "border-radius: 8px; "
            "padding: 6px 12px;"
        )
        self.admin_warning_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.admin_warning_label.setVisible(is_running_as_admin())
        layout.addWidget(self.admin_warning_label)

    def _set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if extract_dropped_folder(event.mimeData()):
            self._set_drag_active(True)
            accept_external_drop_event(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if extract_dropped_folder(event.mimeData()):
            self._set_drag_active(True)
            accept_external_drop_event(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_drag_active(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_drag_active(False)
        folder = extract_dropped_folder(event.mimeData())
        if folder:
            self.folder_dropped.emit(folder)
            accept_external_drop_event(event)


class DragDropOverlay(QFrame):
    """Crisp whole-window highlight overlay shown when dragging a folder onto SortMomentsApp."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(12)

        icon_label = QLabel()
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_label.setPixmap(create_folder_stack_pixmap(90, 74))
        icon_label.setAcceptDrops(False)
        icon_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(icon_label)

        self.title_label = QLabel("Drop folder to open in Sort Moments")
        self.title_label.setFont(ui_font(20, QFont.Weight.Bold))
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setAcceptDrops(False)
        self.title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self.title_label)

        self.subtitle_label = QLabel("Scans JPG, PNG, BMP, WebP, HEIC/HEIF, and JXL recursively")
        self.subtitle_label.setFont(ui_font(13))
        self.subtitle_label.setStyleSheet(f"color: {COLORS['accent_hover']};")
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_label.setAcceptDrops(False)
        self.subtitle_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self.subtitle_label)

    def set_has_existing_folder(self, has_folder: bool) -> None:
        if has_folder:
            self.subtitle_label.setText("Replaces current source folder and resets workspace results")
        else:
            self.subtitle_label.setText("Scans JPG, PNG, BMP, WebP, HEIC/HEIF, and JXL recursively")


# ---------------------------------------------------------------------------
# 4-up Astra 6.3 KPI Strip
# ---------------------------------------------------------------------------

class KpiCard(QFrame):
    """Single compact KPI tile with tabular numeral and 1-line subtitle."""

    def __init__(self, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("KpiCard")
        self.setFixedHeight(84)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setFont(ui_font(11, QFont.Weight.DemiBold))
        self.title_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        layout.addWidget(self.title_label)

        self.value_label = QLabel("—")
        self.value_label.setFont(ui_font(24, QFont.Weight.Bold))
        layout.addWidget(self.value_label)

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setFont(ui_font(11))
        self.subtitle_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        layout.addWidget(self.subtitle_label)

    def set_data(self, value: str, subtitle: str | None = None, title: str | None = None) -> None:
        self.value_label.setText(value)
        if subtitle is not None:
            self.subtitle_label.setText(subtitle)
        if title is not None:
            self.title_label.setText(title)


class KpiStrip(QWidget):
    """4-up KPI strip: Photos | Faces | People | Group Photos (N+)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.photos_card = KpiCard("Photos", "Ready to scan")
        self.faces_card = KpiCard("Faces", "Pending organization")
        self.people_card = KpiCard("People", "Unique clusters")
        self.groups_card = KpiCard("Group Photos 3+", "3+ faces per photo")

        for card in (self.photos_card, self.faces_card, self.people_card, self.groups_card):
            layout.addWidget(card, stretch=1)

    def set_min_group_faces(self, min_faces: int) -> None:
        self.groups_card.title_label.setText(f"Group Photos {min_faces}+")
        self.groups_card.subtitle_label.setText(f"{min_faces}+ faces detected")

    def set_scanning(self) -> None:
        self.photos_card.set_data("...", "Scanning folders...")
        self.faces_card.set_data("—", "Pending organization")
        self.people_card.set_data("—", "Pending organization")
        self.groups_card.set_data("—")

    def set_scan_metrics(self, summary: dict[str, Any], min_group_faces: int = 3) -> None:
        total = int(summary.get("total_images", 0))
        sub_imgs = int(summary.get("subfolder_images", 0))
        sub_cnt = int(summary.get("subfolder_count", 0))
        by_ext = summary.get("by_extension") or {}

        if total == 0:
            subtitle = "No supported images found"
        elif sub_imgs > 0:
            subtitle = f"{sub_imgs} in {sub_cnt} subfolder" + ("" if sub_cnt == 1 else "s")
        else:
            fmt_count = len(by_ext)
            subtitle = f"Root folder • {fmt_count} format" + ("" if fmt_count == 1 else "s")

        self.photos_card.set_data(f"{total:,}", subtitle)
        self.faces_card.set_data("—", "Click Start Organizing")
        self.people_card.set_data("—", "Pending clustering")
        self.groups_card.set_data(
            "—",
            f"{min_group_faces}+ faces detected",
            title=f"Group Photos {min_group_faces}+",
        )

    def set_run_metrics(
        self,
        *,
        photos: int,
        faces: int,
        people: int,
        groups: int,
        min_group_faces: int = 3,
    ) -> None:
        current_sub = self.photos_card.subtitle_label.text()
        photo_sub = (
            current_sub
            if ("subfolder" in current_sub or "Root folder" in current_sub)
            else "Organized source photos"
        )
        self.photos_card.set_data(f"{photos:,}", photo_sub)
        self.faces_card.set_data(f"{faces:,}", "Detected & embedded")
        self.people_card.set_data(f"{people:,}", "Identified folders")
        self.groups_card.set_data(
            f"{groups:,}",
            f"{min_group_faces}+ faces detected",
            title=f"Group Photos {min_group_faces}+",
        )


# ---------------------------------------------------------------------------
# Live Progress Strip (hidden when idle)
# ---------------------------------------------------------------------------

class LiveProgressStrip(QFrame):
    """Compact live progress bar strip wired to pipeline telemetry + elapsed/ETA clock."""

    diagnostics_requested = pyqtSignal()

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_secs = max(0, int(round(float(seconds))))
        hours, rem = divmod(total_secs, 3600)
        mins, secs = divmod(rem, 60)
        if hours > 0:
            return f"{hours:02d}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ProgressStrip")
        self.setProperty("state", "idle")
        self.setVisible(False)
        self._elapsed_seconds = 0

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._tick_elapsed)

        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(10)

        self.step_pill = QLabel("Step 1/3")
        self.step_pill.setObjectName("StepPill")
        self.step_pill.setProperty("state", "running")
        self.step_pill.setAcceptDrops(False)
        top.addWidget(self.step_pill)

        self.resumed_badge = QLabel("")
        self.resumed_badge.setObjectName("SourceBadge")
        self.resumed_badge.setFont(ui_font(11, QFont.Weight.DemiBold))
        self.resumed_badge.setVisible(False)
        self.resumed_badge.setAcceptDrops(False)
        top.addWidget(self.resumed_badge)

        self.message_label = QLabel("Preparing...")
        self.message_label.setFont(ui_font(13, QFont.Weight.DemiBold))
        self.message_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.message_label.setAcceptDrops(False)
        top.addWidget(self.message_label, stretch=1)

        self.counter_label = QLabel("")
        self.counter_label.setFont(ui_font(12, QFont.Weight.Medium))
        self.counter_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.counter_label.setAcceptDrops(False)
        top.addWidget(self.counter_label)

        self.elapsed_label = QLabel("00:00")
        self.elapsed_label.setFont(ui_font(12, QFont.Weight.DemiBold))
        self.elapsed_label.setStyleSheet(f"color: {COLORS['text_muted']};")
        self.elapsed_label.setAcceptDrops(False)
        top.addWidget(self.elapsed_label)

        self.diag_btn = QPushButton("Diagnostics & Logs")
        self.diag_btn.setProperty("variant", "secondary")
        self.diag_btn.setFixedHeight(28)
        self.diag_btn.setVisible(False)
        self.diag_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.diag_btn.clicked.connect(self.diagnostics_requested.emit)
        top.addWidget(self.diag_btn)

        layout.addLayout(top)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("WorkspaceProgressBar")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.meta_label = QLabel("")
        self.meta_label.setFont(ui_font(11, QFont.Weight.Medium))
        self.meta_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        self.meta_label.setVisible(False)
        self.meta_label.setAcceptDrops(False)
        layout.addWidget(self.meta_label)

    def _set_visual_state(self, state: str) -> None:
        self.setProperty("state", state)
        self.style().unpolish(self)
        self.style().polish(self)

        self.step_pill.setProperty("state", state)
        self.step_pill.style().unpolish(self.step_pill)
        self.step_pill.style().polish(self.step_pill)

    def _tick_elapsed(self) -> None:
        self._elapsed_seconds += 1
        self.elapsed_label.setText(self._format_duration(self._elapsed_seconds))

    def start_run(self) -> None:
        self._elapsed_seconds = 0
        self.elapsed_label.setText("00:00")
        self.diag_btn.setVisible(False)
        self.resumed_badge.setText("")
        self.resumed_badge.setVisible(False)
        self.meta_label.setText("")
        self.meta_label.setVisible(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(2)
        self.step_pill.setText("Step 1/3")
        self.message_label.setText("Initializing AI face pipeline...")
        self.counter_label.setText("")
        self._set_visual_state("running")
        self.setVisible(True)
        self._elapsed_timer.start()

    def update_stage_progress(self, info: dict[str, Any]) -> None:
        step = int(info.get("step", 1))
        current = int(info.get("current", 0))
        total = int(info.get("total", 0))
        unit = str(info.get("unit", "photos"))
        percent = max(0, min(100, int(info.get("percent", 0))))
        message = str(info.get("message", ""))

        self.step_pill.setText(f"Step {step}/3")
        if message:
            self.message_label.setText(message)

        if total > 0 and unit != "percent":
            self.counter_label.setText(f"{current:,} / {total:,} {unit}")
        elif unit == "percent" or total > 0:
            self.counter_label.setText(f"{percent}%")
        else:
            self.counter_label.setText("")

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(percent)

        resumed_count = int(info.get("resumed_count") or 0)
        if resumed_count > 0:
            self.resumed_badge.setText(f"Resumed ({resumed_count:,} cached)")
            self.resumed_badge.setVisible(True)
        else:
            self.resumed_badge.setVisible(False)

        meta_parts: list[str] = []
        faces_found = info.get("faces_found")
        if faces_found is not None and int(faces_found) > 0:
            meta_parts.append(f"{int(faces_found):,} faces")
        rate = float(info.get("rate") or 0.0)
        if rate > 0.0:
            rate_unit = "files/s" if unit == "files" else "img/s"
            meta_parts.append(f"{rate:.1f} {rate_unit}")
        eta_seconds = info.get("eta_seconds")
        if eta_seconds is not None and float(eta_seconds) > 0.5:
            meta_parts.append(f"ETA {self._format_duration(float(eta_seconds))}")

        if meta_parts:
            self.meta_label.setText("  •  ".join(meta_parts))
            self.meta_label.setVisible(True)
        else:
            self.meta_label.setVisible(False)

    def update_progress(
        self,
        step: int,
        current: int,
        total: int,
        message: str,
        percent: int,
    ) -> None:
        self.step_pill.setText(f"Step {step}/3")
        self.message_label.setText(message)
        if total > 0:
            self.counter_label.setText(f"{current} / {total} photos")
        else:
            self.counter_label.setText("")

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(max(0, min(100, percent)))

    def set_completed(self, message: str) -> None:
        self._elapsed_timer.stop()
        self.diag_btn.setVisible(False)
        self.resumed_badge.setVisible(False)
        self.meta_label.setVisible(False)
        self.step_pill.setText("Done")
        self.message_label.setText(message)
        self.counter_label.setText("100%")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self._set_visual_state("done")
        self.setVisible(True)

    def set_stopped(self, message: str = "Organization stopped by user") -> None:
        self._elapsed_timer.stop()
        self.diag_btn.setVisible(False)
        self.resumed_badge.setVisible(False)
        self.meta_label.setVisible(False)
        self.step_pill.setText("Stopped")
        self.message_label.setText(message)
        self.counter_label.setText("")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_visual_state("idle")
        self.setVisible(True)

    def set_error(self, error_msg: str) -> None:
        self._elapsed_timer.stop()
        self.resumed_badge.setVisible(False)
        self.meta_label.setVisible(False)
        self.step_pill.setText("Error")
        short = error_msg.splitlines()[0] if error_msg else "Processing failed"
        if len(short) > 90:
            short = short[:87] + "..."
        self.message_label.setText(short)
        self.counter_label.setText("")
        self.progress_bar.setVisible(False)
        self.diag_btn.setVisible(True)
        self._set_visual_state("error")
        self.setVisible(True)

    def reset_idle(self) -> None:
        self._elapsed_timer.stop()
        self.diag_btn.setVisible(False)
        self.resumed_badge.setVisible(False)
        self.meta_label.setVisible(False)
        self.setVisible(False)


# ---------------------------------------------------------------------------
# PersonCard (196x248, 16:13 rounded-top painter thumbnail, hover Rename)
# ---------------------------------------------------------------------------

class RoundedTopImageCanvas(QWidget):
    """Paints a QPixmap clipped smoothly to top-rounded corners (zero QSS bleed)."""

    def __init__(
        self,
        radius: float = 11.0,
        placeholder_kind: str = "person",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._radius = radius
        self._placeholder_kind = placeholder_kind
        self._pixmap: QPixmap | None = None
        self._match_badge_text: str = ""
        self._match_badge_align: str = "right"
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._pixmap = pixmap if (pixmap is not None and not pixmap.isNull()) else None
        self.update()

    def set_placeholder_kind(self, kind: str) -> None:
        self._placeholder_kind = kind
        self.update()

    def set_match_badge(self, text: str = "", align: str = "right") -> None:
        self._match_badge_text = text.strip()
        self._match_badge_align = "left" if align == "left" else "right"
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(self.rect())
        r = self._radius
        path = QPainterPath()
        path.moveTo(rect.left(), rect.bottom())
        path.lineTo(rect.left(), rect.top() + r)
        path.quadTo(rect.left(), rect.top(), rect.left() + r, rect.top())
        path.lineTo(rect.right() - r, rect.top())
        path.quadTo(rect.right(), rect.top(), rect.right(), rect.top() + r)
        path.lineTo(rect.right(), rect.bottom())
        path.closeSubpath()

        painter.setClipPath(path)
        painter.fillRect(rect, QColor(COLORS["bg_tertiary"]))

        if self._pixmap is not None:
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            sx = max(0, (scaled.width() - self.width()) // 2)
            sy = max(0, (scaled.height() - self.height()) // 2)
            painter.drawPixmap(
                self.rect(),
                scaled,
                QRect(sx, sy, self.width(), self.height()),
            )
        else:
            icon_pix = create_vector_pixmap(
                self._placeholder_kind,
                size=34,
                color=COLORS["text_muted"],
                stroke_width=1.5,
            )
            ix = (self.width() - icon_pix.width()) // 2
            iy = (self.height() - icon_pix.height()) // 2
            painter.drawPixmap(ix, iy, icon_pix)

        if self._match_badge_text:
            badge_font = ui_font(10, QFont.Weight.Bold)
            painter.setFont(badge_font)
            fm = QFontMetrics(badge_font)
            tw = fm.horizontalAdvance(self._match_badge_text)
            pw = tw + 14
            ph = 20
            margin = 7
            px = margin if self._match_badge_align == "left" else max(margin, self.width() - pw - margin)
            py = margin
            pill_rect = QRectF(px, py, pw, ph)
            painter.setPen(QPen(QColor(COLORS["accent_hover"]), 1.1))
            painter.setBrush(QBrush(QColor(17, 17, 26, 228)))
            painter.drawRoundedRect(pill_rect, 6.0, 6.0)
            painter.setPen(QColor("#f5f3ff"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self._match_badge_text)

        painter.end()


class PersonCard(QFrame):
    """Astra 6.3 Person card (196x248, 16:13 rounded-top thumbnail, hover Rename, drag-to-merge)."""

    clicked = pyqtSignal(str, str)  # folder_name, folder_path
    rename_requested = pyqtSignal(str, str)  # folder_name, folder_path
    merge_requested = pyqtSignal(str, str, str, str)  # src_name, src_path, tgt_name, tgt_path

    CARD_WIDTH = 196
    CARD_HEIGHT = 248
    THUMB_WIDTH = 194
    THUMB_HEIGHT = 158  # ~16:13 aspect ratio inside 1px border

    def __init__(
        self,
        folder_name: str,
        folder_path: str,
        image_count: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.folder_name = folder_name
        self.folder_path = folder_path
        self.image_count = int(image_count)
        self.display_name = format_person_display_name(folder_name)
        self._is_group = folder_name == "all_group_photos"
        self._drag_start_pos: QPoint | None = None
        self._drag_started = False

        self.setFixedSize(self.CARD_WIDTH, self.CARD_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAcceptDrops(not self._is_group)
        self.setProperty("mergeTarget", "false")
        self.setProperty("mergeSuggest", "none")

        self._init_ui()
        self.load_thumbnail()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)

        # Top 16:13 rounded-top image canvas
        placeholder_kind = "group" if self._is_group else "person"
        self.thumb_canvas = RoundedTopImageCanvas(radius=11.0, placeholder_kind=placeholder_kind)
        self.thumb_canvas.setFixedSize(self.THUMB_WIDTH, self.THUMB_HEIGHT)
        layout.addWidget(self.thumb_canvas)

        # Bottom metadata area (88px remaining -> spacious, zero vertical clipping)
        footer = QWidget()
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(12, 10, 12, 12)
        footer_layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.name_label = QLabel()
        self.name_label.setFont(ui_font(14, QFont.Weight.DemiBold))
        self.name_label.setToolTip(self.display_name)
        fm = QFontMetrics(self.name_label.font())
        max_name_w = 118 if not self._is_group else 168
        self.name_label.setText(fm.elidedText(self.display_name, Qt.TextElideMode.ElideRight, max_name_w))
        top_row.addWidget(self.name_label, stretch=1)

        self.rename_btn = QPushButton("Rename")
        self.rename_btn.setObjectName("CardRenameButton")
        self.rename_btn.setFixedHeight(22)
        self.rename_btn.setVisible(False)
        self.rename_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rename_btn.clicked.connect(self._on_rename_clicked)
        top_row.addWidget(self.rename_btn)

        footer_layout.addLayout(top_row)

        bottom_row = QHBoxLayout()
        bottom_row.setContentsMargins(0, 0, 0, 0)
        bottom_row.setSpacing(6)

        noun = "photo" if self.image_count == 1 else "photos"
        self.count_label = QLabel(f"{self.image_count} {noun}")
        self.count_label.setFont(ui_font(12))
        self.count_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        bottom_row.addWidget(self.count_label)
        bottom_row.addStretch()

        if self._is_group:
            tag = QLabel("Group")
            tag.setObjectName("SourceBadge")
            bottom_row.addWidget(tag)
        elif self.image_count == 1:
            tag = QLabel("Single")
            tag.setObjectName("SourceBadge")
            bottom_row.addWidget(tag)

        self.merge_badge = QLabel("Drop to merge")
        self.merge_badge.setObjectName("MergeDropBadge")
        self.merge_badge.setVisible(False)
        bottom_row.addWidget(self.merge_badge)

        footer_layout.addLayout(bottom_row)
        layout.addWidget(footer, stretch=1)

    def _on_rename_clicked(self) -> None:
        self.rename_requested.emit(self.folder_name, self.folder_path)

    def load_thumbnail(self) -> None:
        if not self.folder_path or not os.path.isdir(self.folder_path):
            return

        rep_candidates = [
            os.path.join(self.folder_path, f"{self.folder_name}_representative_face.jpg"),
            os.path.join(self.folder_path, f"{self.folder_name}_representative_face.png"),
        ]
        for rep_path in rep_candidates:
            if os.path.exists(rep_path):
                qimg = load_qimage(
                    rep_path,
                    target_size=(self.THUMB_WIDTH, self.THUMB_HEIGHT),
                    crop_to_fill=True,
                )
                if not qimg.isNull():
                    self.thumb_canvas.set_pixmap(QPixmap.fromImage(qimg))
                    return

        # Fallback: first valid image in folder via background worker
        try:
            entries = sorted(os.listdir(self.folder_path))
        except OSError:
            return

        for fname in entries:
            if "_representative_face" in fname:
                continue
            if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                img_path = os.path.join(self.folder_path, fname)
                worker = ThumbnailWorker(
                    img_path,
                    target_size=(self.THUMB_WIDTH, self.THUMB_HEIGHT),
                    crop_square=False,
                    crop_to_fill=True,
                )
                worker.signals.result.connect(self._on_async_thumb_ready)
                QThreadPool.globalInstance().start(worker)
                return

    def _on_async_thumb_ready(self, _path: str, qimg: QImage) -> None:
        if not qimg.isNull():
            self.thumb_canvas.set_pixmap(QPixmap.fromImage(qimg))

    def _set_merge_target(self, active: bool) -> None:
        self.setProperty("mergeTarget", "true" if active else "false")
        self.merge_badge.setVisible(active)
        self.style().unpolish(self)
        self.style().polish(self)

    def _parse_merge_payload(self, mime_data) -> tuple[str, str] | None:
        if self._is_group or not mime_data or not mime_data.hasFormat(PERSON_MERGE_MIME):
            return None
        try:
            raw = bytes(mime_data.data(PERSON_MERGE_MIME)).decode("utf-8")
            payload = json.loads(raw)
            src_name = str(payload.get("folder_name", ""))
            src_path = str(payload.get("folder_path", ""))
            if not src_name or not src_path or src_name == "all_group_photos":
                return None
            if os.path.normpath(src_path) == os.path.normpath(self.folder_path):
                return None
            return src_name, src_path
        except Exception:
            return None

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        if not self._is_group:
            self.rename_btn.setVisible(True)

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        self.rename_btn.setVisible(False)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start_pos = event.position().toPoint()
            self._drag_started = False

    def mouseMoveEvent(self, event) -> None:
        if self._is_group or self._drag_start_pos is None:
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        dist = (event.position().toPoint() - self._drag_start_pos).manhattanLength()
        if dist < QApplication.startDragDistance():
            return

        self._drag_started = True
        payload = json.dumps(
            {
                "folder_name": self.folder_name,
                "folder_path": self.folder_path,
                "display_name": self.display_name,
            }
        ).encode("utf-8")
        mime = QMimeData()
        mime.setData(PERSON_MERGE_MIME, QByteArray(payload))

        drag = QDrag(self)
        drag.setMimeData(mime)

        preview = self.grab().scaled(
            132,
            166,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        ghost = QPixmap(preview.size())
        ghost.fill(Qt.GlobalColor.transparent)
        p = QPainter(ghost)
        p.setOpacity(0.86)
        p.drawPixmap(0, 0, preview)
        p.end()
        drag.setPixmap(ghost)
        drag.setHotSpot(QPoint(ghost.width() // 2, ghost.height() // 2))

        drag.exec(Qt.DropAction.MoveAction)
        self._drag_start_pos = None
        self._drag_started = False

    def mouseReleaseEvent(self, event) -> None:
        was_drag = self._drag_started
        self._drag_start_pos = None
        self._drag_started = False
        if event.button() == Qt.MouseButton.LeftButton and not was_drag:
            self.clicked.emit(self.folder_name, self.folder_path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._parse_merge_payload(event.mimeData()):
            self._set_merge_target(True)
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
        else:
            # Propagate external folder/file drags upward to SortMomentsApp
            event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if self._parse_merge_payload(event.mimeData()):
            self._set_merge_target(True)
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self._set_merge_target(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_merge_target(False)
        parsed = self._parse_merge_payload(event.mimeData())
        if parsed:
            src_name, src_path = parsed
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()
            self.merge_requested.emit(src_name, src_path, self.folder_name, self.folder_path)
        else:
            event.ignore()

    def set_merge_suggestion_hint(self, similarity_pct: float | None, direction: str | None) -> None:
        """Apply static directional match badge & inward border when paired for suggested merge."""
        if similarity_pct is None or direction not in ("left", "right"):
            self.setProperty("mergeSuggest", "none")
            self.thumb_canvas.set_match_badge("")
        else:
            pct_int = int(round(similarity_pct))
            self.setProperty("mergeSuggest", direction)
            if direction == "right":
                self.thumb_canvas.set_match_badge(f"{pct_int}% match \u2192", align="right")
            else:
                self.thumb_canvas.set_match_badge(f"\u2190 {pct_int}% match", align="left")
        self.style().unpolish(self)
        self.style().polish(self)


class MergeSuggestionPairWidget(QFrame):
    """Groups two >80% matching PersonCards closer together with static inward directional cues."""

    merge_clicked = pyqtSignal(str, str, str, str, float, object)  # src_name, src_path, tgt_name, tgt_path, pct, self
    dismiss_clicked = pyqtSignal(str, str)  # left_name, right_name

    def __init__(
        self,
        left_card: PersonCard,
        right_card: PersonCard,
        similarity_pct: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.left_card = left_card
        self.right_card = right_card
        self.similarity_pct = float(similarity_pct)
        self._animating = False
        self._merge_anim_group: QParallelAnimationGroup | None = None

        self.setObjectName("MergePairContainer")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedSize(432, 304)

        self.left_card.set_merge_suggestion_hint(self.similarity_pct, "right")
        self.right_card.set_merge_suggestion_hint(self.similarity_pct, "left")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(8)

        # Paired cards pulled close together across a static inward-arrow seam
        cards_row = QHBoxLayout()
        cards_row.setContentsMargins(0, 0, 0, 0)
        cards_row.setSpacing(4)
        cards_row.addWidget(self.left_card)

        seam = QVBoxLayout()
        seam.setContentsMargins(0, 0, 0, 0)
        seam.setSpacing(6)
        seam.addStretch()
        arr_r = QLabel()
        arr_r.setAlignment(Qt.AlignmentFlag.AlignCenter)
        arr_r.setPixmap(create_vector_pixmap("arrow_right", size=14, color=COLORS["accent_hover"], stroke_width=2.0))
        seam.addWidget(arr_r)
        arr_l = QLabel()
        arr_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
        arr_l.setPixmap(create_vector_pixmap("arrow_left", size=14, color=COLORS["accent_hover"], stroke_width=2.0))
        seam.addWidget(arr_l)
        seam.addStretch()
        cards_row.addLayout(seam)

        cards_row.addWidget(self.right_card)
        outer.addLayout(cards_row)

        # Compact suggestion footer: similarity badge + Merge button + dismiss button
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 0, 4, 0)
        bar.setSpacing(8)

        self.match_label = QLabel(f"{int(round(self.similarity_pct))}% match suggested")
        self.match_label.setObjectName("PairMatchLabel")
        bar.addWidget(self.match_label)
        bar.addStretch()

        self.dismiss_btn = QPushButton("×")
        self.dismiss_btn.setObjectName("PairDismissButton")
        self.dismiss_btn.setToolTip("Dismiss merge suggestion")
        self.dismiss_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss_btn.setFixedSize(28, 28)
        self.dismiss_btn.clicked.connect(
            lambda: self.dismiss_clicked.emit(self.left_card.folder_name, self.right_card.folder_name)
        )
        bar.addWidget(self.dismiss_btn)

        self.merge_btn = QPushButton("Merge")
        self.merge_btn.setObjectName("PairMergeButton")
        self.merge_btn.setIcon(create_vector_icon("merge", 13, "#ffffff", 1.8))
        self.merge_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.merge_btn.setFixedHeight(28)
        self.merge_btn.clicked.connect(self._on_merge_clicked)
        bar.addWidget(self.merge_btn)

        outer.addLayout(bar)

    def _on_merge_clicked(self) -> None:
        if self._animating:
            return
        self.merge_clicked.emit(
            self.right_card.folder_name,
            self.right_card.folder_path,
            self.left_card.folder_name,
            self.left_card.folder_path,
            self.similarity_pct,
            self,
        )

    def play_merge_slide(self, on_finished) -> None:
        """Pull left and right tiles cleanly together on Merge click before completing."""
        if self._animating:
            return
        self._animating = True
        self.merge_btn.setEnabled(False)
        self.dismiss_btn.setEnabled(False)

        left_start = self.left_card.pos()
        right_start = self.right_card.pos()
        anim_left = QPropertyAnimation(self.left_card, b"pos", self)
        anim_left.setDuration(190)
        anim_left.setStartValue(left_start)
        anim_left.setEndValue(QPoint(left_start.x() + 14, left_start.y()))
        anim_left.setEasingCurve(QEasingCurve.Type.OutCubic)

        anim_right = QPropertyAnimation(self.right_card, b"pos", self)
        anim_right.setDuration(190)
        anim_right.setStartValue(right_start)
        anim_right.setEndValue(QPoint(right_start.x() - 14, right_start.y()))
        anim_right.setEasingCurve(QEasingCurve.Type.OutCubic)

        group = QParallelAnimationGroup(self)
        group.addAnimation(anim_left)
        group.addAnimation(anim_right)

        def _done() -> None:
            self._animating = False
            on_finished()

        group.finished.connect(_done)
        self._merge_anim_group = group
        group.start()


# ---------------------------------------------------------------------------
# FolderView & ImageThumbnail
# ---------------------------------------------------------------------------

class RoundedImageBox(QWidget):
    """Square rounded-corner painter canvas for FolderView thumbnails."""

    def __init__(
        self,
        radius: float = 8.0,
        format_badge: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._radius = radius
        self._format_badge = format_badge
        self._pixmap: QPixmap | None = None
        self._status_text = "Loading..."
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_qimage(self, qimage: QImage) -> None:
        if not qimage.isNull():
            self._pixmap = QPixmap.fromImage(qimage)
            self._status_text = ""
        else:
            self._pixmap = None
            self._status_text = "Unavailable"
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(self.rect())
        path = QPainterPath()
        path.addRoundedRect(rect, self._radius, self._radius)
        painter.setClipPath(path)
        painter.fillRect(rect, QColor(COLORS["bg_tertiary"]))

        if self._pixmap is not None:
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            sx = max(0, (scaled.width() - self.width()) // 2)
            sy = max(0, (scaled.height() - self.height()) // 2)
            painter.drawPixmap(
                self.rect(),
                scaled,
                QRect(sx, sy, self.width(), self.height()),
            )
        else:
            painter.setPen(QColor(COLORS["text_muted"]))
            painter.setFont(ui_font(11))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._status_text)

        if self._format_badge:
            badge_font = ui_font(10, QFont.Weight.Bold)
            painter.setFont(badge_font)
            fm = QFontMetrics(badge_font)
            tw = fm.horizontalAdvance(self._format_badge)
            badge_rect = QRectF(7.0, 7.0, float(tw) + 12.0, 18.0)
            painter.setPen(QPen(QColor(255, 255, 255, 55), 1.0))
            painter.setBrush(QBrush(QColor(9, 9, 11, 215)))
            painter.drawRoundedRect(badge_rect, 5.0, 5.0)
            painter.setPen(QColor("#f4f4f5"))
            painter.drawText(badge_rect, int(Qt.AlignmentFlag.AlignCenter), self._format_badge)

        painter.end()


class ImageThumbnail(QFrame):
    """Clickable multi-format thumbnail card inside FolderView."""

    clicked = pyqtSignal(str)

    def __init__(self, image_path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image_path = str(image_path)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(168, 168)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(0)

        ext = Path(self.image_path).suffix.lstrip(".").upper()
        badge = ext if (ext and ext not in ("JPG", "JPEG")) else ""
        self.canvas = RoundedImageBox(radius=7.0, format_badge=badge)
        layout.addWidget(self.canvas)

    def set_image(self, qimage: QImage) -> None:
        self.canvas.set_qimage(qimage)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.image_path)


class FolderView(QWidget):
    """Person folder detail view with breadcrumb header, inline rename, and Lightbox gallery."""

    back_clicked = pyqtSignal()
    folder_renamed = pyqtSignal(str, str)  # old_path, new_path

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.folder_path: str | None = None
        self.folder_name: str | None = None
        self.thread_pool = QThreadPool()
        self.thread_pool.setMaxThreadCount(4)
        self.active_thumbnails: dict[str, ImageThumbnail] = {}
        self.all_image_paths: list[str] = []
        self.loaded_count = 0
        self.batch_size = 50
        self.is_loading_batch = False
        self._load_generation = 0

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)

        # Breadcrumb & Rename Header Card
        header = QFrame()
        header.setObjectName("FolderHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        header_layout.setSpacing(12)

        back_btn = QPushButton("All People")
        back_btn.setProperty("variant", "ghost")
        back_btn.setIcon(create_vector_icon("arrow_left", 14, COLORS["text_secondary"]))
        back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        back_btn.clicked.connect(self.back_clicked.emit)
        header_layout.addWidget(back_btn)

        sep = QLabel("/")
        sep.setFont(ui_font(14))
        sep.setStyleSheet(f"color: {COLORS['text_muted']};")
        header_layout.addWidget(sep)

        self.folder_icon_label = QLabel()
        self.folder_icon_label.setFixedSize(22, 22)
        self.folder_icon_label.setPixmap(create_vector_pixmap("person", 20, COLORS["accent_hover"]))
        header_layout.addWidget(self.folder_icon_label)

        name_col = QVBoxLayout()
        name_col.setSpacing(2)

        self.name_input = QLineEdit()
        self.name_input.setObjectName("FolderTitleInput")
        self.name_input.setAcceptDrops(False)
        self.name_input.returnPressed.connect(self.rename_folder)
        name_col.addWidget(self.name_input)

        sub_row = QHBoxLayout()
        sub_row.setContentsMargins(10, 0, 0, 0)
        sub_row.setSpacing(10)

        self.image_count_label = QLabel("0 photos")
        self.image_count_label.setFont(ui_font(12))
        self.image_count_label.setStyleSheet(f"color: {COLORS['text_secondary']};")
        sub_row.addWidget(self.image_count_label)

        self.feedback_label = QLabel("")
        self.feedback_label.setFont(ui_font(12, QFont.Weight.DemiBold))
        self.feedback_label.setStyleSheet(f"color: {COLORS['success_hover']};")
        sub_row.addWidget(self.feedback_label)
        sub_row.addStretch()

        name_col.addLayout(sub_row)
        header_layout.addLayout(name_col, stretch=1)

        self.rename_btn = QPushButton("Rename")
        self.rename_btn.setProperty("variant", "secondary")
        self.rename_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rename_btn.clicked.connect(self.rename_folder)
        header_layout.addWidget(self.rename_btn)

        self.open_external_btn = QPushButton("Open in Explorer")
        self.open_external_btn.setProperty("variant", "secondary")
        self.open_external_btn.setIcon(create_vector_icon("external", 14, COLORS["text_secondary"]))
        self.open_external_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_external_btn.clicked.connect(self.open_in_explorer)
        header_layout.addWidget(self.open_external_btn)

        layout.addWidget(header)

        # Lazy-loaded thumbnail grid
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.grid_widget = QWidget()
        self.grid_widget.setObjectName("FolderGridContainer")
        self.grid_widget.setStyleSheet("#FolderGridContainer { background: transparent; }")
        self.grid_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.grid_layout = FlowLayout(self.grid_widget, margin=0, spacing=14)

        self.scroll_area.setWidget(self.grid_widget)
        layout.addWidget(self.scroll_area, stretch=1)

        self.scroll_area.verticalScrollBar().valueChanged.connect(self.check_scroll_position)
        self.scroll_area.verticalScrollBar().rangeChanged.connect(self.check_scroll_range)

    def check_scroll_position(self, value: int) -> None:
        scrollbar = self.scroll_area.verticalScrollBar()
        if not self.is_loading_batch and value >= scrollbar.maximum() * 0.8:
            self.load_next_batch()

    def check_scroll_range(self, _min_val: int, max_val: int) -> None:
        if not self.is_loading_batch:
            current_val = self.scroll_area.verticalScrollBar().value()
            if max_val <= 0 or current_val >= max_val * 0.8:
                self.load_next_batch()

    def clear_content(self) -> None:
        self._load_generation += 1
        self.active_thumbnails.clear()
        self.all_image_paths = []
        self.loaded_count = 0

        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self.grid_widget.update()

    def load_folder(self, folder_path: str, folder_name: str) -> None:
        self.clear_content()
        self.folder_path = folder_path
        self.folder_name = folder_name
        self.feedback_label.setText("")

        display_name = format_person_display_name(folder_name)
        is_group = folder_name == "all_group_photos"
        self.folder_icon_label.setPixmap(
            create_vector_pixmap("group" if is_group else "person", 20, COLORS["accent_hover"])
        )
        self.name_input.setText(display_name)
        self.name_input.setReadOnly(is_group)
        self.rename_btn.setEnabled(not is_group)

        try:
            for fname in sorted(os.listdir(folder_path), key=str.lower):
                full = os.path.join(folder_path, fname)
                if not os.path.isfile(full):
                    continue
                if "_representative_face" in fname:
                    continue
                if Path(fname).suffix.lower() in IMAGE_EXTENSIONS:
                    self.all_image_paths.append(full)
        except OSError:
            pass

        noun = "photo" if len(self.all_image_paths) == 1 else "photos"
        self.image_count_label.setText(f"{len(self.all_image_paths)} {noun} • Click any photo to inspect")
        self.load_next_batch()

    def on_thumbnail_ready(self, generation: int, path: str, image: QImage) -> None:
        if generation != self._load_generation:
            return
        thumb = self.active_thumbnails.get(path)
        if thumb is not None:
            thumb.set_image(image)

    def load_next_batch(self) -> None:
        if self.loaded_count >= len(self.all_image_paths):
            return

        self.is_loading_batch = True
        gen = self._load_generation
        end_index = min(self.loaded_count + self.batch_size, len(self.all_image_paths))
        batch_paths = self.all_image_paths[self.loaded_count:end_index]

        for img_path in batch_paths:
            thumb = ImageThumbnail(img_path)
            thumb.clicked.connect(self.show_image)
            self.grid_layout.addWidget(thumb)
            self.active_thumbnails[img_path] = thumb

            worker = ThumbnailWorker(
                img_path,
                target_size=(168, 168),
                crop_square=True,
                generation=gen,
            )
            worker.signals.result_with_gen.connect(self.on_thumbnail_ready)
            self.thread_pool.start(worker)

        self.loaded_count = end_index
        self.is_loading_batch = False

        self.grid_layout.invalidate()
        self.grid_widget.adjustSize()
        self.grid_widget.updateGeometry()

        QTimer.singleShot(
            40,
            lambda g=gen: self._check_fill_after_batch(g),
        )

    def _check_fill_after_batch(self, generation: int) -> None:
        if generation == self._load_generation:
            self.check_scroll_range(0, self.scroll_area.verticalScrollBar().maximum())

    def show_image(self, image_path: str) -> None:
        if image_path in self.all_image_paths:
            idx = self.all_image_paths.index(image_path)
            viewer = ImageViewer(self.all_image_paths, current_index=idx, parent=self)
        else:
            viewer = ImageViewer(image_path, parent=self)
        viewer.exec()

    def rename_folder(self) -> None:
        if not self.folder_path or not self.folder_name or self.folder_name == "all_group_photos":
            return

        new_name = self.name_input.text().strip()
        if not new_name:
            return

        try:
            old_path = self.folder_path
            new_path, safe_name = rename_person_folder_on_disk(
                self.folder_path,
                self.folder_name,
                new_name,
            )
        except FileExistsError as exc:
            QMessageBox.warning(self, "Folder Exists", str(exc))
            return
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Name", str(exc))
            return
        except OSError as exc:
            QMessageBox.critical(self, "Rename Failed", f"Failed to rename folder:\n{exc}")
            return

        if new_path == old_path:
            return

        self.folder_path = new_path
        self.folder_name = safe_name
        # Update cached image paths so Lightbox opens valid paths after rename
        self.all_image_paths = [
            os.path.join(new_path, os.path.basename(p)) for p in self.all_image_paths
        ]
        self.folder_renamed.emit(old_path, new_path)
        self.feedback_label.setText(f"Renamed to '{safe_name}'")
        QTimer.singleShot(3000, lambda: self.feedback_label.setText(""))

    def open_in_explorer(self) -> None:
        if self.folder_path and os.path.exists(self.folder_path):
            try:
                open_path_in_system(self.folder_path)
            except Exception as exc:
                QMessageBox.warning(self, "Open Folder", f"Could not open folder:\n{exc}")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._update_layout)

    def _update_layout(self) -> None:
        if self.grid_layout.count() > 0:
            vw = self.scroll_area.viewport().width()
            if vw > 100:
                self.grid_layout.setGeometry(QRect(0, 0, vw, 0))
            self.grid_layout.invalidate()
            self.grid_widget.adjustSize()
            self.grid_widget.updateGeometry()


# ---------------------------------------------------------------------------
# SettingsView
# ---------------------------------------------------------------------------

DEFAULT_SETTINGS: dict[str, Any] = {
    "similarity_threshold": 0.50,
    "merge_suggestion_threshold": 80,
    "recursive": True,
    "min_group_faces": 3,
    "prefer_gpu": True,
    "confirm_before_merge": True,
    "model_name": "buffalo_l",
}


class SettingsView(QWidget):
    """Application settings panel for grouping threshold, recursive scan, groups, and GPU."""

    back_clicked = pyqtSignal()
    settings_changed = pyqtSignal(dict)
    model_switch_requested = pyqtSignal()

    def __init__(self, initial_settings: dict[str, Any] | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._suppress_emit = False
        self._model_name = "buffalo_l"
        self._init_ui()
        self.set_settings(initial_settings or DEFAULT_SETTINGS)

    def _init_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(16)

        # Header
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)

        title = QLabel("Settings")
        title.setFont(ui_font(22, QFont.Weight.Bold))
        title_col.addWidget(title)

        sub = QLabel("Tune face clustering sensitivity, folder scanning, and hardware acceleration")
        sub.setFont(ui_font(13))
        sub.setStyleSheet(f"color: {COLORS['text_secondary']};")
        title_col.addWidget(sub)
        header.addLayout(title_col, stretch=1)

        back_btn = QPushButton("Back to Library")
        back_btn.setProperty("variant", "secondary")
        back_btn.setIcon(create_vector_icon("arrow_left", 14, COLORS["text_secondary"]))
        back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        back_btn.clicked.connect(self.back_clicked.emit)
        header.addWidget(back_btn)

        outer.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content.setObjectName("SettingsContentContainer")
        content.setStyleSheet("#SettingsContentContainer { background: transparent; }")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(16)

        container = QWidget()
        container.setMaximumWidth(740)
        card_col = QVBoxLayout(container)
        card_col.setContentsMargins(0, 0, 0, 0)
        card_col.setSpacing(16)

        # Card 1: Face Grouping
        grouping_card = QFrame()
        grouping_card.setObjectName("SettingsCard")
        g_layout = QVBoxLayout(grouping_card)
        g_layout.setContentsMargins(20, 18, 20, 18)
        g_layout.setSpacing(16)

        g_title = QLabel("Face Clustering & Groups")
        g_title.setFont(ui_font(15, QFont.Weight.Bold))
        g_layout.addWidget(g_title)

        # Similarity slider row
        sim_header = QHBoxLayout()
        sim_lbl_col = QVBoxLayout()
        sim_lbl_col.setSpacing(2)
        sim_lbl = QLabel("Similarity Threshold")
        sim_lbl.setFont(ui_font(13, QFont.Weight.DemiBold))
        sim_desc = QLabel("Controls how strict face matching is (0.35 = looser, 0.75 = stricter; default 0.50)")
        sim_desc.setFont(ui_font(12))
        sim_desc.setStyleSheet(f"color: {COLORS['text_secondary']};")
        sim_lbl_col.addWidget(sim_lbl)
        sim_lbl_col.addWidget(sim_desc)
        sim_header.addLayout(sim_lbl_col, stretch=1)

        self.similarity_value_pill = QLabel("0.50")
        self.similarity_value_pill.setObjectName("SettingsValuePill")
        sim_header.addWidget(self.similarity_value_pill)
        g_layout.addLayout(sim_header)

        self.similarity_slider = QSlider(Qt.Orientation.Horizontal)
        self.similarity_slider.setRange(35, 75)
        self.similarity_slider.setSingleStep(1)
        self.similarity_slider.setPageStep(5)
        self.similarity_slider.setValue(50)
        self.similarity_slider.setAcceptDrops(False)
        self.similarity_slider.valueChanged.connect(self._on_similarity_changed)
        g_layout.addWidget(self.similarity_slider)

        # Merge Suggestion Threshold slider row
        merge_header = QHBoxLayout()
        merge_lbl_col = QVBoxLayout()
        merge_lbl_col.setSpacing(2)
        merge_lbl = QLabel("Merge Suggestion Threshold")
        merge_lbl.setFont(ui_font(13, QFont.Weight.DemiBold))
        merge_desc = QLabel(
            "Minimum representative similarity % to suggest merging look-alike folders (50% = more, 98% = strictest; default 80%)"
        )
        merge_desc.setFont(ui_font(12))
        merge_desc.setStyleSheet(f"color: {COLORS['text_secondary']};")
        merge_lbl_col.addWidget(merge_lbl)
        merge_lbl_col.addWidget(merge_desc)
        merge_header.addLayout(merge_lbl_col, stretch=1)

        self.merge_threshold_value_pill = QLabel("80%")
        self.merge_threshold_value_pill.setObjectName("SettingsValuePill")
        merge_header.addWidget(self.merge_threshold_value_pill)
        g_layout.addLayout(merge_header)

        self.merge_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.merge_threshold_slider.setRange(50, 98)
        self.merge_threshold_slider.setSingleStep(1)
        self.merge_threshold_slider.setPageStep(5)
        self.merge_threshold_slider.setValue(80)
        self.merge_threshold_slider.setAcceptDrops(False)
        self.merge_threshold_slider.valueChanged.connect(self._on_merge_threshold_changed)
        g_layout.addWidget(self.merge_threshold_slider)

        # Group min faces row
        grp_row = QHBoxLayout()
        grp_lbl_col = QVBoxLayout()
        grp_lbl_col.setSpacing(2)
        grp_lbl = QLabel("Group Photos Minimum Faces")
        grp_lbl.setFont(ui_font(13, QFont.Weight.DemiBold))
        grp_desc = QLabel("Photos with at least this many detected faces are copied to Group Photos")
        grp_desc.setFont(ui_font(12))
        grp_desc.setStyleSheet(f"color: {COLORS['text_secondary']};")
        grp_lbl_col.addWidget(grp_lbl)
        grp_lbl_col.addWidget(grp_desc)
        grp_row.addLayout(grp_lbl_col, stretch=1)

        self.min_group_spin = QSpinBox()
        self.min_group_spin.setAcceptDrops(False)
        if self.min_group_spin.lineEdit() is not None:
            self.min_group_spin.lineEdit().setAcceptDrops(False)
        self.min_group_spin.setRange(2, 20)
        self.min_group_spin.setValue(3)
        self.min_group_spin.valueChanged.connect(self._emit_settings)
        grp_row.addWidget(self.min_group_spin)
        g_layout.addLayout(grp_row)

        self.confirm_merge_checkbox = ToggleSwitch("Confirm before merging person folders")
        self.confirm_merge_checkbox.setFont(ui_font(13, QFont.Weight.Medium))
        self.confirm_merge_checkbox.setChecked(True)
        self.confirm_merge_checkbox.toggled.connect(self._emit_settings)
        g_layout.addWidget(self.confirm_merge_checkbox)

        merge_note = QLabel("Shows a confirmation prompt when dragging one person card onto another.")
        merge_note.setFont(ui_font(12))
        merge_note.setStyleSheet(f"color: {COLORS['text_secondary']}; padding-left: 48px;")
        g_layout.addWidget(merge_note)

        card_col.addWidget(grouping_card)

        # Card 2: Scanning & Hardware
        perf_card = QFrame()
        perf_card.setObjectName("SettingsCard")
        p_layout = QVBoxLayout(perf_card)
        p_layout.setContentsMargins(20, 18, 20, 18)
        p_layout.setSpacing(14)

        p_title = QLabel("Scanning & Hardware")
        p_title.setFont(ui_font(15, QFont.Weight.Bold))
        p_layout.addWidget(p_title)

        self.recursive_checkbox = ToggleSwitch("Include Subfolders (scan nested directories recursively)")
        self.recursive_checkbox.setFont(ui_font(13, QFont.Weight.Medium))
        self.recursive_checkbox.setChecked(True)
        self.recursive_checkbox.toggled.connect(self._emit_settings)
        p_layout.addWidget(self.recursive_checkbox)

        rec_note = QLabel("Automatically discovers photos inside albums and nested day folders.")
        rec_note.setFont(ui_font(12))
        rec_note.setStyleSheet(f"color: {COLORS['text_secondary']}; padding-left: 48px;")
        p_layout.addWidget(rec_note)

        self.prefer_gpu_checkbox = ToggleSwitch("Prefer GPU Acceleration (DirectML / CUDA / CoreML)")
        self.prefer_gpu_checkbox.setFont(ui_font(13, QFont.Weight.Medium))
        self.prefer_gpu_checkbox.setChecked(True)
        self.prefer_gpu_checkbox.toggled.connect(self._emit_settings)
        p_layout.addWidget(self.prefer_gpu_checkbox)

        gpu_note = QLabel("Disable only if you experience GPU driver issues and want to force CPU execution.")
        gpu_note.setFont(ui_font(12))
        gpu_note.setStyleSheet(f"color: {COLORS['text_secondary']}; padding-left: 48px;")
        p_layout.addWidget(gpu_note)

        # AI Face Model row
        model_row = QHBoxLayout()
        model_lbl_col = QVBoxLayout()
        model_lbl_col.setSpacing(2)
        model_lbl = QLabel("AI Face Recognition Backend")
        model_lbl.setFont(ui_font(13, QFont.Weight.DemiBold))
        model_desc = QLabel(
            "buffalo_l (ResNet50, bundled offline) or antelopev2 (ResNet100 accuracy, ~236 MB download)"
        )
        model_desc.setFont(ui_font(12))
        model_desc.setStyleSheet(f"color: {COLORS['text_secondary']};")
        model_desc.setWordWrap(True)
        model_lbl_col.addWidget(model_lbl)
        model_lbl_col.addWidget(model_desc)
        model_row.addLayout(model_lbl_col, stretch=1)

        self.model_value_pill = QLabel("buffalo_l")
        self.model_value_pill.setObjectName("SettingsValuePill")
        self.model_value_pill.setAcceptDrops(False)
        model_row.addWidget(self.model_value_pill)

        self.model_switch_btn = QPushButton("Switch / Download...")
        self.model_switch_btn.setProperty("variant", "secondary")
        self.model_switch_btn.setAcceptDrops(False)
        self.model_switch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_switch_btn.clicked.connect(self.model_switch_requested.emit)
        model_row.addWidget(self.model_switch_btn)
        p_layout.addLayout(model_row)

        card_col.addWidget(perf_card)

        # Reset action bar
        footer = QHBoxLayout()
        self.reset_btn = QPushButton("Reset to Defaults")
        self.reset_btn.setProperty("variant", "secondary")
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.clicked.connect(self.reset_to_defaults)
        footer.addWidget(self.reset_btn)
        footer.addStretch()
        card_col.addLayout(footer)

        content_layout.addWidget(container)
        content_layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)

    def _on_similarity_changed(self, raw_val: int) -> None:
        self.similarity_value_pill.setText(f"{raw_val / 100.0:.2f}")
        self._emit_settings()

    def _on_merge_threshold_changed(self, raw_val: int) -> None:
        self.merge_threshold_value_pill.setText(f"{int(raw_val)}%")
        self._emit_settings()

    def _emit_settings(self) -> None:
        if not self._suppress_emit:
            self.settings_changed.emit(self.get_settings())

    def get_settings(self) -> dict[str, Any]:
        return {
            "similarity_threshold": round(self.similarity_slider.value() / 100.0, 2),
            "merge_suggestion_threshold": int(self.merge_threshold_slider.value()),
            "recursive": bool(self.recursive_checkbox.isChecked()),
            "min_group_faces": int(self.min_group_spin.value()),
            "prefer_gpu": bool(self.prefer_gpu_checkbox.isChecked()),
            "confirm_before_merge": bool(self.confirm_merge_checkbox.isChecked()),
            "model_name": str(self._model_name or "buffalo_l"),
        }

    def set_settings(self, settings: dict[str, Any]) -> None:
        self._suppress_emit = True
        try:
            sim = float(settings.get("similarity_threshold", 0.50))
            slider_val = max(35, min(75, int(round(sim * 100))))
            self.similarity_slider.setValue(slider_val)
            self.similarity_value_pill.setText(f"{slider_val / 100.0:.2f}")
            merge_thresh = max(50, min(98, int(round(float(settings.get("merge_suggestion_threshold", 80))))))
            self.merge_threshold_slider.setValue(merge_thresh)
            self.merge_threshold_value_pill.setText(f"{merge_thresh}%")
            self.recursive_checkbox.setChecked(bool(settings.get("recursive", True)))
            self.min_group_spin.setValue(max(2, min(20, int(settings.get("min_group_faces", 3)))))
            self.prefer_gpu_checkbox.setChecked(bool(settings.get("prefer_gpu", True)))
            self.confirm_merge_checkbox.setChecked(bool(settings.get("confirm_before_merge", True)))
            model_name = str(settings.get("model_name") or "buffalo_l")
            self._model_name = model_name
            self.model_value_pill.setText(model_name)
        finally:
            self._suppress_emit = False

    def reset_to_defaults(self) -> None:
        self.set_settings(DEFAULT_SETTINGS)
        self.settings_changed.emit(self.get_settings())
