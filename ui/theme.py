"""
Sort Moments UI theme tokens, scoped QSS stylesheet, resource resolution,
and custom QPainter vector iconography (Quiet Darkroom Proofing Table).
"""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PyQt6.QtWidgets import QCheckBox, QStyle, QStyleOptionButton

COLORS = {
    # Neutral darkroom graphite surfaces (zero indigo cast)
    "bg_primary": "#0b0b0d",
    "bg_canvas": "#0b0b0d",
    "bg_secondary": "#101013",
    "bg_sidebar": "#101013",
    "bg_topbar": "#101013",
    "bg_card": "#16161a",
    "bg_pair": "#131317",
    "bg_tertiary": "#1f1f25",
    "bg_hover": "#1f1f25",
    "bg_elevated": "#282830",
    "bg_log": "#08080a",
    # High-legibility inks (>= 4.5:1 WCAG AA on all card/control surfaces)
    "text_primary": "#f3f4f6",
    "text_secondary": "#b0b3bd",
    "text_muted": "#8f939f",
    "text_on_accent": "#ffffff",
    # Optical steel-blue accent (grounded in logo.svg)
    "accent": "#1e6b8c",
    "accent_hover": "#247ea3",
    "accent_deep": "#16536e",
    "accent_ink": "#6ebce0",
    "accent_soft": "rgba(30, 107, 140, 0.16)",
    "accent_soft_strong": "rgba(30, 107, 140, 0.26)",
    "accent_border": "rgba(110, 188, 224, 0.42)",
    "accent_border_subtle": "rgba(110, 188, 224, 0.28)",
    "border_focus": "#4ba3cc",
    # Semantic statuses
    "success": "#05825f",
    "success_fill": "#047857",
    "success_hover": "#34d399",
    "success_soft": "rgba(16, 185, 129, 0.14)",
    "success_border": "rgba(52, 211, 153, 0.34)",
    "warning": "#f59e0b",
    "warning_text": "#fbbf24",
    "warning_soft": "rgba(245, 158, 11, 0.08)",
    "warning_border": "rgba(245, 158, 11, 0.24)",
    "danger": "#dc2626",
    "danger_fill": "#b91c1c",
    "danger_text": "#fca5a5",
    "danger_soft": "rgba(220, 38, 38, 0.12)",
    "danger_border": "rgba(248, 113, 113, 0.35)",
    # Hairlines, overlays & scrollbars
    "border": "rgba(255, 255, 255, 0.08)",
    "border_subtle": "rgba(255, 255, 255, 0.06)",
    "border_light": "rgba(255, 255, 255, 0.14)",
    "border_hover": "rgba(255, 255, 255, 0.22)",
    "pill_neutral_bg": "rgba(255, 255, 255, 0.06)",
    "hover_tint": "rgba(255, 255, 255, 0.03)",
    "scrollbar": "rgba(255, 255, 255, 0.15)",
    "scrollbar_hover": "rgba(255, 255, 255, 0.26)",
    "overlay_scrim": "rgba(11, 11, 13, 0.86)",
    "lightbox_btn_bg": "rgba(22, 22, 26, 0.86)",
    "lightbox_btn_disabled_bg": "rgba(22, 22, 26, 0.38)",
}


def resource_path(relative_path: str) -> Path:
    """Resolve bundled or source-relative assets across dev and PyInstaller builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / relative_path
        if candidate.exists():
            return candidate
    base_path = Path(__file__).resolve().parent.parent
    return base_path / relative_path


def ui_font(pixel_size: int = 13, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return a clean desktop UI font configured in pixel units."""
    font = QFont("Segoe UI")
    font.setPixelSize(pixel_size)
    font.setWeight(weight)
    return font


def mono_font(pixel_size: int = 12) -> QFont:
    """Return a crisp monospace font for logs and diagnostics."""
    family = "Cascadia Mono" if sys.platform == "win32" else ("Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono")
    font = QFont(family)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(pixel_size)
    return font


def build_stylesheet() -> str:
    """Build strictly scoped QSS (no un-scoped QFrame rules)."""
    c = COLORS
    return f"""
QMainWindow, QDialog {{
    background-color: {c['bg_canvas']};
    color: {c['text_primary']};
}}

QWidget {{
    font-family: 'Segoe UI', 'SF Pro Display', -apple-system, sans-serif;
    color: {c['text_primary']};
}}

QLabel {{
    background: transparent;
    border: none;
    color: {c['text_primary']};
}}

/* Workspace chrome */
#Sidebar {{
    background-color: {c['bg_sidebar']};
    border-right: 1px solid {c['border']};
}}

#TopBar {{
    background-color: {c['bg_topbar']};
    border-bottom: 1px solid {c['border']};
}}

#RootWorkspace, #ContentColumn, #MainWorkspace {{
    background-color: {c['bg_canvas']};
}}

/* Brand & Version Pill */
#VersionPill {{
    background-color: {c['accent_soft']};
    color: {c['accent_ink']};
    border: 1px solid {c['accent_border_subtle']};
    border-radius: 6px;
    padding: 2px 6px;
    font-size: 11px;
    font-weight: 700;
}}

#SidebarSectionLabel {{
    color: {c['text_muted']};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.7px;
    padding: 4px 10px;
}}

/* Sidebar navigation buttons */
QPushButton[navItem="true"] {{
    background-color: transparent;
    color: {c['text_secondary']};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 8px 10px;
    text-align: left;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton[navItem="true"]:hover {{
    background-color: {c['bg_hover']};
    color: {c['text_primary']};
}}

QPushButton[navItem="true"][active="true"] {{
    background-color: {c['accent_soft']};
    color: {c['text_primary']};
    border: 1px solid {c['accent_border_subtle']};
    font-weight: 600;
}}

#NavCountBadge {{
    background-color: {c['pill_neutral_bg']};
    color: {c['text_secondary']};
    border-radius: 8px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}}

#NavCountBadge[active="true"] {{
    background-color: {c['accent_soft_strong']};
    color: {c['accent_ink']};
}}

/* Bottom hardware status pill */
#HardwareStatusPill {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 10px;
}}

QPushButton#ModelBadge {{
    background-color: {c['bg_tertiary']};
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
    min-height: 20px;
}}

QPushButton#ModelBadge:hover {{
    background-color: {c['accent_soft_strong']};
    color: {c['text_primary']};
    border-color: {c['accent_ink']};
}}

QPushButton#ModelBadge[pulse="true"] {{
    background-color: {c['accent_soft_strong']};
    color: {c['text_on_accent']};
    border: 1px solid {c['accent_ink']};
}}

/* Top Bar Source Folder Pill & Inputs */
#SourceFolderPill {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 8px;
}}

#SourceSummaryText {{
    color: {c['text_secondary']};
    font-size: 12px;
    font-weight: 500;
    padding: 0 4px;
}}

#SourceBadge {{
    background-color: {c['bg_tertiary']};
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 500;
}}

#SearchInput {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 8px;
    padding: 6px 12px;
    color: {c['text_primary']};
    font-size: 13px;
    selection-background-color: {c['accent']};
}}

#SearchInput:focus {{
    border-color: {c['border_focus']};
    background-color: {c['bg_tertiary']};
}}

QLineEdit {{
    background-color: {c['bg_tertiary']};
    border: 1px solid {c['border_light']};
    border-radius: 8px;
    padding: 7px 12px;
    color: {c['text_primary']};
    font-size: 13px;
    selection-background-color: {c['accent']};
}}

QLineEdit:focus {{
    border-color: {c['border_focus']};
}}

/* Buttons */
QPushButton[variant="primary"] {{
    background-color: {c['accent']};
    color: {c['text_on_accent']};
    border: 1px solid {c['accent_border']};
    border-radius: 8px;
    padding: 7px 15px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton[variant="primary"]:hover {{
    background-color: {c['accent_hover']};
}}
QPushButton[variant="primary"]:disabled {{
    background-color: {c['bg_tertiary']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

QPushButton[variant="success"] {{
    background-color: {c['success_fill']};
    color: {c['text_on_accent']};
    border: 1px solid {c['success_border']};
    border-radius: 8px;
    padding: 7px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton[variant="success"]:hover {{
    background-color: {c['success']};
}}
QPushButton[variant="success"]:disabled {{
    background-color: {c['bg_tertiary']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

QPushButton[variant="danger"] {{
    background-color: {c['danger_fill']};
    color: {c['text_on_accent']};
    border: 1px solid {c['danger_border']};
    border-radius: 8px;
    padding: 7px 16px;
    font-size: 13px;
    font-weight: 600;
}}
QPushButton[variant="danger"]:hover {{
    background-color: {c['danger']};
}}
QPushButton[variant="danger"]:disabled {{
    background-color: {c['bg_tertiary']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

QPushButton[variant="secondary"] {{
    background-color: {c['bg_card']};
    color: {c['text_primary']};
    border: 1px solid {c['border_light']};
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton[variant="secondary"]:hover {{
    background-color: {c['bg_elevated']};
    border-color: {c['border_hover']};
}}
QPushButton[variant="secondary"]:disabled {{
    background-color: {c['bg_secondary']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

QPushButton[variant="compact"] {{
    background-color: {c['bg_tertiary']};
    color: {c['text_primary']};
    border: 1px solid {c['border_light']};
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 12px;
    font-weight: 600;
}}
QPushButton[variant="compact"]:hover {{
    background-color: {c['bg_elevated']};
    border-color: {c['border_hover']};
}}
QPushButton[variant="compact"]:disabled {{
    background-color: {c['bg_secondary']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

QPushButton[variant="ghost"] {{
    background-color: transparent;
    color: {c['text_secondary']};
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 500;
}}
QPushButton[variant="ghost"]:hover {{
    background-color: {c['bg_elevated']};
    color: {c['text_primary']};
}}
QPushButton[variant="ghost"]:disabled {{
    color: {c['text_muted']};
}}

/* Cards & Workspace Containers */
#KpiCard {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}

#ProgressStrip {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}

#ProgressStrip[state="error"] {{
    background-color: {c['danger_soft']};
    border: 1px solid {c['danger_border']};
}}

#StepPill {{
    background-color: {c['accent_soft']};
    color: {c['accent_ink']};
    border: 1px solid {c['accent_border_subtle']};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 700;
}}

#StepPill[state="error"] {{
    background-color: {c['danger_soft']};
    color: {c['danger_text']};
    border-color: {c['danger_border']};
}}

#StepPill[state="done"] {{
    background-color: {c['success_soft']};
    color: {c['success_hover']};
    border-color: {c['success_border']};
}}

#WorkspaceProgressBar {{
    background-color: {c['bg_tertiary']};
    border: none;
    border-radius: 4px;
    max-height: 6px;
    min-height: 6px;
}}

#WorkspaceProgressBar::chunk {{
    background-color: {c['accent']};
    border-radius: 4px;
}}

#SectionDivider {{
    background-color: {c['border_subtle']};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}

/* Person & Thumbnail Cards */
PersonCard {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}

PersonCard:hover {{
    background-color: {c['bg_hover']};
    border-color: {c['accent_border']};
}}

PersonCard[mergeTarget="true"] {{
    background-color: {c['accent_soft']};
    border: 2px solid {c['accent_ink']};
}}

#MergeDropBadge {{
    background-color: {c['accent']};
    color: {c['text_on_accent']};
    border: 1px solid {c['accent_ink']};
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 700;
}}

#MergePairContainer {{
    background-color: {c['bg_pair']};
    border: 1px solid {c['border_light']};
    border-radius: 12px;
}}

PersonCard[mergeSuggest="right"], PersonCard[mergeSuggest="left"] {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
}}

PersonCard[mergeSuggest="right"]:hover, PersonCard[mergeSuggest="left"]:hover {{
    background-color: {c['bg_hover']};
    border-color: {c['accent_border']};
}}

#PairMatchLabel {{
    background-color: {c['accent_soft']};
    color: {c['accent_ink']};
    border: 1px solid {c['accent_border_subtle']};
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}}

#PairMergeButton {{
    background-color: {c['accent']};
    color: {c['text_on_accent']};
    border: 1px solid {c['accent_border']};
    border-radius: 6px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
}}

#PairMergeButton:hover {{
    background-color: {c['accent_hover']};
}}

#PairDismissButton {{
    background-color: {c['bg_card']};
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 4px;
}}

#PairDismissButton:hover {{
    background-color: {c['bg_elevated']};
    border-color: {c['border_light']};
    color: {c['text_primary']};
}}

#MergeCoverOption {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 10px;
}}

#MergeCoverOption:hover {{
    background-color: {c['bg_hover']};
    border-color: {c['border_light']};
}}

#MergeCoverOption[selected="true"] {{
    background-color: {c['accent_soft']};
    border: 1.5px solid {c['border_focus']};
}}

#CoverPill {{
    background-color: {c['pill_neutral_bg']};
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}

#CoverPill[status="active"] {{
    background-color: {c['success_soft']};
    color: {c['success_hover']};
    border-color: {c['success_border']};
}}

#CoverPill[status="selected"] {{
    background-color: {c['accent_soft']};
    color: {c['accent_ink']};
    border-color: {c['accent_border_subtle']};
}}

#CoverPill[status="download"] {{
    background-color: {c['accent_soft']};
    color: {c['accent_ink']};
    border-color: {c['accent_border_subtle']};
}}

#CardRenameButton {{
    background-color: {c['bg_elevated']};
    color: {c['text_primary']};
    border: 1px solid {c['border_light']};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}

#CardRenameButton:hover {{
    background-color: {c['accent']};
    border-color: {c['accent_border']};
    color: {c['text_on_accent']};
}}

ImageThumbnail {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 10px;
}}

ImageThumbnail:hover {{
    border-color: {c['border_focus']};
    background-color: {c['bg_hover']};
}}

/* Folder View Header */
#FolderHeader {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}

#FolderTitleInput {{
    background-color: transparent;
    border: 1px solid transparent;
    border-bottom: 1px solid {c['border_light']};
    border-radius: 6px;
    padding: 4px 10px;
    color: {c['text_primary']};
    font-size: 18px;
    font-weight: 700;
}}

#FolderTitleInput:hover {{
    background-color: {c['bg_tertiary']};
    border: 1px solid {c['border_light']};
    border-radius: 8px;
}}

#FolderTitleInput:focus {{
    background-color: {c['bg_tertiary']};
    border: 1px solid {c['border_focus']};
    border-radius: 8px;
}}

#FolderTitleInput[readOnly="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
}}

/* DropZone */
DropZone {{
    background-color: {c['bg_card']};
    border: 1.5px dashed {c['border_light']};
    border-radius: 16px;
}}

DropZone[dragActive="true"] {{
    background-color: {c['accent_soft']};
    border-color: {c['border_focus']};
}}

#DropZoneFormats {{
    color: {c['text_secondary']};
    font-size: 12px;
    font-weight: 500;
    letter-spacing: 0.4px;
}}

#AdminNotice {{
    color: {c['warning_text']};
    background-color: {c['warning_soft']};
    border: 1px solid {c['warning_border']};
    border-radius: 8px;
    padding: 6px 12px;
}}

/* Settings & Diagnostics Cards */
#SettingsCard, #DiagnosticsSummaryCard {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}

#SettingsValuePill {{
    background-color: {c['accent_soft']};
    color: {c['accent_ink']};
    border: 1px solid {c['accent_border_subtle']};
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 700;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {c['bg_tertiary']};
    border-radius: 4px;
}}

QSlider::sub-page:horizontal {{
    background: {c['accent']};
    border-radius: 4px;
}}

QSlider::handle:horizontal {{
    background: {c['text_on_accent']};
    border: 2px solid {c['accent']};
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSpinBox {{
    background-color: {c['bg_tertiary']};
    border: 1px solid {c['border_light']};
    border-radius: 8px;
    padding: 5px 26px 5px 10px;
    color: {c['text_primary']};
    font-size: 13px;
    font-weight: 600;
    min-width: 72px;
}}

QSpinBox:focus {{
    border-color: {c['border_focus']};
}}

QSpinBox::up-button, QSpinBox::down-button {{
    background-color: {c['bg_elevated']};
    border-left: 1px solid {c['border']};
    width: 20px;
}}

QSpinBox::up-button {{
    border-top-right-radius: 8px;
    border-bottom: 1px solid {c['border']};
}}

QSpinBox::down-button {{
    border-bottom-right-radius: 8px;
}}

QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
    background-color: {c['accent_soft_strong']};
}}

QSpinBox::up-arrow {{
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {c['text_secondary']};
}}

QSpinBox::down-arrow {{
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {c['text_secondary']};
}}

QCheckBox {{
    spacing: 10px;
    color: {c['text_primary']};
    font-size: 13px;
}}

/* Lightbox & Dialogs */
#LightboxTopBar {{
    background-color: {c['bg_topbar']};
    border-bottom: 1px solid {c['border']};
}}

#LightboxBottomBar {{
    background-color: {c['bg_topbar']};
    border-top: 1px solid {c['border']};
}}

#LightboxMetaPill {{
    background-color: {c['bg_tertiary']};
    color: {c['text_secondary']};
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}}

#LightboxNavButton {{
    background-color: {c['lightbox_btn_bg']};
    color: {c['text_primary']};
    border: 1px solid {c['border_light']};
    border-radius: 20px;
}}

#LightboxNavButton:hover {{
    background-color: {c['accent']};
    border-color: {c['accent_border']};
}}

#LightboxNavButton:disabled {{
    background-color: {c['lightbox_btn_disabled_bg']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

#DiagnosticsLogViewer {{
    background-color: {c['bg_log']};
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 10px;
    padding: 10px;
    selection-background-color: {c['accent']};
}}

/* Drag-and-drop overlay */
DragDropOverlay {{
    background-color: {c['overlay_scrim']};
    border: 2px dashed {c['border_focus']};
    border-radius: 12px;
}}

/* Scroll Areas & Bars */
QScrollArea {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background-color: transparent;
    width: 8px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background-color: {c['scrollbar']};
    border-radius: 4px;
    min-height: 36px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {c['scrollbar_hover']};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0;
    background: transparent;
}}

QScrollBar:horizontal {{
    background-color: transparent;
    height: 8px;
    margin: 2px;
}}

QScrollBar::handle:horizontal {{
    background-color: {c['scrollbar']};
    border-radius: 4px;
    min-width: 36px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {c['scrollbar_hover']};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    width: 0;
    background: transparent;
}}

/* MessageBox */
QMessageBox {{
    background-color: {c['bg_card']};
}}
QMessageBox QLabel {{
    color: {c['text_primary']};
}}
QMessageBox QPushButton {{
    background-color: {c['bg_tertiary']};
    color: {c['text_primary']};
    border: 1px solid {c['border_light']};
    padding: 7px 18px;
    border-radius: 8px;
    font-weight: 600;
    min-width: 76px;
}}
QMessageBox QPushButton:hover {{
    background-color: {c['bg_elevated']};
}}
"""


STYLESHEET = build_stylesheet()


def create_vector_pixmap(
    kind: str,
    size: int = 16,
    color: str = COLORS["text_secondary"],
    stroke_width: float = 1.6,
) -> QPixmap:
    """Render a crisp antialiased vector icon into a QPixmap (zero system emojis)."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), stroke_width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    s = float(size)
    u = s / 16.0  # Normalized 16x16 coordinate grid

    if kind == "folder":
        path = QPainterPath()
        path.moveTo(2 * u, 4.2 * u)
        path.lineTo(6.2 * u, 4.2 * u)
        path.lineTo(7.6 * u, 5.6 * u)
        path.lineTo(13.8 * u, 5.6 * u)
        path.lineTo(13.8 * u, 12.6 * u)
        path.lineTo(2 * u, 12.6 * u)
        path.closeSubpath()
        painter.drawPath(path)

    elif kind == "people":
        painter.drawEllipse(QRectF(3.2 * u, 3.0 * u, 4.0 * u, 4.0 * u))
        arc1 = QPainterPath()
        arc1.moveTo(2.0 * u, 13.0 * u)
        arc1.cubicTo(2.0 * u, 10.0 * u, 8.4 * u, 10.0 * u, 8.4 * u, 13.0 * u)
        painter.drawPath(arc1)

        painter.drawEllipse(QRectF(9.6 * u, 4.0 * u, 3.2 * u, 3.2 * u))
        arc2 = QPainterPath()
        arc2.moveTo(9.4 * u, 12.8 * u)
        arc2.cubicTo(10.0 * u, 10.4 * u, 14.0 * u, 10.4 * u, 14.0 * u, 12.8 * u)
        painter.drawPath(arc2)

    elif kind == "multi_photo":
        painter.drawRoundedRect(QRectF(4.4 * u, 2.2 * u, 9.2 * u, 9.2 * u), 1.6 * u, 1.6 * u)
        painter.drawRoundedRect(QRectF(2.2 * u, 4.6 * u, 9.2 * u, 9.2 * u), 1.6 * u, 1.6 * u)
        painter.drawLine(QPointF(3.6 * u, 11.4 * u), QPointF(6.0 * u, 8.6 * u))
        painter.drawLine(QPointF(6.0 * u, 8.6 * u), QPointF(8.0 * u, 10.6 * u))
        painter.drawLine(QPointF(8.0 * u, 10.6 * u), QPointF(9.6 * u, 9.0 * u))

    elif kind == "group":
        painter.drawEllipse(QRectF(6.2 * u, 2.8 * u, 3.6 * u, 3.6 * u))
        painter.drawEllipse(QRectF(2.2 * u, 4.4 * u, 2.8 * u, 2.8 * u))
        painter.drawEllipse(QRectF(11.0 * u, 4.4 * u, 2.8 * u, 2.8 * u))
        center_arc = QPainterPath()
        center_arc.moveTo(4.6 * u, 13.0 * u)
        center_arc.cubicTo(4.8 * u, 9.6 * u, 11.2 * u, 9.6 * u, 11.4 * u, 13.0 * u)
        painter.drawPath(center_arc)
        left_arc = QPainterPath()
        left_arc.moveTo(1.5 * u, 12.6 * u)
        left_arc.cubicTo(1.6 * u, 10.4 * u, 4.2 * u, 10.2 * u, 4.8 * u, 11.2 * u)
        painter.drawPath(left_arc)
        right_arc = QPainterPath()
        right_arc.moveTo(14.5 * u, 12.6 * u)
        right_arc.cubicTo(14.4 * u, 10.4 * u, 11.8 * u, 10.2 * u, 11.2 * u, 11.2 * u)
        painter.drawPath(right_arc)

    elif kind == "person":
        painter.drawEllipse(QRectF(5.2 * u, 2.6 * u, 5.6 * u, 5.6 * u))
        arc = QPainterPath()
        arc.moveTo(2.6 * u, 13.4 * u)
        arc.cubicTo(3.0 * u, 9.4 * u, 13.0 * u, 9.4 * u, 13.4 * u, 13.4 * u)
        painter.drawPath(arc)

    elif kind == "settings":
        for _idx, (y, knob_x) in enumerate([(4.2, 6.0), (8.0, 10.5), (11.8, 5.5)]):
            painter.drawLine(QPointF(2.2 * u, y * u), QPointF(13.8 * u, y * u))
            painter.setBrush(QBrush(QColor(COLORS["bg_sidebar"])))
            painter.drawEllipse(QPointF(knob_x * u, y * u), 1.6 * u, 1.6 * u)
            painter.setBrush(Qt.BrushStyle.NoBrush)

    elif kind == "diagnostics":
        painter.drawRoundedRect(QRectF(2.2 * u, 2.6 * u, 11.6 * u, 10.8 * u), 2.0 * u, 2.0 * u)
        pulse = QPainterPath()
        pulse.moveTo(4.0 * u, 8.6 * u)
        pulse.lineTo(6.0 * u, 8.6 * u)
        pulse.lineTo(7.2 * u, 5.6 * u)
        pulse.lineTo(9.0 * u, 11.0 * u)
        pulse.lineTo(10.2 * u, 8.6 * u)
        pulse.lineTo(12.2 * u, 8.6 * u)
        painter.drawPath(pulse)

    elif kind == "search":
        painter.drawEllipse(QRectF(2.6 * u, 2.6 * u, 8.0 * u, 8.0 * u))
        painter.drawLine(QPointF(9.5 * u, 9.5 * u), QPointF(13.4 * u, 13.4 * u))

    elif kind == "arrow_left":
        painter.drawLine(QPointF(13.0 * u, 8.0 * u), QPointF(3.2 * u, 8.0 * u))
        painter.drawLine(QPointF(7.0 * u, 4.2 * u), QPointF(3.2 * u, 8.0 * u))
        painter.drawLine(QPointF(7.0 * u, 11.8 * u), QPointF(3.2 * u, 8.0 * u))

    elif kind == "arrow_right":
        painter.drawLine(QPointF(3.0 * u, 8.0 * u), QPointF(12.8 * u, 8.0 * u))
        painter.drawLine(QPointF(9.0 * u, 4.2 * u), QPointF(12.8 * u, 8.0 * u))
        painter.drawLine(QPointF(9.0 * u, 11.8 * u), QPointF(12.8 * u, 8.0 * u))

    elif kind == "merge":
        painter.drawRoundedRect(QRectF(2.0 * u, 2.5 * u, 6.2 * u, 6.2 * u), 1.4 * u, 1.4 * u)
        painter.drawRoundedRect(QRectF(7.8 * u, 7.3 * u, 6.2 * u, 6.2 * u), 1.4 * u, 1.4 * u)
        painter.drawLine(QPointF(5.5 * u, 11.2 * u), QPointF(9.6 * u, 4.8 * u))
        painter.drawLine(QPointF(7.2 * u, 4.8 * u), QPointF(9.6 * u, 4.8 * u))
        painter.drawLine(QPointF(9.6 * u, 4.8 * u), QPointF(9.6 * u, 7.2 * u))

    elif kind == "close":
        painter.drawLine(QPointF(4.0 * u, 4.0 * u), QPointF(12.0 * u, 12.0 * u))
        painter.drawLine(QPointF(12.0 * u, 4.0 * u), QPointF(4.0 * u, 12.0 * u))

    elif kind == "external":
        painter.drawLine(QPointF(9.0 * u, 3.0 * u), QPointF(13.0 * u, 3.0 * u))
        painter.drawLine(QPointF(13.0 * u, 3.0 * u), QPointF(13.0 * u, 7.0 * u))
        painter.drawLine(QPointF(7.5 * u, 8.5 * u), QPointF(13.0 * u, 3.0 * u))
        path = QPainterPath()
        path.moveTo(7.0 * u, 3.5 * u)
        path.lineTo(3.2 * u, 3.5 * u)
        path.lineTo(3.2 * u, 12.8 * u)
        path.lineTo(12.5 * u, 12.8 * u)
        path.lineTo(12.5 * u, 9.0 * u)
        painter.drawPath(path)

    painter.end()
    return pixmap


def create_vector_icon(
    kind: str,
    size: int = 16,
    color: str = COLORS["text_secondary"],
    stroke_width: float = 1.6,
) -> QIcon:
    """Wrap create_vector_pixmap in a QIcon."""
    return QIcon(create_vector_pixmap(kind, size=size, color=color, stroke_width=stroke_width))


def create_folder_stack_pixmap(
    width: int = 76,
    height: int = 64,
    accent: str = COLORS["accent_ink"],
) -> QPixmap:
    """Draw the architectural folder + layered photo stack illustration with QPainter."""
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    w = float(width)
    h = float(height)

    # Back tilted photo card
    painter.save()
    painter.translate(w * 0.56, h * 0.38)
    painter.rotate(8.0)
    painter.setPen(QPen(QColor(255, 255, 255, 48), 1.4))
    painter.setBrush(QBrush(QColor(COLORS["bg_tertiary"])))
    painter.drawRoundedRect(QRectF(-16, -16, 32, 26), 5, 5)
    painter.restore()

    # Middle photo card with restrained steel-blue frame
    painter.save()
    painter.translate(w * 0.44, h * 0.34)
    painter.rotate(-6.0)
    painter.setPen(QPen(QColor(accent), 1.5))
    painter.setBrush(QBrush(QColor(COLORS["bg_card"])))
    painter.drawRoundedRect(QRectF(-17, -15, 34, 26), 5, 5)
    painter.setPen(QPen(QColor(accent), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    mountain = QPainterPath()
    mountain.moveTo(-11, 6)
    mountain.lineTo(-3, -2)
    mountain.lineTo(3, 4)
    mountain.lineTo(8, 0)
    mountain.lineTo(12, 6)
    painter.drawPath(mountain)
    painter.setBrush(QBrush(QColor(accent)))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QPointF(7.5, -7.5), 2.2, 2.2)
    painter.restore()

    # Foreground architectural folder body
    folder_path = QPainterPath()
    left = w * 0.14
    right = w * 0.86
    top = h * 0.42
    bottom = h * 0.88
    tab_right = w * 0.43
    r = 6.0

    folder_path.moveTo(left + r, top)
    folder_path.lineTo(tab_right - 4, top)
    folder_path.lineTo(tab_right + 4, top + 6)
    folder_path.lineTo(right - r, top + 6)
    folder_path.quadTo(right, top + 6, right, top + 6 + r)
    folder_path.lineTo(right, bottom - r)
    folder_path.quadTo(right, bottom, right - r, bottom)
    folder_path.lineTo(left + r, bottom)
    folder_path.quadTo(left, bottom, left, bottom - r)
    folder_path.lineTo(left, top + r)
    folder_path.quadTo(left, top, left + r, top)
    folder_path.closeSubpath()

    painter.setPen(QPen(QColor(255, 255, 255, 80), 1.5))
    painter.setBrush(QBrush(QColor(COLORS["bg_secondary"])))
    painter.drawPath(folder_path)

    # Subtle steel-blue hairline across folder lip
    painter.setPen(QPen(QColor(accent), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(QPointF(left + 8, top + 13), QPointF(right - 8, top + 13))

    # Small center plus mark inside folder
    cx, cy = w * 0.5, (top + 14 + bottom) * 0.5
    painter.setPen(QPen(QColor(255, 255, 255, 130), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(QPointF(cx - 5, cy), QPointF(cx + 5, cy))
    painter.drawLine(QPointF(cx, cy - 5), QPointF(cx, cy + 5))

    painter.end()
    return pixmap


def create_status_dot_pixmap(color: str, diameter: int = 8) -> QPixmap:
    """Render a crisp filled status indicator dot."""
    pixmap = QPixmap(diameter, diameter)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(color)))
    painter.drawEllipse(QRectF(0.5, 0.5, diameter - 1.0, diameter - 1.0))
    painter.end()
    return pixmap


class ToggleSwitch(QCheckBox):
    """Compact pill toggle switch (QCheckBox-compatible API)."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        base = super().sizeHint()
        return QSize(max(base.width() + 26, 48), max(base.height(), 24))

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        track_w, track_h = 38.0, 20.0
        cy = self.height() / 2.0
        track_rect = QRectF(0.0, cy - track_h / 2.0, track_w, track_h)

        if self.isChecked():
            track_color = QColor(COLORS["accent"])
            border_color = QColor(COLORS["accent_ink"])
            knob_x = track_w - 17.0
        else:
            track_color = QColor(COLORS["bg_elevated"])
            border_color = QColor(255, 255, 255, 42)
            knob_x = 3.0

        painter.setPen(QPen(border_color, 1.0))
        painter.setBrush(QBrush(track_color))
        painter.drawRoundedRect(track_rect, track_h / 2.0, track_h / 2.0)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(COLORS["text_on_accent"])))
        painter.drawEllipse(QRectF(knob_x, cy - 7.0, 14.0, 14.0))

        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        text_rect = self.rect().adjusted(int(track_w) + 10, 0, 0, 0)
        painter.setPen(QColor(COLORS["text_primary"] if self.isEnabled() else COLORS["text_muted"]))
        painter.setFont(self.font())
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), opt.text)
        painter.end()


class CheckmarkBox(QCheckBox):
    """QCheckBox with crisp antialiased vector checkmark inside rounded indicator."""

    def __init__(self, text: str = "", parent=None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self) -> QSize:
        base = super().sizeHint()
        return QSize(max(base.width() + 8, 28), max(base.height(), 22))

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        box_size = 17.0
        cy = self.height() / 2.0
        box_rect = QRectF(1.0, cy - box_size / 2.0, box_size, box_size)

        if self.isChecked():
            painter.setPen(QPen(QColor(COLORS["accent_ink"]), 1.0))
            painter.setBrush(QBrush(QColor(COLORS["accent"])))
            painter.drawRoundedRect(box_rect, 4.0, 4.0)

            tick = QPainterPath()
            tick.moveTo(box_rect.left() + 4.0, box_rect.top() + 8.8)
            tick.lineTo(box_rect.left() + 7.2, box_rect.top() + 12.0)
            tick.lineTo(box_rect.left() + 13.0, box_rect.top() + 5.2)
            painter.setPen(QPen(QColor(COLORS["text_on_accent"]), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(tick)
        else:
            painter.setPen(QPen(QColor(255, 255, 255, 55), 1.2))
            painter.setBrush(QBrush(QColor(COLORS["bg_tertiary"])))
            painter.drawRoundedRect(box_rect, 4.0, 4.0)

        text_rect = self.rect().adjusted(int(box_size) + 10, 0, 0, 0)
        painter.setPen(QColor(COLORS["text_primary"]))
        painter.setFont(self.font())
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        painter.end()
