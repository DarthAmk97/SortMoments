"""
Sort Moments UI theme tokens, scoped QSS stylesheet, resource resolution,
and custom QPainter vector iconography (Astra 6.3 dark slate craft).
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
    # Surfaces
    "bg_primary": "#09090b",
    "bg_canvas": "#09090b",
    "bg_secondary": "#0e0e12",
    "bg_sidebar": "#0e0e12",
    "bg_topbar": "#0e0e12",
    "bg_card": "#131318",
    "bg_tertiary": "#1a1a21",
    "bg_hover": "#1a1a21",
    "bg_elevated": "#22222b",
    # Text
    "text_primary": "#f4f4f5",
    "text_secondary": "#a1a1aa",
    "text_muted": "#71717a",
    # Accents & Semantics
    "accent": "#8b5cf6",
    "accent_hover": "#a78bfa",
    "accent_light": "#7c3aed",
    "accent_soft": "rgba(139, 92, 246, 0.14)",
    "accent_border": "rgba(139, 92, 246, 0.45)",
    "success": "#10b981",
    "success_fill": "#059669",
    "success_hover": "#34d399",
    "success_soft": "rgba(16, 185, 129, 0.14)",
    "warning": "#f59e0b",
    "warning_soft": "rgba(245, 158, 11, 0.14)",
    "danger": "#ef4444",
    "danger_fill": "#dc2626",
    "danger_soft": "rgba(239, 68, 68, 0.14)",
    # Hairlines
    "border": "rgba(255, 255, 255, 0.08)",
    "border_light": "rgba(255, 255, 255, 0.14)",
    "border_focus": "#8b5cf6",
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
    font-family: 'Segoe UI', 'SF Pro Display', 'Inter', -apple-system, sans-serif;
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
    color: {c['accent_hover']};
    border: 1px solid rgba(139, 92, 246, 0.28);
    border-radius: 6px;
    padding: 2px 6px;
    font-size: 10px;
    font-weight: 700;
}}

#SidebarSectionLabel {{
    color: {c['text_muted']};
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.8px;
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
    border: 1px solid rgba(139, 92, 246, 0.35);
    font-weight: 600;
}}

#SidebarTipsCard {{
    background-color: #111116;
    border: 1px solid {c['border']};
    border-radius: 10px;
}}

#NavCountBadge {{
    background-color: rgba(255, 255, 255, 0.06);
    color: {c['text_secondary']};
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}}

#NavCountBadge[active="true"] {{
    background-color: rgba(139, 92, 246, 0.25);
    color: {c['accent_hover']};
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
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 600;
    min-height: 18px;
}}

QPushButton#ModelBadge:hover {{
    background-color: rgba(139, 92, 246, 0.22);
    color: {c['text_primary']};
    border-color: {c['accent_hover']};
}}

QPushButton#ModelBadge[pulse="true"] {{
    background-color: rgba(139, 92, 246, 0.34);
    color: #ffffff;
    border: 1px solid {c['accent_hover']};
}}

/* Top Bar Source Folder Pill & Inputs */
#SourceFolderPill {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 9px;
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
    border-color: {c['accent']};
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
    border-color: {c['accent']};
}}

/* Buttons */
QPushButton[variant="primary"] {{
    background-color: {c['accent']};
    color: #ffffff;
    border: 1px solid rgba(167, 139, 250, 0.40);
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
    color: #ffffff;
    border: 1px solid rgba(52, 211, 153, 0.35);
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
    color: #ffffff;
    border: 1px solid rgba(248, 113, 113, 0.35);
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
    border-color: rgba(255, 255, 255, 0.22);
}}
QPushButton[variant="secondary"]:disabled {{
    background-color: {c['bg_secondary']};
    color: {c['text_muted']};
    border-color: {c['border']};
}}

QPushButton[variant="ghost"] {{
    background-color: transparent;
    color: {c['text_secondary']};
    border: 1px solid transparent;
    border-radius: 7px;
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
    background-color: rgba(239, 68, 68, 0.08);
    border: 1px solid rgba(239, 68, 68, 0.35);
}}

#StepPill {{
    background-color: {c['accent_soft']};
    color: {c['accent_hover']};
    border: 1px solid rgba(139, 92, 246, 0.30);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 700;
}}

#StepPill[state="error"] {{
    background-color: {c['danger_soft']};
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 0.35);
}}

#StepPill[state="done"] {{
    background-color: {c['success_soft']};
    color: {c['success_hover']};
    border-color: rgba(16, 185, 129, 0.35);
}}

#WorkspaceProgressBar {{
    background-color: {c['bg_tertiary']};
    border: none;
    border-radius: 3px;
    max-height: 6px;
    min-height: 6px;
}}

#WorkspaceProgressBar::chunk {{
    background-color: {c['accent']};
    border-radius: 3px;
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
    background-color: rgba(139, 92, 246, 0.14);
    border: 2px solid {c['accent']};
}}

#MergeDropBadge {{
    background-color: {c['accent']};
    color: #ffffff;
    border: 1px solid {c['accent_hover']};
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 700;
}}

#MergeThumbFrame {{
    background-color: {c['bg_tertiary']};
    border: 1px solid {c['border_light']};
    border-radius: 12px;
}}

#MergePairContainer {{
    background-color: rgba(139, 92, 246, 0.07);
    border: 1px solid rgba(139, 92, 246, 0.34);
    border-radius: 14px;
}}

PersonCard[mergeSuggest="right"] {{
    background-color: {c['bg_card']};
    border: 1.5px solid rgba(139, 92, 246, 0.55);
    border-right: 2px solid {c['accent_hover']};
}}

PersonCard[mergeSuggest="left"] {{
    background-color: {c['bg_card']};
    border: 1.5px solid rgba(139, 92, 246, 0.55);
    border-left: 2px solid {c['accent_hover']};
}}

#PairMatchLabel {{
    background-color: rgba(139, 92, 246, 0.20);
    color: {c['accent_hover']};
    border: 1px solid rgba(139, 92, 246, 0.36);
    border-radius: 7px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 700;
}}

#PairMergeButton {{
    background-color: {c['accent']};
    color: #ffffff;
    border: 1px solid {c['accent_hover']};
    border-radius: 7px;
    padding: 5px 14px;
    font-size: 12px;
    font-weight: 600;
}}

#PairMergeButton:hover {{
    background-color: {c['accent_hover']};
}}

#PairDismissButton {{
    background-color: transparent;
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 7px;
    padding: 4px 8px;
    font-size: 12px;
    font-weight: 600;
}}

#PairDismissButton:hover {{
    background-color: {c['bg_hover']};
    color: {c['text_primary']};
}}

#MergeCoverOption {{
    background-color: transparent;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
}}

#MergeCoverOption:hover {{
    background-color: rgba(255, 255, 255, 0.03);
    border-color: rgba(255, 255, 255, 0.18);
}}

#MergeCoverOption[selected="true"] {{
    background-color: rgba(139, 92, 246, 0.14);
    border: 1.5px solid {c['accent']};
}}

#CoverPill {{
    background-color: rgba(139, 92, 246, 0.24);
    color: {c['accent_hover']};
    border: 1px solid rgba(139, 92, 246, 0.42);
    border-radius: 6px;
    padding: 1px 7px;
    font-size: 10px;
    font-weight: 700;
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
    border-color: {c['accent_hover']};
    color: #ffffff;
}}

ImageThumbnail {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 10px;
}}

ImageThumbnail:hover {{
    border-color: {c['accent']};
    background-color: {c['bg_hover']};
}}

#FormatCornerBadge {{
    background-color: rgba(9, 9, 11, 0.78);
    color: {c['text_primary']};
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 5px;
    padding: 1px 5px;
    font-size: 10px;
    font-weight: 700;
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
    border-radius: 7px;
    padding: 4px 10px;
    color: {c['text_primary']};
    font-size: 17px;
    font-weight: 700;
}}

#FolderTitleInput:hover {{
    background-color: {c['bg_tertiary']};
}}

#FolderTitleInput:focus {{
    background-color: {c['bg_tertiary']};
    border-color: {c['accent']};
}}

/* DropZone */
DropZone {{
    background-color: {c['bg_card']};
    border: 1.5px dashed {c['border_light']};
    border-radius: 16px;
}}

DropZone[dragActive="true"] {{
    background-color: rgba(139, 92, 246, 0.08);
    border-color: {c['accent']};
}}

#FormatChip {{
    background-color: {c['bg_tertiary']};
    color: {c['text_secondary']};
    border: 1px solid {c['border']};
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}}

/* Settings & Diagnostics Cards */
#SettingsCard, #DiagnosticsSummaryCard {{
    background-color: {c['bg_card']};
    border: 1px solid {c['border']};
    border-radius: 12px;
}}

#SettingsValuePill {{
    background-color: {c['accent_soft']};
    color: {c['accent_hover']};
    border: 1px solid rgba(139, 92, 246, 0.30);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 700;
}}

QSlider::groove:horizontal {{
    height: 6px;
    background: {c['bg_tertiary']};
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background: {c['accent']};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: #ffffff;
    border: 2px solid {c['accent']};
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 9px;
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
    border-color: {c['accent']};
}}

QSpinBox::up-button, QSpinBox::down-button {{
    background-color: {c['bg_elevated']};
    border-left: 1px solid {c['border']};
    width: 20px;
}}

QSpinBox::up-button {{
    border-top-right-radius: 7px;
    border-bottom: 1px solid {c['border']};
}}

QSpinBox::down-button {{
    border-bottom-right-radius: 7px;
}}

QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
    background-color: rgba(139, 92, 246, 0.35);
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

#LightboxNavButton {{
    background-color: rgba(19, 19, 24, 0.82);
    color: {c['text_primary']};
    border: 1px solid {c['border_light']};
    border-radius: 20px;
    font-size: 18px;
    font-weight: 700;
}}

#LightboxNavButton:hover {{
    background-color: {c['accent']};
    border-color: {c['accent_hover']};
}}

#LightboxNavButton:disabled {{
    background-color: rgba(19, 19, 24, 0.35);
    color: {c['text_muted']};
    border-color: {c['border']};
}}

#DiagnosticsLogViewer {{
    background-color: #060608;
    color: #d4d4d8;
    border: 1px solid {c['border']};
    border-radius: 10px;
    padding: 10px;
    selection-background-color: {c['accent']};
}}

/* Drag-and-drop overlay */
DragDropOverlay {{
    background-color: rgba(9, 9, 11, 0.84);
    border: 2px dashed {c['accent']};
    border-radius: 14px;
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
    background-color: rgba(255, 255, 255, 0.14);
    border-radius: 4px;
    min-height: 36px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: rgba(255, 255, 255, 0.25);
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
    background-color: rgba(255, 255, 255, 0.14);
    border-radius: 4px;
    min-width: 36px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: rgba(255, 255, 255, 0.25);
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
        # Two-person grid/library glyph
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
        # Clean horizontal equalizer sliders
        for idx, (y, knob_x) in enumerate([(4.2, 6.0), (8.0, 10.5), (11.8, 5.5)]):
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
        # Two overlapping frames / converging merge arrow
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
    accent: str = COLORS["accent_hover"],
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
    painter.setPen(QPen(QColor(255, 255, 255, 45), 1.4))
    painter.setBrush(QBrush(QColor("#1e1e28")))
    painter.drawRoundedRect(QRectF(-16, -16, 32, 26), 5, 5)
    painter.restore()

    # Middle photo card with subtle violet rim and horizon peak
    painter.save()
    painter.translate(w * 0.44, h * 0.34)
    painter.rotate(-6.0)
    painter.setPen(QPen(QColor(accent), 1.5))
    painter.setBrush(QBrush(QColor("#171722")))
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

    painter.setPen(QPen(QColor(255, 255, 255, 85), 1.6))
    painter.setBrush(QBrush(QColor(19, 19, 26, 235)))
    painter.drawPath(folder_path)

    # Subtle accent hairline across folder lip
    painter.setPen(QPen(QColor(accent), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(QPointF(left + 8, top + 13), QPointF(right - 8, top + 13))

    # Small center plus/sparkle mark inside folder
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
    """Astra 6.3 pill toggle switch (QCheckBox-compatible API)."""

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
            border_color = QColor(COLORS["accent_hover"])
            knob_x = track_w - 17.0
        else:
            track_color = QColor(COLORS["bg_elevated"])
            border_color = QColor(255, 255, 255, 42)
            knob_x = 3.0

        painter.setPen(QPen(border_color, 1.0))
        painter.setBrush(QBrush(track_color))
        painter.drawRoundedRect(track_rect, track_h / 2.0, track_h / 2.0)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#ffffff")))
        painter.drawEllipse(QRectF(knob_x, cy - 7.0, 14.0, 14.0))

        # Label text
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
            painter.setPen(QPen(QColor(COLORS["accent_hover"]), 1.0))
            painter.setBrush(QBrush(QColor(COLORS["accent"])))
            painter.drawRoundedRect(box_rect, 4.5, 4.5)

            tick = QPainterPath()
            tick.moveTo(box_rect.left() + 4.0, box_rect.top() + 8.8)
            tick.lineTo(box_rect.left() + 7.2, box_rect.top() + 12.0)
            tick.lineTo(box_rect.left() + 13.0, box_rect.top() + 5.2)
            painter.setPen(QPen(QColor("#ffffff"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(tick)
        else:
            painter.setPen(QPen(QColor(255, 255, 255, 55), 1.2))
            painter.setBrush(QBrush(QColor(COLORS["bg_tertiary"])))
            painter.drawRoundedRect(box_rect, 4.5, 4.5)

        text_rect = self.rect().adjusted(int(box_size) + 10, 0, 0, 0)
        painter.setPen(QColor(COLORS["text_primary"]))
        painter.setFont(self.font())
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), self.text())
        painter.end()
