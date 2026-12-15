import logging
import os
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image
from PyQt6.QtCore import QEventLoop, QMimeData, Qt, QTimer, QUrl
from PyQt6.QtGui import QColor, QDragEnterEvent, QDragMoveEvent, QDropEvent, QKeyEvent
from PyQt6.QtWidgets import QApplication, QWidget

# Ensure offscreen-safe QApplication exists for all UI tests
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from photo_organizer import (  # noqa: E402
    FolderView,
    MainView,
    PersonCard,
    ProcessingThread,
    SortMomentsApp,
    main,
)
from ui.dialogs import DiagnosticsDialog, ImageViewer  # noqa: E402
from ui.image_loader import FolderScanWorker, load_qimage  # noqa: E402
from ui.theme import STYLESHEET  # noqa: E402

FIXTURE_FORMATS = ROOT_DIR / "_local_test" / "repro_issue3_5_formats"
FIXTURE_NESTED = ROOT_DIR / "_local_test" / "repro_issue6_nested_only"


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(STYLESHEET)
    return app


def _make_sample_jpeg(path: Path, size=(64, 64), color=(30, 144, 255)) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")
    return path


def _make_sample_png(path: Path, size=(64, 64), color=(16, 185, 129)) -> Path:
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return path


def _make_exif_rotated_jpeg(path: Path) -> Path:
    """Create a 200x100 RGB JPEG with top=red, bottom=blue and EXIF orientation=6 (90 CW).

    After EXIF transposition, displayed dimensions become 100x200 with blue on the
    left half and red on the right half.
    """
    img = Image.new("RGB", (200, 100), color=(220, 30, 30))
    bottom = Image.new("RGB", (200, 50), color=(30, 60, 220))
    img.paste(bottom, (0, 50))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 CW
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


# ---------------------------------------------------------------------------
# Image Loader Tests (Odd Width, HEIC, JXL, EXIF Orientation)
# ---------------------------------------------------------------------------

def test_load_qimage_odd_width_rgb_synthetic_and_fixture(tmp_path):
    odd_png = tmp_path / "odd_1031.png"
    img = Image.new("RGB", (1031, 41), color=(12, 200, 90))
    img.putpixel((1030, 20), (255, 10, 20))
    img.save(odd_png, format="PNG")

    qimg = load_qimage(odd_png, target_size=None, crop_square=False)
    assert not qimg.isNull()
    assert qimg.width() == 1031
    assert qimg.height() == 41
    rightmost = QColor(qimg.pixel(1030, 20))
    assert rightmost.red() == 255
    assert rightmost.green() == 10
    assert rightmost.blue() == 20

    if FIXTURE_FORMATS.exists():
        sample_odd = FIXTURE_FORMATS / "sample_1.jpg"
        q_fixture = load_qimage(sample_odd, target_size=None, crop_square=False)
        assert not q_fixture.isNull()
        assert q_fixture.width() == 1031
        assert q_fixture.height() == 1280


def test_load_qimage_heic_and_jxl_fixtures():
    if not FIXTURE_FORMATS.exists():
        pytest.skip("Format test fixtures not present")

    for filename in ("iphone_1.heic", "iphone_2.heic", "modern_1.jxl", "modern_2.jxl"):
        full_qimg = load_qimage(FIXTURE_FORMATS / filename, target_size=None, crop_square=False)
        assert not full_qimg.isNull(), f"Failed loading {filename}"
        assert full_qimg.width() > 0 and full_qimg.height() > 0

        thumb_qimg = load_qimage(FIXTURE_FORMATS / filename, target_size=(168, 168), crop_square=True)
        assert not thumb_qimg.isNull(), f"Failed thumbnailing {filename}"
        assert thumb_qimg.width() == 168
        assert thumb_qimg.height() == 168


def test_load_qimage_exif_orientation_crop_true_and_false(tmp_path):
    exif_jpg = _make_exif_rotated_jpeg(tmp_path / "rotated.jpg")

    uncropped = load_qimage(exif_jpg, target_size=None, crop_square=False)
    assert not uncropped.isNull()
    assert uncropped.width() == 100
    assert uncropped.height() == 200
    left_px = QColor(uncropped.pixel(10, 100))
    right_px = QColor(uncropped.pixel(90, 100))
    assert left_px.blue() > left_px.red()
    assert right_px.red() > right_px.blue()

    cropped = load_qimage(exif_jpg, target_size=(80, 80), crop_square=True)
    assert not cropped.isNull()
    assert cropped.width() == 80
    assert cropped.height() == 80
    c_left = QColor(cropped.pixel(10, 40))
    c_right = QColor(cropped.pixel(70, 40))
    assert c_left.blue() > c_left.red()
    assert c_right.red() > c_right.blue()


# ---------------------------------------------------------------------------
# FolderScanWorker & MainView Recursive Discovery
# ---------------------------------------------------------------------------

def test_folder_scan_worker_and_main_view_recursive_discovery(qapp, tmp_path, monkeypatch):
    if not FIXTURE_NESTED.exists():
        pytest.skip("Nested folder test fixture not present")

    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))

    worker = FolderScanWorker(str(FIXTURE_NESTED), recursive=True)
    results = []

    loop = QEventLoop()

    def _on_done(path, summary):
        results.append((path, summary))
        loop.quit()

    worker.scan_complete.connect(_on_done)
    QTimer.singleShot(5000, loop.quit)
    worker.start()
    loop.exec()
    worker.wait(2000)

    assert len(results) == 1
    scanned_path, summary = results[0]
    assert Path(scanned_path) == FIXTURE_NESTED
    assert summary["total_images"] == 6
    assert summary["root_images"] == 0
    assert summary["subfolder_images"] == 6
    assert summary["subfolder_count"] >= 2

    # Also verify MainView.set_folder integrates async FolderScanWorker cleanly
    main_view = MainView()
    mv_results = []
    mv_loop = QEventLoop()

    def _on_mv_scan(path, mv_summary):
        mv_results.append((path, mv_summary))
        mv_loop.quit()

    main_view.scan_updated.connect(_on_mv_scan)
    QTimer.singleShot(5000, mv_loop.quit)
    main_view.set_folder(str(FIXTURE_NESTED))
    mv_loop.exec()
    if main_view.scan_worker is not None:
        main_view.scan_worker.wait(2000)

    assert len(mv_results) == 1
    assert mv_results[0][1]["total_images"] == 6
    assert main_view.count_images(str(FIXTURE_NESTED)) == 6
    assert main_view.kpi_strip.photos_card.value_label.text() == "6"
    main_view.deleteLater()


# ---------------------------------------------------------------------------
# SortMomentsApp Sidebar Filters, Search, FolderView & Lightbox
# ---------------------------------------------------------------------------

def _build_processed_fixture(base_dir: Path) -> Path:
    processed = base_dir / "all_images_processed"
    processed.mkdir(parents=True, exist_ok=True)

    # Multi-photo Person 0 (rename_0) with mixed formats + representative face
    p0 = processed / "rename_0"
    p0.mkdir()
    _make_sample_jpeg(p0 / "rename_0_representative_face.jpg")
    _make_sample_jpeg(p0 / "photo_1.jpg")
    _make_sample_png(p0 / "photo_2.png")
    _make_sample_jpeg(p0 / "photo_3.jpg")

    # Multi-photo renamed person "Alice"
    alice = processed / "Alice"
    alice.mkdir()
    _make_sample_jpeg(alice / "Alice_representative_face.jpg")
    _make_sample_jpeg(alice / "alice_1.jpg")
    _make_sample_png(alice / "alice_2.png")

    # Single-photo person (rename_1)
    p1 = processed / "rename_1"
    p1.mkdir()
    _make_sample_jpeg(p1 / "rename_1_representative_face.jpg")
    _make_sample_jpeg(p1 / "solo.jpg")

    # Group photos (2 photos)
    grp = processed / "all_group_photos"
    grp.mkdir()
    _make_sample_jpeg(grp / "group_1.jpg")
    _make_sample_jpeg(grp / "group_2.jpg")
    (grp / "README.txt").write_text("Group photos", encoding="utf-8")

    return processed


def test_app_sidebar_filters_and_search(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    processed = _build_processed_fixture(tmp_path)

    window = SortMomentsApp()
    try:
        window.main_view.load_person_folders(str(processed))
        qapp.processEvents()

        # Verify sidebar count badges
        assert window.sidebar.nav_buttons["all"].count_badge.text() == "4"
        assert window.sidebar.nav_buttons["multi"].count_badge.text() == "2"
        assert window.sidebar.nav_buttons["group"].count_badge.text() == "2"
        assert window.sidebar.nav_buttons["single"].count_badge.text() == "1"

        # All filter
        assert {c.folder_name for c in window.main_view.visible_cards} == {
            "rename_0",
            "Alice",
            "rename_1",
            "all_group_photos",
        }

        # Multi-Photo filter
        window.sidebar.nav_buttons["multi"].click()
        qapp.processEvents()
        assert {c.folder_name for c in window.main_view.visible_cards} == {"rename_0", "Alice"}

        # Group Photos filter
        window.sidebar.nav_buttons["group"].click()
        qapp.processEvents()
        assert [c.folder_name for c in window.main_view.visible_cards] == ["all_group_photos"]

        # Single Photos filter
        window.sidebar.nav_buttons["single"].click()
        qapp.processEvents()
        assert [c.folder_name for c in window.main_view.visible_cards] == ["rename_1"]

        # Back to All + Search filtering (matches both folder name and display name)
        window.sidebar.nav_buttons["all"].click()
        window.top_bar.search_input.setText("alice")
        qapp.processEvents()
        assert [c.folder_name for c in window.main_view.visible_cards] == ["Alice"]

        window.top_bar.search_input.setText("person 1")
        qapp.processEvents()
        assert [c.folder_name for c in window.main_view.visible_cards] == ["rename_1"]

        window.top_bar.search_input.setText("")
        qapp.processEvents()
        assert len(window.main_view.visible_cards) == 4
    finally:
        window.close()
        window.deleteLater()



def test_folder_view_and_lightbox_navigation(qapp, tmp_path):
    folder = tmp_path / "rename_0"
    folder.mkdir()
    _make_sample_jpeg(folder / "rename_0_representative_face.jpg")
    p1 = _make_sample_jpeg(folder / "a.jpg", size=(120, 80))
    p2 = _make_sample_png(folder / "b.png", size=(90, 90))

    fv = FolderView()
    fv.load_folder(str(folder), "rename_0")
    qapp.processEvents()
    assert len(fv.all_image_paths) == 2
    assert all("_representative_face" not in p for p in fv.all_image_paths)

    viewer = ImageViewer(fv.all_image_paths, current_index=0)
    assert Path(viewer.current_path()) == p1
    assert "120 × 80" in viewer.dimensions_label.text()

    viewer.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
    assert Path(viewer.current_path()) == p2
    assert "90 × 90" in viewer.dimensions_label.text()

    viewer.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
    assert Path(viewer.current_path()) == p1

    viewer.close()
    viewer.deleteLater()
    fv.thread_pool.waitForDone(2000)
    fv.deleteLater()


def test_whole_window_drop_replaces_folder(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    folder_a = tmp_path / "folder_a"
    folder_b = tmp_path / "folder_b"
    folder_a.mkdir()
    folder_b.mkdir()
    _make_sample_jpeg(folder_a / "a.jpg")
    _make_sample_jpeg(folder_b / "b1.jpg")
    _make_sample_jpeg(folder_b / "b2.jpg")

    window = SortMomentsApp()
    try:
        window.set_folder(str(folder_a))
        if window.main_view.scan_worker is not None:
            window.main_view.scan_worker.wait(2000)
        qapp.processEvents()
        assert Path(window.main_view.selected_folder) == folder_a

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(folder_b))])
        drop_evt = QDropEvent(
            window.rect().center().toPointF(),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        window.dropEvent(drop_evt)
        if window.main_view.scan_worker is not None:
            window.main_view.scan_worker.wait(2000)
        qapp.processEvents()

        assert Path(window.main_view.selected_folder) == folder_b
        assert window.main_view.last_scan_summary["total_images"] == 2
    finally:
        window.close()
        window.deleteLater()



# ---------------------------------------------------------------------------
# DiagnosticsDialog Markdown Copy & ZIP Export
# ---------------------------------------------------------------------------

def test_diagnostics_dialog_markdown_copy_and_zip_export(qapp, tmp_path):
    from sortmoments.logging_config import configure_logging

    configure_logging(enable_file=True, level=logging.INFO)
    sample_user_path = str(Path.home() / "Pictures" / "PrivateTrip")
    logging.getLogger("sortmoments.gui").info("Diagnostic test marker for %s", sample_user_path)

    dlg = DiagnosticsDialog(extra_summary={"source_folder": sample_user_path})
    try:
        assert dlg.redact_checkbox.isChecked() is True

        md = dlg.copy_summary_markdown()
        clipboard_text = QApplication.clipboard().text()
        assert "Sort Moments Diagnostics" in md
        assert clipboard_text == md
        assert str(Path.home()) not in md

        zip_out = tmp_path / "diagnostics_bundle.zip"
        exported = dlg.export_zip(zip_out)
        assert exported.exists()

        with zipfile.ZipFile(exported, "r") as zf:
            names = set(zf.namelist())
            assert "summary.md" in names
            assert "diagnostics.json" in names
            summary_content = zf.read("summary.md").decode("utf-8")
            assert str(Path.home()) not in summary_content
            assert not any(n.lower().endswith((".jpg", ".png", ".heic", ".jxl")) for n in names)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_photo_organizer_backward_compatible_exports():
    assert SortMomentsApp is not None
    assert MainView is not None
    assert FolderView is not None
    assert PersonCard is not None
    assert ProcessingThread is not None
    assert callable(main)


def test_settings_view_defaults_and_reset(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    window = SortMomentsApp()
    try:
        defaults = window.settings_view.get_settings()
        assert defaults == {
            "similarity_threshold": 0.50,
            "merge_suggestion_threshold": 80,
            "recursive": True,
            "min_group_faces": 3,
            "prefer_gpu": True,
            "confirm_before_merge": True,
            "model_name": "buffalo_l",
        }

        window.settings_view.similarity_slider.setValue(65)
        window.settings_view.merge_threshold_slider.setValue(90)
        window.settings_view.recursive_checkbox.setChecked(False)
        window.settings_view.min_group_spin.setValue(5)
        window.settings_view.prefer_gpu_checkbox.setChecked(False)
        window.settings_view.confirm_merge_checkbox.setChecked(False)
        qapp.processEvents()

        modified = window.settings_view.get_settings()
        assert modified == {
            "similarity_threshold": 0.65,
            "merge_suggestion_threshold": 90,
            "recursive": False,
            "min_group_faces": 5,
            "prefer_gpu": False,
            "confirm_before_merge": False,
            "model_name": "buffalo_l",
        }
        assert window.sidebar.hw_text_label.text() == "CPU"
        assert window.main_view.merge_threshold_slider.value() == 90
        assert window.main_view.merge_threshold_pill.text() == "90%"

        window.settings_view.reset_to_defaults()
        qapp.processEvents()
        assert window.settings_view.get_settings() == defaults
    finally:
        window.close()
        window.deleteLater()



def test_person_card_geometry_and_rename(qapp, tmp_path):
    folder = tmp_path / "rename_4"
    folder.mkdir()
    _make_sample_jpeg(folder / "rename_4_representative_face.jpg")
    _make_sample_jpeg(folder / "shot.jpg")

    card = PersonCard("rename_4", str(folder), 1)
    assert card.width() == 196
    assert card.height() == 248
    assert card.display_name == "Person 4"
    assert card.rename_btn.isVisible() is False

    from ui.widgets import rename_person_folder_on_disk

    new_path, safe_name = rename_person_folder_on_disk(str(folder), "rename_4", "Clara")
    assert safe_name == "Clara"
    assert Path(new_path).exists()
    assert (Path(new_path) / "Clara_representative_face.jpg").exists()
    card.deleteLater()


def test_processing_thread_progress_callback_and_cooperative_stop(qapp, tmp_path, monkeypatch):
    import photo_organizer

    calls = []

    def fake_detect(input_folder, output_folder, **kwargs):
        calls.append(("detect", kwargs))
        cb = kwargs.get("progress_callback")
        stop_ev = kwargs.get("stop_event")
        assert stop_ev is not None
        if cb:
            cb(1, 2, "Processed a.jpg")
        stop_ev.set()  # Simulate user stopping mid-step
        return {"face": {"embedding": [1.0], "source_path": str(Path(input_folder) / "a.jpg")}}

    def fake_reorganize(*args, **kwargs):
        calls.append(("reorganize", kwargs))
        return {}, ""

    monkeypatch.setattr(photo_organizer, "detect_and_embed_faces", fake_detect, raising=False)
    monkeypatch.setattr(photo_organizer, "reorganize_by_person", fake_reorganize, raising=False)

    thread = ProcessingThread(
        str(tmp_path),
        similarity_threshold=0.62,
        recursive=False,
        min_group_faces=4,
        prefer_gpu=False,
    )
    stopped_flags = []
    detail_events = []
    loop = QEventLoop()

    thread.detail_progress.connect(lambda step, cur, tot, msg: detail_events.append((step, cur, tot, msg)))
    thread.finished_stopped.connect(lambda: (stopped_flags.append(True), loop.quit()))
    QTimer.singleShot(4000, loop.quit)
    thread.start()
    loop.exec()
    thread.wait(2000)

    assert stopped_flags == [True]
    assert any(evt[0] == 1 and evt[1] == 1 and evt[2] == 2 for evt in detail_events)
    detect_kwargs = calls[0][1]
    assert detect_kwargs["recursive"] is False
    assert detect_kwargs["prefer_gpu"] is False
    assert all(c[0] != "reorganize" for c in calls)


def test_drag_and_drop_accepts_drag_enter_move_and_file_parent(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    folder_a = tmp_path / "album_a"
    folder_a.mkdir()
    sample_img = folder_a / "photo.jpg"
    _make_sample_jpeg(sample_img)

    window = SortMomentsApp()
    try:
        window.show()
        qapp.processEvents()

        # No descendant widget inside SortMomentsApp should hijack drops from the main window
        hijackers = [
            (type(w).__name__, w.objectName())
            for w in window.findChildren(QWidget)
            if w.acceptDrops()
        ]
        assert hijackers == []

        # Overlay and all of its children must be transparent to mouse/drag hit-testing
        assert window.drag_overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        for child in window.drag_overlay.findChildren(QWidget):
            assert child.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            assert not child.acceptDrops()

        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(folder_a))])

        center_pt = window.rect().center().toPointF()
        enter_evt = QDragEnterEvent(
            center_pt,
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(window, enter_evt)
        assert enter_evt.isAccepted()
        assert window.drag_overlay.isVisible()

        # Overlay children must never block childAt() while overlay is visible
        title_center_in_win = window.drag_overlay.title_label.mapTo(
            window, window.drag_overlay.title_label.rect().center()
        )
        hit = window.childAt(title_center_in_win)
        assert hit is not None and not window.drag_overlay.isAncestorOf(hit) and hit is not window.drag_overlay

        move_evt = QDragMoveEvent(
            center_pt,
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(window, move_evt)
        assert move_evt.isAccepted()

        # Dropping a file inside folder_a should resolve to folder_a cleanly
        file_mime = QMimeData()
        file_mime.setUrls([QUrl.fromLocalFile(str(sample_img))])
        drop_evt = QDropEvent(
            center_pt,
            Qt.DropAction.CopyAction,
            file_mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(window, drop_evt)
        assert drop_evt.isAccepted()
        if window.main_view.scan_worker is not None:
            window.main_view.scan_worker.wait(2000)
        qapp.processEvents()
        assert Path(window.main_view.selected_folder) == folder_a
    finally:
        window.close()
        window.deleteLater()



def test_standalone_dropzone_accepts_drag_move_and_drop(qapp, tmp_path):
    from ui.widgets import DropZone

    dz = DropZone(accept_drops=True)
    folder = tmp_path / "standalone_drop"
    folder.mkdir()
    received: list[str] = []
    dz.folder_dropped.connect(received.append)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(folder))])
    pt = dz.rect().center().toPointF()

    enter_evt = QDragEnterEvent(
        pt, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(dz, enter_evt)
    assert enter_evt.isAccepted()

    move_evt = QDragMoveEvent(
        pt, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(dz, move_evt)
    assert move_evt.isAccepted()

    drop_evt = QDropEvent(
        pt, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )
    QApplication.sendEvent(dz, drop_evt)
    assert drop_evt.isAccepted()
    assert [os.path.normpath(p) for p in received] == [os.path.normpath(str(folder))]
    dz.deleteLater()


def test_sidebar_clean_navigation_without_quick_tips_clutter(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    window = SortMomentsApp()
    window.resize(1300, 850)
    window.show()
    qapp.processEvents()
    try:
        from PyQt6.QtWidgets import QLabel

        assert not hasattr(window.sidebar, "tips_card")
        texts = " ".join(lbl.text() for lbl in window.sidebar.findChildren(QLabel))
        assert "QUICK TIPS" not in texts
        assert "All People" in texts
        assert "Settings" in texts
        assert "Diagnostics & Logs" in texts
    finally:
        window.close()
        window.deleteLater()



def test_person_card_ignores_external_folder_drag(qapp, tmp_path):
    from PyQt6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PyQt6.QtGui import QDragEnterEvent, QDragMoveEvent
    from PyQt6.QtWidgets import QApplication
    from ui.widgets import PersonCard

    person_dir = tmp_path / "rename_0"
    person_dir.mkdir()
    Image.new("RGB", (40, 40), (90, 120, 200)).save(person_dir / "a.jpg")

    card = PersonCard("rename_0", str(person_dir), 1)
    card.resize(192, 232)
    qapp.processEvents()
    try:
        ext_folder = tmp_path / "external_drop"
        ext_folder.mkdir()
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(ext_folder))])
        pt = QPointF(card.width() / 2, card.height() / 2)

        enter_evt = QDragEnterEvent(
            pt.toPoint(),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(card, enter_evt)
        assert not enter_evt.isAccepted()

        move_evt = QDragMoveEvent(
            pt.toPoint(),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(card, move_evt)
        assert not move_evt.isAccepted()
    finally:
        card.deleteLater()


def test_merge_person_folders_on_disk_unique_and_duplicates(tmp_path):
    import pickle
    from ui.widgets import merge_person_folders_on_disk

    processed = tmp_path / "processed"
    src = processed / "rename_0"
    tgt = processed / "rename_1"
    src.mkdir(parents=True)
    tgt.mkdir(parents=True)

    # Identical file present in both folders -> skipped cleanly (no _2 duplicate)
    Image.new("RGB", (32, 32), (255, 0, 0)).save(src / "identical.png")
    Image.new("RGB", (32, 32), (255, 0, 0)).save(tgt / "identical.png")

    # Different-bytes file with colliding name -> kept as _2 in target
    Image.new("RGB", (32, 32), (0, 255, 0)).save(src / "shared_diff.png")
    Image.new("RGB", (32, 32), (0, 0, 255)).save(tgt / "shared_diff.png")

    # Unique file in source -> moved directly
    Image.new("RGB", (32, 32), (200, 200, 0)).save(src / "unique_src.png")

    # Representative faces in both -> keep target's existing representative face
    Image.new("RGB", (24, 24), (10, 10, 10)).save(src / "rename_0_representative_face.jpg")
    Image.new("RGB", (24, 24), (240, 240, 240)).save(tgt / "rename_1_representative_face.jpg")

    pkl_path = processed / "persons_to_originals.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(
            {
                "rename_0": ["/orig/a.jpg", "/orig/b.jpg"],
                "rename_1": ["/orig/b.jpg", "/orig/c.jpg"],
            },
            f,
        )

    stats = merge_person_folders_on_disk(str(src), str(tgt))
    assert not src.exists()
    assert tgt.is_dir()
    assert stats["moved"] == 2
    assert stats["duplicates_skipped"] == 1
    assert stats["target_count"] == 4

    tgt_names = sorted(p.name for p in tgt.iterdir())
    assert tgt_names == [
        "identical.png",
        "rename_1_representative_face.jpg",
        "shared_diff.png",
        "shared_diff_2.png",
        "unique_src.png",
    ]
    assert not (tgt / "identical_2.png").exists()

    with open(pkl_path, "rb") as f:
        mapping = pickle.load(f)
    assert "rename_0" not in mapping
    assert sorted(mapping["rename_1"]) == ["/orig/a.jpg", "/orig/b.jpg", "/orig/c.jpg"]


def test_person_card_drag_drop_merge_and_dont_ask_again(qapp, tmp_path, monkeypatch):
    import json
    from PyQt6.QtCore import QByteArray, QMimeData, QPointF, Qt
    from PyQt6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
    from PyQt6.QtWidgets import QApplication, QDialog
    import photo_organizer as po
    from ui.widgets import PERSON_MERGE_MIME, PersonCard

    cfg_path = tmp_path / "config.json"
    monkeypatch.setenv("SM_CONFIG_PATH", str(cfg_path))

    processed = tmp_path / "processed"
    p0 = processed / "rename_0"
    p1 = processed / "rename_1"
    p2 = processed / "rename_2"
    grp = processed / "all_group_photos"
    for d, color in ((p0, (255, 40, 40)), (p1, (40, 255, 40)), (p2, (40, 40, 255)), (grp, (120, 120, 120))):
        d.mkdir(parents=True)
        Image.new("RGB", (32, 32), color).save(d / f"{d.name}_img.png")

    window = SortMomentsApp()
    window.main_view.load_person_folders(str(processed))
    qapp.processEvents()
    try:
        cards = {
            card.folder_name: card
            for card in window.main_view.findChildren(PersonCard)
        }
        assert set(cards) == {"rename_0", "rename_1", "rename_2", "all_group_photos"}
        assert not cards["all_group_photos"].acceptDrops()

        def make_merge_mime(src_name: str, src_path: Path) -> QMimeData:
            mime = QMimeData()
            payload = json.dumps({"folder_name": src_name, "folder_path": str(src_path)}).encode("utf-8")
            mime.setData(PERSON_MERGE_MIME, QByteArray(payload))
            return mime

        def send_drag_sequence(target_card: PersonCard, mime: QMimeData):
            pt = QPointF(target_card.width() / 2, target_card.height() / 2)
            enter_evt = QDragEnterEvent(
                pt.toPoint(), Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
            )
            QApplication.sendEvent(target_card, enter_evt)
            move_evt = QDragMoveEvent(
                pt.toPoint(), Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
            )
            QApplication.sendEvent(target_card, move_evt)
            drop_evt = QDropEvent(
                pt, Qt.DropAction.MoveAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
            )
            QApplication.sendEvent(target_card, drop_evt)
            return enter_evt, move_evt, drop_evt

        # Dropping onto self or all_group_photos must be ignored
        e_self, _, _ = send_drag_sequence(cards["rename_0"], make_merge_mime("rename_0", p0))
        assert not e_self.isAccepted()
        e_grp, _, _ = send_drag_sequence(cards["all_group_photos"], make_merge_mime("rename_0", p0))
        assert not e_grp.isAccepted()

        # 1) Reject in confirmation dialog -> no files merged
        calls: list[bool] = []

        class RejectDialog:
            DialogCode = QDialog.DialogCode

            def __init__(self, *args, **kwargs):
                calls.append(False)

            def exec(self):
                return QDialog.DialogCode.Rejected

            @property
            def dont_ask_again(self):
                return False

        monkeypatch.setattr(po, "MergeConfirmDialog", RejectDialog)
        e1, m1, d1 = send_drag_sequence(cards["rename_1"], make_merge_mime("rename_0", p0))
        assert e1.isAccepted() and m1.isAccepted() and d1.isAccepted()
        assert len(calls) == 1
        assert p0.is_dir() and p1.is_dir()

        # 2) Accept with "Do not ask again" checked -> persists confirm_before_merge=False & merges
        class AcceptDontAskDialog:
            DialogCode = QDialog.DialogCode

            def __init__(self, *args, **kwargs):
                calls.append(True)

            def exec(self):
                return QDialog.DialogCode.Accepted

            @property
            def dont_ask_again(self):
                return True

        monkeypatch.setattr(po, "MergeConfirmDialog", AcceptDontAskDialog)
        send_drag_sequence(cards["rename_1"], make_merge_mime("rename_0", p0))
        qapp.processEvents()
        assert len(calls) == 2
        assert not p0.exists()
        assert (p1 / "rename_0_img.png").is_file()
        assert (p1 / "rename_1_img.png").is_file()
        assert window.settings_view.confirm_merge_checkbox.isChecked() is False

        persisted = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert persisted["settings"]["confirm_before_merge"] is False

        # 3) Next drag-merge skips confirmation dialog completely
        class UnexpectedDialog:
            DialogCode = QDialog.DialogCode

            def __init__(self, *args, **kwargs):
                raise AssertionError("Confirmation dialog should not open when 'Do not ask again' is saved")

        monkeypatch.setattr(po, "MergeConfirmDialog", UnexpectedDialog)
        cards = {
            card.folder_name: card
            for card in window.main_view.findChildren(PersonCard)
        }
        send_drag_sequence(cards["rename_1"], make_merge_mime("rename_2", p2))
        qapp.processEvents()
        assert not p2.exists()
        assert (p1 / "rename_2_img.png").is_file()
    finally:
        window.close()
        window.deleteLater()


def test_extract_dropped_folder_text_fallback_and_normpath(tmp_path):
    from PyQt6.QtCore import QMimeData
    from ui.widgets import extract_dropped_folder

    folder = tmp_path / "dropped_dir"
    folder.mkdir()
    img = folder / "sample.jpg"
    Image.new("RGB", (24, 24), (10, 80, 140)).save(img)

    # Plain-text local file path fallback
    mime_text_file = QMimeData()
    mime_text_file.setText(str(img))
    assert os.path.normpath(extract_dropped_folder(mime_text_file)) == os.path.normpath(str(folder))

    # Plain-text file:// URI fallback for directory
    mime_uri_dir = QMimeData()
    mime_uri_dir.setText(folder.as_uri())
    assert os.path.normpath(extract_dropped_folder(mime_uri_dir)) == os.path.normpath(str(folder))


def test_external_drop_accepts_move_only_action(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PyQt6.QtGui import QDragEnterEvent, QDropEvent
    from PyQt6.QtWidgets import QApplication

    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    folder = tmp_path / "move_only_source"
    folder.mkdir()
    img = folder / "shot.png"
    Image.new("RGB", (24, 24), (40, 120, 80)).save(img)

    window = SortMomentsApp()
    window.resize(1100, 750)
    qapp.processEvents()
    try:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(img))])
        pt = window.rect().center()

        # Simulate Explorer MoveAction-only drag (no CopyAction flag in possibleActions)
        enter_evt = QDragEnterEvent(
            pt,
            Qt.DropAction.MoveAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(window, enter_evt)
        assert enter_evt.isAccepted()
        assert enter_evt.dropAction() == Qt.DropAction.MoveAction

        drop_evt = QDropEvent(
            QPointF(pt),
            Qt.DropAction.MoveAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(window, drop_evt)
        assert drop_evt.isAccepted()
        assert os.path.normpath(window.main_view.selected_folder) == os.path.normpath(str(folder))
    finally:
        window.close()
        window.deleteLater()


def test_dropzone_admin_warning_banner_visibility(qapp, monkeypatch):
    import ui.widgets as uw

    monkeypatch.setattr(uw, "is_running_as_admin", lambda: True)
    dz_admin = uw.DropZone(accept_drops=True)
    dz_admin.resize(540, 340)
    dz_admin.show()
    qapp.processEvents()
    try:
        assert dz_admin.admin_warning_label.isVisible()
        assert "Administrator" in dz_admin.admin_warning_label.text()
    finally:
        dz_admin.close()
        dz_admin.deleteLater()

    monkeypatch.setattr(uw, "is_running_as_admin", lambda: False)
    dz_user = uw.DropZone(accept_drops=True)
    dz_user.resize(540, 340)
    dz_user.show()
    qapp.processEvents()
    try:
        assert not dz_user.admin_warning_label.isVisible()
    finally:
        dz_user.close()
        dz_user.deleteLater()


def test_rename_and_merge_update_rep_embeddings_and_cover_choice(tmp_path):
    import pickle
    from ui.widgets import merge_person_folders_on_disk, rename_person_folder_on_disk

    processed = tmp_path / "processed"
    p0 = processed / "rename_0"
    p1 = processed / "rename_1"
    p0.mkdir(parents=True)
    p1.mkdir(parents=True)

    # Distinct solid PNGs saved as rep faces (using PNG inside .png/.jpg distinction or checking dimensions/bytes)
    Image.new("RGB", (32, 32), (240, 20, 20)).save(p0 / "rename_0_representative_face.png")
    Image.new("RGB", (48, 48), (20, 40, 240)).save(p1 / "rename_1_representative_face.png")
    Image.new("RGB", (24, 24), (100, 100, 100)).save(p0 / "a.png")
    Image.new("RGB", (24, 24), (180, 180, 180)).save(p1 / "b.png")

    with open(processed / "persons_to_originals.pkl", "wb") as f:
        pickle.dump({"rename_0": ["/o/a.png"], "rename_1": ["/o/b.png"]}, f)
    with open(processed / "person_rep_embeddings.pkl", "wb") as f:
        pickle.dump({"rename_0": [1.0, 0.0], "rename_1": [0.0, 1.0]}, f)

    new_p0_path, new_p0_name = rename_person_folder_on_disk(str(p0), "rename_0", "Alice")
    assert new_p0_name == "Alice"
    with open(processed / "person_rep_embeddings.pkl", "rb") as f:
        emb_after_rename = pickle.load(f)
    assert "rename_0" not in emb_after_rename
    assert emb_after_rename["Alice"] == [1.0, 0.0]

    # Merge rename_1 into Alice keeping SOURCE (rename_1's) cover photo and embedding
    merge_person_folders_on_disk(str(p1), new_p0_path, keep_rep="source")
    kept_rep = Path(new_p0_path) / "Alice_representative_face.png"
    assert kept_rep.is_file()
    assert Image.open(kept_rep).size == (48, 48)
    with open(processed / "person_rep_embeddings.pkl", "rb") as f:
        emb_after_merge = pickle.load(f)
    assert "rename_1" not in emb_after_merge
    assert emb_after_merge["Alice"] == [0.0, 1.0]


def test_merge_suggestion_pair_render_dismiss_and_cover_merge(qapp, tmp_path, monkeypatch):
    import pickle
    from PyQt6.QtWidgets import QDialog
    import photo_organizer as po
    from ui.dialogs import MergeConfirmDialog
    from ui.widgets import MergeSuggestionPairWidget, PersonCard

    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    processed = tmp_path / "processed"
    p0 = processed / "rename_0"
    p1 = processed / "rename_1"
    p2 = processed / "rename_2"
    for d in (p0, p1, p2):
        d.mkdir(parents=True)

    Image.new("RGB", (30, 30), (200, 50, 50)).save(p0 / "rename_0_representative_face.png")
    Image.new("RGB", (44, 44), (50, 80, 220)).save(p1 / "rename_1_representative_face.png")
    Image.new("RGB", (28, 28), (60, 180, 60)).save(p2 / "rename_2_representative_face.png")

    for i in range(3):
        Image.new("RGB", (20, 20), (200, i * 20, 40)).save(p0 / f"p0_{i}.png")
    for i in range(2):
        Image.new("RGB", (20, 20), (40, i * 20, 200)).save(p1 / f"p1_{i}.png")
    Image.new("RGB", (20, 20), (40, 200, 40)).save(p2 / "p2_0.png")

    # rename_0 and rename_1 cosine ~ 0.92 (>99% match), rename_2 orthogonal (<10%)
    with open(processed / "person_rep_embeddings.pkl", "wb") as f:
        pickle.dump(
            {
                "rename_0": [1.0, 0.0, 0.0],
                "rename_1": [0.92, 0.3919, 0.0],
                "rename_2": [0.0, 0.0, 1.0],
            },
            f,
        )

    win = SortMomentsApp()
    win.main_view.load_person_folders(str(processed))
    qapp.processEvents()
    try:
        pairs = win.main_view.findChildren(MergeSuggestionPairWidget)
        assert len(pairs) == 1
        pair = pairs[0]
        assert pair.left_card.folder_name == "rename_0"
        assert pair.right_card.folder_name == "rename_1"
        assert pair.left_card.property("mergeSuggest") == "right"
        assert pair.right_card.property("mergeSuggest") == "left"
        assert pair.left_card.thumb_canvas._match_badge_text == ""
        assert pair.right_card.thumb_canvas._match_badge_text == ""
        assert "match" in pair.match_label.text()
        assert pair.similarity_pct > 80.0

        # Real MergeConfirmDialog allows choosing source cover image
        real_dlg = MergeConfirmDialog("Person 1", str(p1), 2, "Person 0", str(p0), 3, similarity_pct=pair.similarity_pct)
        assert real_dlg.selected_cover == "target"
        real_dlg.set_selected_cover("source")
        assert real_dlg.selected_cover == "source"
        real_dlg.deleteLater()

        # Dismissing pair removes pairing and renders standalone PersonCards cleanly
        pair.dismiss_btn.click()
        qapp.processEvents()
        assert len(win.main_view.findChildren(MergeSuggestionPairWidget)) == 0
        assert len(win.main_view.findChildren(PersonCard)) == 3

        # Re-enable suggestions & merge via suggested pair picking source cover
        win.main_view.dismissed_merge_pairs.clear()
        win.main_view._render_filtered_cards()
        qapp.processEvents()
        pair = win.main_view.findChildren(MergeSuggestionPairWidget)[0]
        # Hide window/pair so handle_merge_request finalizes synchronously without waiting on Qt timer loop
        pair.hide()

        class PickSourceCoverDlg:
            DialogCode = QDialog.DialogCode

            def __init__(self, *args, **kwargs):
                pass

            def exec(self):
                return QDialog.DialogCode.Accepted

            @property
            def selected_cover(self):
                return "source"

            @property
            def dont_ask_again(self):
                return False

        monkeypatch.setattr(po, "MergeConfirmDialog", PickSourceCoverDlg)
        pair.merge_btn.click()
        qapp.processEvents()

        assert not p1.exists()
        assert (p0 / "rename_0_representative_face.png").is_file()
        assert Image.open(p0 / "rename_0_representative_face.png").size == (44, 44)
        assert len(win.main_view.findChildren(MergeSuggestionPairWidget)) == 0
    finally:
        win.close()
        win.deleteLater()


def test_brand_icons_are_transparent_and_borderless(qapp):
    import struct
    from PIL import Image
    import photo_organizer as po

    root = Path(po.__file__).resolve().parent
    svg_text = (root / "logo.svg").read_text(encoding="utf-8")
    assert "<svg " in svg_text and "<circle " in svg_text

    png = Image.open(root / "logo.png").convert("RGBA")
    assert png.width == png.height >= 256
    for pt in ((0, 0), (png.width - 1, 0), (0, png.height - 1), (png.width - 1, png.height - 1)):
        assert png.getpixel(pt)[3] == 0

    ico_raw = (root / "logo.ico").read_bytes()
    _, ico_type, count = struct.unpack("<HHH", ico_raw[:6])
    assert ico_type == 1 and count >= 6
    assert (root / "logo.icns").exists()
    icns = Image.open(root / "logo.icns").convert("RGBA")
    assert icns.getpixel((0, 0))[3] == 0

    loaded = po._load_app_icon()
    assert not loaded.isNull()


def test_ui_craft_refinements(qapp, tmp_path, monkeypatch):
    from sortmoments.model_packs import MODEL_PACKS
    from ui.dialogs import ModelSwitcherDialog
    from ui.widgets import LiveProgressStrip

    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    folder = tmp_path / "album"
    folder.mkdir()
    _make_sample_jpeg(folder / "photo_1.jpg")

    window = SortMomentsApp()
    window.resize(1300, 850)
    window.show()
    qapp.processEvents()
    try:
        window.set_folder(str(folder))
        if window.main_view.scan_worker is not None:
            window.main_view.scan_worker.wait(2000)
        qapp.processEvents()
        # Before results exist, merge slider & gallery header stay hidden and placeholder is visible
        assert not window.main_view.gallery_header_widget.isVisible()
        assert window.main_view.placeholder_label.isVisible()
        assert window.main_view.placeholder_label.alignment() & Qt.AlignmentFlag.AlignCenter

        # Min window 1100x750: Settings header and card column never exceed viewport width
        window.resize(1100, 750)
        window.show_settings()
        qapp.processEvents()
        sv = window.settings_view
        assert sv.width() <= 1100 - window.sidebar.width()
        assert sv.reset_btn.mapTo(sv, sv.reset_btn.rect().bottomRight()).x() <= sv.width()

        # Compact gallery header & merge threshold pill never stretch into empty slack
        mv = window.main_view
        window.show_main()
        mv.empty_container.setVisible(False)
        mv.workspace_container.setVisible(True)
        mv.gallery_header_widget.setVisible(True)
        mv.gallery_controls_widget.setVisible(True)
        for w_size, h_size in ((1440, 900), (1100, 750)):
            window.resize(w_size, h_size)
            qapp.processEvents()
            assert mv.merge_threshold_pill.width() <= mv.merge_threshold_pill.sizeHint().width() + 4
            assert sv.similarity_value_pill.width() <= sv.similarity_value_pill.sizeHint().width() + 4
            assert sv.merge_threshold_value_pill.width() <= sv.merge_threshold_value_pill.sizeHint().width() + 4
            assert mv.gallery_hint.mapTo(mv, mv.gallery_hint.rect().bottomRight()).x() <= mv.width()
    finally:
        window.close()
        window.deleteLater()

    # FolderView Rename button focuses & selects unchanged input instead of silent no-op
    p0 = tmp_path / "rename_0"
    p0.mkdir()
    _make_sample_jpeg(p0 / "shot.jpg")
    fv = FolderView()
    fv.load_folder(str(p0), "rename_0")
    fv.show()
    qapp.processEvents()
    try:
        fv.rename_btn.click()
        qapp.processEvents()
        assert fv.name_input.hasSelectedText()
        assert fv.name_input.selectedText() == "Person 0"
    finally:
        fv.thread_pool.waitForDone(2000)
        fv.close()
        fv.deleteLater()

    # LiveProgressStrip hides bar once completed
    strip = LiveProgressStrip()
    strip.start_run()
    assert not strip.progress_bar.isHidden()
    strip.set_completed("Organized into 2 people (5 faces)")
    assert strip.progress_bar.isHidden()
    strip.deleteLater()

    # ModelSwitcherDialog shows neutral Done when unchanged, Switch when changing
    root_dir = tmp_path / "models"
    for name in ("buffalo_l", "antelopev2"):
        pdir = root_dir / name
        pdir.mkdir(parents=True)
        (pdir / MODEL_PACKS[name]["det_file"]).write_bytes(b"det")
        (pdir / MODEL_PACKS[name]["rec_file"]).write_bytes(b"rec")
    dlg = ModelSwitcherDialog(current_model="buffalo_l", target_root=str(root_dir))
    try:
        assert dlg.primary_btn.text() == "Done"
        assert dlg.primary_btn.property("variant") == "secondary"
        dlg._select_model("antelopev2")
        assert dlg.primary_btn.text() == "Switch to antelopev2"
        assert dlg.primary_btn.property("variant") == "primary"
    finally:
        dlg.close()
        dlg.deleteLater()





