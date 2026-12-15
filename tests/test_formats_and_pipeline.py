import math
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from sortmoments import DetectedFace
from sortmoments.formats import (
    EXCLUDED_DIRS,
    IMAGE_EXTENSIONS,
    copy_unique,
    iter_image_files,
    load_image_bgr,
    load_image_rgb,
    register_optional_image_plugins,
    save_image_bgr,
    scan_folder_summary,
)
from sortmoments.pipeline import (
    detect_and_embed_faces,
    initialize_face_analyzer,
    reorganize_by_person,
    resolve_insightface_root,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_TEST_ROOT = REPO_ROOT / "_local_test"


def _write_sharp_face_png(path: Path, *, face_count: int = 1, color_hint: int = 0) -> None:
    """Create a crisp PNG containing ``face_count`` synthetic face squares."""
    width = max(80, face_count * 45 + 20)
    image = np.full((80, width, 3), 240, dtype=np.uint8)
    for idx in range(face_count):
        x = 10 + idx * 45
        cv2.rectangle(image, (x, 10), (x + 30, 40), (20, 20, 20), -1)
        cv2.rectangle(image, (x + 6, 16), (x + 24, 34), (200, 200, 200), 2)
    # Encode deterministic test metadata in the corner pixel (BGR -> RGB[0,0,0] is BGR[0,0,2])
    image[0, 0] = (color_hint, face_count, face_count)
    save_image_bgr(path, image)


class _DeterministicMarkerDetector:
    """Test detector reading the corner marker so runs are fast and deterministic."""

    def get(self, image_rgb):
        hint = int(image_rgb[0, 0, 2])
        count = int(image_rgb[0, 0, 1])
        if count == 0 or count > 10:
            return []
        faces = []
        for idx in range(count):
            x = 10 + idx * 45
            # Make distinct embeddings per (hint, idx)
            emb = np.zeros(4, dtype=np.float32)
            emb[(hint + idx) % 4] = 1.0
            faces.append(
                DetectedFace(
                    bbox=[x, 10, x + 30, 40],
                    det_score=0.99,
                    embedding=emb,
                )
            )
        return faces


class FormatsAndPipelineTests(unittest.TestCase):
    def test_register_optional_plugins_idempotent_and_handles_missing(self):
        first = register_optional_image_plugins()
        second = register_optional_image_plugins()
        self.assertEqual(first, second)
        self.assertIn("pillow_heif", first)
        self.assertIn("pillow_jxl", first)

        with patch.dict(sys.modules, {"pillow_heif": None, "pillow_jxl": None}):
            missing = register_optional_image_plugins()
        self.assertEqual(missing, {"pillow_heif": False, "pillow_jxl": False})

    def test_iter_image_files_recursive_vs_non_recursive_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b_root.jpg").write_bytes(b"x")
            (root / "a_root.heic").write_bytes(b"x")
            (root / "notes.txt").write_text("ignore", encoding="utf-8")
            (root / "rename_0_representative_face.jpg").write_bytes(b"skip")

            nested = root / "Trip_Day1" / "Sub"
            nested.mkdir(parents=True)
            (nested / "nested.jxl").write_bytes(b"x")
            (nested / "nested2.webp").write_bytes(b"x")

            for excluded_name in (*EXCLUDED_DIRS, ".hidden_dir"):
                ex_dir = root / excluded_name
                ex_dir.mkdir(exist_ok=True)
                (ex_dir / "ignored.jpg").write_bytes(b"x")

            rec_files = iter_image_files(root, recursive=True)
            self.assertEqual(
                [p.name for p in rec_files],
                ["a_root.heic", "b_root.jpg", "nested.jxl", "nested2.webp"],
            )

            non_rec_files = iter_image_files(root, recursive=False)
            self.assertEqual(
                [p.name for p in non_rec_files],
                ["a_root.heic", "b_root.jpg"],
            )

            summary_rec = scan_folder_summary(root, recursive=True)
            self.assertEqual(summary_rec["total_images"], 4)
            self.assertEqual(summary_rec["root_images"], 2)
            self.assertEqual(summary_rec["subfolder_images"], 2)
            self.assertEqual(summary_rec["subfolder_count"], 1)
            self.assertEqual(summary_rec["unsupported_count"], 1)
            self.assertEqual(
                summary_rec["by_extension"],
                {".heic": 1, ".jpg": 1, ".jxl": 1, ".webp": 1},
            )

            summary_top = scan_folder_summary(root, recursive=False)
            self.assertEqual(summary_top["total_images"], 2)
            self.assertEqual(summary_top["subfolder_images"], 0)
            self.assertEqual(summary_top["subfolder_count"], 0)

    def test_real_nested_fixtures(self):
        nested_only = LOCAL_TEST_ROOT / "repro_issue6_nested_only"
        if nested_only.is_dir():
            self.assertEqual(len(iter_image_files(nested_only, recursive=True)), 6)
            self.assertEqual(len(iter_image_files(nested_only, recursive=False)), 0)
            summary = scan_folder_summary(nested_only, recursive=True)
            self.assertEqual(summary["total_images"], 6)
            self.assertEqual(summary["root_images"], 0)
            self.assertEqual(summary["subfolder_images"], 6)
            self.assertEqual(summary["subfolder_count"], 2)

        root_and_nested = LOCAL_TEST_ROOT / "repro_issue6_root_and_nested"
        if root_and_nested.is_dir():
            self.assertEqual(len(iter_image_files(root_and_nested, recursive=True)), 6)
            self.assertEqual(len(iter_image_files(root_and_nested, recursive=False)), 2)

    def test_unicode_paths_exif_rotation_and_webp_heic_jxl_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            unicode_dir = Path(tmp) / "café_日本語"
            unicode_dir.mkdir()

            # 1) EXIF-rotated JPEG under Unicode path
            arr = np.zeros((20, 40, 3), dtype=np.uint8)
            arr[:, :20] = [255, 0, 0]  # red on left -> becomes top after 90 CW transpose
            arr[:, 20:] = [0, 0, 255]  # blue on right -> becomes bottom
            pil_img = Image.fromarray(arr)
            exif = pil_img.getexif()
            exif[0x0112] = 6  # Rotate 90 CW
            rotated_path = unicode_dir / "テスト_rotated.jpg"
            pil_img.save(rotated_path, format="JPEG", exif=exif.tobytes(), quality=95)

            rgb = load_image_rgb(rotated_path)
            self.assertIsNotNone(rgb)
            self.assertEqual(rgb.shape, (40, 20, 3))
            self.assertGreater(int(rgb[2, 2, 0]), 200)
            self.assertGreater(int(rgb[37, 2, 2]), 200)

            # 2) Unicode BGR save + load + downsample
            bgr_src = np.full((300, 600, 3), (10, 120, 220), dtype=np.uint8)
            unicode_webp = unicode_dir / "テスト_image.webp"
            self.assertTrue(save_image_bgr(unicode_webp, bgr_src))
            processed, original, scale = load_image_bgr(unicode_webp, max_size=300)
            self.assertIsNotNone(processed)
            self.assertEqual(original.shape, (300, 600, 3))
            self.assertEqual(processed.shape, (150, 300, 3))
            self.assertAlmostEqual(scale, 0.5)

            # 3) Real HEIC + JXL fixtures copied under Unicode paths
            formats_fixture = LOCAL_TEST_ROOT / "repro_issue3_5_formats"
            if formats_fixture.is_dir():
                for sample_name in ("sample_1.jpg", "iphone_1.heic", "modern_1.jxl"):
                    copied = unicode_dir / f"テスト_{sample_name}"
                    shutil.copy2(formats_fixture / sample_name, copied)
                    loaded = load_image_rgb(copied)
                    self.assertIsNotNone(loaded, f"Failed to load {copied.name}")
                    self.assertEqual(loaded.ndim, 3)
                    self.assertEqual(loaded.shape[2], 3)

    def test_detect_and_embed_heic_jxl_unicode_saves_jpg_crops_and_reports_progress(self):
        formats_fixture = LOCAL_TEST_ROOT / "repro_issue3_5_formats"
        if not formats_fixture.is_dir():
            self.skipTest("repro_issue3_5_formats fixture missing")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "café_日本語"
            root.mkdir()
            for fname in ("sample_1.jpg", "iphone_1.heic", "modern_1.jxl"):
                shutil.copy2(formats_fixture / fname, root / fname)
            # Also add a photo with 0 faces to ensure progress callback still fires for it
            blank_png = root / "empty.png"
            save_image_bgr(blank_png, np.full((64, 64, 3), 128, dtype=np.uint8))

            class _NonBlankDetector:
                def get(self, image_rgb):
                    # Return 0 faces on blank 64x64 image, 1 face on real photos
                    if image_rgb.shape[:2] == (64, 64):
                        return []
                    return [
                        DetectedFace(
                            bbox=[20, 20, 220, 220],
                            det_score=0.98,
                            embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                        )
                    ]

            progress_events = []
            intermediate = Path(tmp) / "face_detection_output"
            embeddings = detect_and_embed_faces(
                str(root),
                str(intermediate),
                min_face_size=10,
                blur_threshold=0,
                batch_size=2,
                max_workers=2,
                face_model=_NonBlankDetector(),
                progress_callback=lambda cur, tot, msg: progress_events.append((cur, tot, msg)),
            )

            self.assertEqual(len(embeddings), 3)
            for face_path in embeddings:
                self.assertTrue(face_path.endswith(".jpg"))
                self.assertTrue(Path(face_path).is_file())
            self.assertEqual([e[0] for e in progress_events], [1, 2, 3, 4])
            self.assertTrue(all(e[1] == 4 for e in progress_events))

    def test_duplicate_basenames_preserved_deterministically_and_3plus_group_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            root = workspace / "photos"
            sub_a = root / "SubA"
            sub_b = root / "SubB"
            sub_a.mkdir(parents=True)
            sub_b.mkdir(parents=True)

            # Duplicate basenames across subfolders (both person 0 -> color_hint=0)
            _write_sharp_face_png(sub_a / "IMG_0001.png", face_count=1, color_hint=0)
            _write_sharp_face_png(sub_b / "IMG_0001.png", face_count=1, color_hint=0)

            # Exactly 2 faces -> must NOT enter all_group_photos
            _write_sharp_face_png(root / "pair_two.png", face_count=2, color_hint=1)

            # Exactly 3 faces -> MUST enter all_group_photos (3+ rule)
            _write_sharp_face_png(root / "trio_three.png", face_count=3, color_hint=0)

            detector = _DeterministicMarkerDetector()

            run_outputs = []
            for run_idx in range(2):
                work_dir = workspace / f"work_{run_idx}"
                out_dir = workspace / f"out_{run_idx}"
                detect_and_embed_faces(
                    str(root),
                    str(work_dir),
                    min_face_size=10,
                    min_face_ratio=0.001,
                    foreground_ratio_threshold=0.01,
                    blur_threshold=0,
                    batch_size=2,
                    max_workers=2,
                    face_model=detector,
                )
                persons, processed_folder = reorganize_by_person(
                    str(work_dir),
                    input_folder=str(root),
                    similarity_threshold=0.8,
                    final_output_folder=str(out_dir),
                )
                run_outputs.append((persons, Path(processed_folder)))

            (persons_1, out_1), (persons_2, out_2) = run_outputs
            # Deterministic person folder assignment and rename_X order across repeated runs
            self.assertEqual(persons_1, persons_2)
            self.assertEqual(list(persons_1.keys()), list(persons_2.keys()))

            # Locate the rename_X folder that received SubA/IMG_0001.png and SubB/IMG_0001.png
            matching_pids = [
                pid for pid, paths in persons_1.items() if any("IMG_0001.png" in p for p in paths)
            ]
            self.assertEqual(len(matching_pids), 1)
            person_dir = out_1 / matching_pids[0]
            self.assertTrue((person_dir / "IMG_0001.png").is_file())
            self.assertTrue((person_dir / "IMG_0001_2.png").is_file())

            # 3 faces enters all_group_photos; 2 faces does not
            group_dir = out_1 / "all_group_photos"
            self.assertTrue((group_dir / "trio_three.png").is_file())
            self.assertFalse((group_dir / "pair_two.png").is_file())
            self.assertIn("3 or more faces", (group_dir / "README.txt").read_text(encoding="utf-8"))
            self.assertIn("3 or more faces", (out_1 / "README.txt").read_text(encoding="utf-8"))
            self.assertTrue((out_1 / "person_rep_embeddings.pkl").is_file())

    def test_copy_unique_does_not_overwrite_and_handles_same_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_a = root / "a" / "photo.jpg"
            src_b = root / "b" / "photo.jpg"
            src_c = root / "c" / "photo.jpg"
            src_a.parent.mkdir()
            src_b.parent.mkdir()
            src_c.parent.mkdir()
            src_a.write_bytes(b"aaa")
            src_b.write_bytes(b"bbb")
            src_c.write_bytes(b"ccc")

            dest = root / "dest"
            p1 = copy_unique(src_a, dest)
            p2 = copy_unique(src_b, dest)
            p3 = copy_unique(src_c, dest)
            p1_same = copy_unique(p1, dest)

            self.assertEqual(p1.name, "photo.jpg")
            self.assertEqual(p2.name, "photo_2.jpg")
            self.assertEqual(p3.name, "photo_3.jpg")
            self.assertEqual(p1_same, p1)
            self.assertEqual(p1.read_bytes(), b"aaa")
            self.assertEqual(p2.read_bytes(), b"bbb")
            self.assertEqual(p3.read_bytes(), b"ccc")

    def test_stop_event_cooperative_cancellation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(4):
                _write_sharp_face_png(root / f"img_{idx}.png", face_count=1, color_hint=0)

            # Pre-set cancellation
            pre_stop = threading.Event()
            pre_stop.set()
            res_pre = detect_and_embed_faces(
                str(root),
                str(root / "work_pre"),
                face_model=_DeterministicMarkerDetector(),
                stop_event=pre_stop,
            )
            self.assertEqual(res_pre, {})

            # Mid-run cancellation triggered after first image
            mid_stop = threading.Event()
            seen = []

            def on_progress(cur, tot, msg):
                seen.append(cur)
                if cur == 1:
                    mid_stop.set()

            res_mid = detect_and_embed_faces(
                str(root),
                str(root / "work_mid"),
                min_face_size=10,
                blur_threshold=0,
                batch_size=1,
                max_workers=1,
                face_model=_DeterministicMarkerDetector(),
                progress_callback=on_progress,
                stop_event=mid_stop,
            )
            self.assertEqual(seen, [1])
            self.assertEqual(len(res_mid), 1)

            # Grouping also respects stop_event
            persons, out_folder = reorganize_by_person(
                str(root / "work_mid"),
                input_folder=str(root),
                stop_event=mid_stop,
            )
            self.assertEqual(persons, {})
            self.assertEqual(out_folder, "")

    def test_resolve_insightface_root_standard_legacy_and_unbundled(self):
        self.assertIsNone(resolve_insightface_root("buffalo_l"))

        with tempfile.TemporaryDirectory() as tmp:
            meipass = Path(tmp)

            # Standard insightface_models/models/buffalo_l layout
            std_dir = meipass / "insightface_models" / "models" / "buffalo_l"
            std_dir.mkdir(parents=True)
            (std_dir / "det_10g.onnx").write_bytes(b"onnx")

            with patch.object(sys, "_MEIPASS", str(meipass), create=True):
                resolved_std = resolve_insightface_root("buffalo_l")
                self.assertEqual(
                    Path(resolved_std).resolve(),
                    (meipass / "insightface_models").resolve(),
                )

                # Verify initialize_face_analyzer passes root=resolved_std
                created_calls = []

                class _FakeFaceAnalysis:
                    def __init__(self, **kwargs):
                        created_calls.append(kwargs)

                    def prepare(self, **kwargs):
                        pass

                fake_app_mod = types.ModuleType("insightface.app")
                fake_app_mod.FaceAnalysis = _FakeFaceAnalysis
                fake_if_mod = types.ModuleType("insightface")
                fake_if_mod.app = fake_app_mod

                with patch.dict(
                    sys.modules,
                    {"insightface": fake_if_mod, "insightface.app": fake_app_mod},
                ):
                    initialize_face_analyzer(prefer_gpu=False, model_name="buffalo_l")

                self.assertEqual(created_calls[0]["name"], "buffalo_l")
                self.assertEqual(
                    Path(created_calls[0]["root"]).resolve(),
                    (meipass / "insightface_models").resolve(),
                )

            # Legacy insightface_models/buffalo_l/*.onnx layout
            shutil.rmtree(meipass / "insightface_models")
            legacy_dir = meipass / "insightface_models" / "buffalo_l"
            legacy_dir.mkdir(parents=True)
            (legacy_dir / "det_10g.onnx").write_bytes(b"onnx")

            with patch.object(sys, "_MEIPASS", str(meipass), create=True):
                resolved_legacy = resolve_insightface_root("buffalo_l")
                self.assertIsNotNone(resolved_legacy)
                self.assertEqual(Path(resolved_legacy).resolve(), legacy_dir.resolve())

                legacy_calls = []

                class _FakeLegacyFaceAnalysis:
                    def __init__(self, **kwargs):
                        legacy_calls.append(kwargs)

                    def prepare(self, **kwargs):
                        pass

                fake_app_mod = types.ModuleType("insightface.app")
                fake_app_mod.FaceAnalysis = _FakeLegacyFaceAnalysis
                fake_if_mod = types.ModuleType("insightface")
                fake_if_mod.app = fake_app_mod

                with patch.dict(
                    sys.modules,
                    {"insightface": fake_if_mod, "insightface.app": fake_app_mod},
                ):
                    initialize_face_analyzer(prefer_gpu=False, model_name="buffalo_l")

                self.assertEqual(Path(legacy_calls[0]["name"]).resolve(), legacy_dir.resolve())

    def test_face_similarity_scoring_and_disjoint_merge_suggestions(self):
        from sortmoments.pipeline import compute_merge_suggestions, face_cosine_to_match_pct

        self.assertLess(face_cosine_to_match_pct(0.20), 40.0)
        self.assertGreater(face_cosine_to_match_pct(0.45), 80.0)
        self.assertEqual(face_cosine_to_match_pct(0.996), 100.0)

        v_base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # cos = 0.85 -> ~99% match; cos = 0.60 -> ~98% match; cos = 0.15 -> ~22% match
        v_close = np.array([0.85, np.sqrt(1 - 0.85**2), 0.0, 0.0], dtype=np.float32)
        v_mid = np.array([0.60, 0.0, np.sqrt(1 - 0.60**2), 0.0], dtype=np.float32)
        v_far = np.array([0.15, 0.0, 0.0, np.sqrt(1 - 0.15**2)], dtype=np.float32)

        embs = {
            "rename_0": v_base.tolist(),
            "rename_1": v_close.tolist(),
            "rename_2": v_mid.tolist(),
            "rename_3": v_far.tolist(),
            "all_group_photos": v_base.tolist(),
        }
        counts = {"rename_0": 2, "rename_1": 9, "rename_2": 5, "rename_3": 4, "all_group_photos": 3}

        suggestions = compute_merge_suggestions(
            embs, min_similarity_pct=80.0, folder_counts=counts
        )
        # Expect only 1 greedy disjoint pair: rename_1 (count=9, left) <-> rename_0 (count=2, right), never all_group_photos
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]["left"], "rename_1")
        self.assertEqual(suggestions[0]["right"], "rename_0")
        self.assertGreater(suggestions[0]["similarity_pct"], 80.0)

        # Dismissing rename_0<->rename_1 allows rename_2<->rename_0 to surface next
        after_dismiss = compute_merge_suggestions(
            embs,
            min_similarity_pct=80.0,
            folder_counts=counts,
            dismissed_pairs={("rename_0", "rename_1")},
        )
        self.assertEqual(len(after_dismiss), 1)
        self.assertEqual(after_dismiss[0]["left"], "rename_2")
        self.assertEqual(after_dismiss[0]["right"], "rename_0")

    def test_filter_faces_inner_sharpness_and_election_floors(self):
        from sortmoments.pipeline import filter_faces

        img = np.full((360, 480, 3), 120, dtype=np.uint8)
        # 1) Genuine crisp textured face box [20, 20, 140, 140]
        for y in range(20, 140, 2):
            img[y, 20:140] = 220 if (y // 2) % 2 == 0 else 40
        for x in range(20, 140, 2):
            img[20:140, x] = (img[20:140, x].astype(np.int32) + (60 if (x // 2) % 2 == 0 else -60)).clip(0, 255).astype(np.uint8)

        # 2) Out-of-focus bokeh face [170, 20, 290, 140]: crisp outer 15% rim, smooth inner 60%
        cv2.rectangle(img, (170, 20), (290, 140), (255, 255, 255), 3)
        cv2.rectangle(img, (176, 26), (284, 134), (10, 10, 10), 3)
        img[38:122, 188:272] = 130

        # 3) Dark / low-confidence blob [320, 20, 440, 140]
        img[20:140, 320:440] = 5

        crisp = DetectedFace(bbox=[20, 20, 140, 140], det_score=0.88, embedding=np.ones(4, dtype=np.float32))
        bokeh = DetectedFace(bbox=[170, 20, 290, 140], det_score=0.92, embedding=np.ones(4, dtype=np.float32))
        low_det = DetectedFace(bbox=[320, 20, 440, 140], det_score=0.58, embedding=np.ones(4, dtype=np.float32))

        # Force election via high min_face_ratio: crisp must be elected, bokeh + low_det rejected
        elected = filter_faces(
            [crisp, bokeh, low_det],
            img,
            360 * 480,
            min_face_size=50,
            min_confidence=0.70,
            min_face_ratio=0.90,
            foreground_ratio_threshold=0.05,
            blur_threshold=50.0,
        )
        self.assertEqual(len(elected), 1)
        self.assertEqual(elected[0]["bbox"].tolist(), [20, 20, 140, 140])
        self.assertTrue(elected[0].get("elected"))

        # Image with ONLY bokeh/dark/low-det junk must yield 0 elected faces
        rejected = filter_faces(
            [bokeh, low_det],
            img,
            360 * 480,
            min_face_size=50,
            min_confidence=0.70,
            min_face_ratio=0.005,
            foreground_ratio_threshold=0.05,
            blur_threshold=50.0,
        )
        self.assertEqual(rejected, [])

    def test_reorganize_selects_clear_centroid_aligned_representative_face(self):
        import pickle
        from sortmoments.checkpoint import DetectionCheckpoint

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos_dir = root / "photos"
            photos_dir.mkdir()
            work_dir = root / "work"
            work_dir.mkdir()
            out_dir = root / "out"

            img_paths = []
            for idx in range(3):
                p = photos_dir / f"p_{idx}.jpg"
                _write_sharp_face_png(p, face_count=1, color_hint=idx)
                img_paths.append(p)

            base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            # Outlier profile still in cluster (cos=0.55), extreme blur=900 & huge area
            emb_outlier = np.array([0.55, math.sqrt(1.0 - 0.55**2), 0.0, 0.0], dtype=np.float32)
            # Crisp centroid-aligned frontal portrait
            emb_good = np.array([0.99, math.sqrt(1.0 - 0.99**2), 0.0, 0.0], dtype=np.float32)

            ckpt = DetectionCheckpoint(
                work_dir, settings_hash="rep_test", total_images=3, input_folder=str(photos_dir), resume=False
            )
            ckpt.record_batch(
                [(str(p), p.stat().st_size, p.stat().st_mtime_ns, 1, "ok") for p in img_paths],
                [
                    (str(img_paths[0]), 0, 10.0, 10.0, 210.0, 410.0, 80000.0, 900.0, 0.72, emb_outlier.tobytes(), ""),
                    (str(img_paths[1]), 0, 10.0, 10.0, 130.0, 150.0, 16800.0, 145.0, 0.96, emb_good.tobytes(), ""),
                    (str(img_paths[2]), 0, 10.0, 10.0, 130.0, 150.0, 16800.0, 25.0, 0.68, base.tobytes(), ""),
                ],
            )
            ckpt.mark_completed()
            ckpt.close()

            persons, processed_folder = reorganize_by_person(
                str(work_dir),
                input_folder=str(photos_dir),
                final_output_folder=str(out_dir),
                similarity_threshold=0.50,
            )
            self.assertEqual(len(persons), 1)
            with open(Path(processed_folder) / "person_rep_embeddings.pkl", "rb") as fh:
                rep_map = pickle.load(fh)
            rep_emb = np.asarray(rep_map["rename_0"], dtype=np.float32)
            self.assertGreater(float(np.dot(rep_emb, emb_good)), 0.999)

    def test_filter_faces_smooth_skin_tenengrad_and_frontality_rep(self):
        import pickle
        from sortmoments.checkpoint import DetectionCheckpoint
        from sortmoments.fast_inference import FastFace
        from sortmoments.pipeline import (
            _calculate_face_frontality,
            _calculate_face_quality_metrics,
            _select_rep_face,
            filter_faces,
        )

        img = np.full((500, 600, 3), 140, dtype=np.uint8)
        # 1) Smooth-skin crisp portrait [20, 20, 140, 140]: inner_lap in [20, 50) but inner_ten >= 750
        smooth_patch = np.tile(np.linspace(110, 175, 120, dtype=np.uint8)[None, :], (120, 1))
        smooth_patch[40:50, 25:95] = 70
        smooth_patch[50:60, 25:95] = 190
        smooth_patch = cv2.GaussianBlur(smooth_patch, (5, 5), 1.3)
        img[20:140, 20:140] = np.stack([smooth_patch] * 3, axis=-1)
        s_lap, s_ten, _ = _calculate_face_quality_metrics(img[20:140, 20:140])
        self.assertGreaterEqual(s_lap, 20.0)
        self.assertLess(s_lap, 50.0)
        self.assertGreaterEqual(s_ten, 750.0)

        # 2) Soft smooth bokeh blob [170, 20, 290, 140]: inner_lap < 20 -> rejected
        patch100 = np.tile(np.linspace(110, 175, 100, dtype=np.uint8)[None, :], (100, 1))
        patch100[32:42, 20:80] = 65
        patch100[42:52, 20:80] = 195
        soft_patch = np.stack([cv2.GaussianBlur(patch100, (7, 7), 1.8)] * 3, axis=-1)
        b_lap, _, _ = _calculate_face_quality_metrics(soft_patch)
        self.assertLess(b_lap, 20.0)
        img[20:120, 170:270] = soft_patch

        # 3) Deep bokeh blur [310, 20, 430, 140]: low lap and low ten (< 550)
        bokeh_patch = cv2.GaussianBlur(img[20:140, 20:140], (31, 31), 10.0)
        img[20:140, 310:430] = bokeh_patch

        # 4) Sharp patch below min_confidence (0.64 < 0.70): must be rejected honestly (no low-det bypass)
        img[200:360, 20:180] = 140
        for y in range(200, 360, 2):
            img[y, 20:180] = 210 if (y // 2) % 2 == 0 else 50
        for x in range(20, 180, 2):
            img[200:360, x] = (img[200:360, x].astype(np.int32) + (50 if (x // 2) % 2 == 0 else -50)).clip(0, 255).astype(np.uint8)
        good_kps = np.array([[75, 255], [125, 255], [100, 285], [80, 320], [120, 320]], dtype=np.float32)

        f_smooth = FastFace(bbox=np.array([20, 20, 140, 140], dtype=np.float32), det_score=0.84, embedding=np.ones(4, dtype=np.float32))
        f_soft_bokeh = FastFace(bbox=np.array([170, 20, 270, 120], dtype=np.float32), det_score=0.88, embedding=np.ones(4, dtype=np.float32))
        f_deep_bokeh = FastFace(bbox=np.array([310, 20, 430, 140], dtype=np.float32), det_score=0.86, embedding=np.ones(4, dtype=np.float32))
        f_lowdet = FastFace(bbox=np.array([20, 200, 180, 360], dtype=np.float32), det_score=0.64, kps=good_kps, embedding=np.ones(4, dtype=np.float32))

        kept = filter_faces(
            [f_smooth, f_soft_bokeh, f_deep_bokeh, f_lowdet],
            img,
            500 * 600,
            min_face_size=50,
            min_confidence=0.70,
            min_face_ratio=0.005,
            foreground_ratio_threshold=0.05,
            blur_threshold=50.0,
        )
        kept_boxes = {tuple(item["bbox"].tolist()) for item in kept}
        self.assertEqual(kept_boxes, {(20, 20, 140, 140)})

        # Election fallback also enforces min_confidence (does not rescue det < 0.70)
        elected = filter_faces(
            [f_smooth, f_lowdet],
            img,
            500 * 600,
            min_face_size=50,
            min_confidence=0.70,
            min_face_ratio=0.90,
            foreground_ratio_threshold=0.05,
            blur_threshold=50.0,
        )
        self.assertEqual([tuple(item["bbox"].tolist()) for item in elected], [(20, 20, 140, 140)])

        # Verify face_quality frontality breaks ties in favor of frontal solo shot over large side hug
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photos_dir = root / "photos"
            photos_dir.mkdir()
            work_dir = root / "work"
            work_dir.mkdir()
            out_dir = root / "out"
            p0 = photos_dir / "hug.jpg"
            p1 = photos_dir / "solo.jpg"
            _write_sharp_face_png(p0, face_count=1, color_hint=0)
            _write_sharp_face_png(p1, face_count=1, color_hint=1)

            emb_hug = np.array([0.96, math.sqrt(1.0 - 0.96**2), 0.0, 0.0], dtype=np.float32)
            emb_solo = np.array([0.94, 0.0, math.sqrt(1.0 - 0.94**2), 0.0], dtype=np.float32)

            ckpt = DetectionCheckpoint(work_dir, settings_hash="fr", total_images=2, input_folder=str(photos_dir), resume=False)
            ckpt.record_batch(
                [(str(p), p.stat().st_size, p.stat().st_mtime_ns, 1, "ok") for p in (p0, p1)],
                [
                    (str(p0), 0, 10.0, 10.0, 410.0, 510.0, 200000.0, 300.0, 0.88, emb_hug.tobytes(), ""),
                    (str(p1), 0, 10.0, 10.0, 110.0, 140.0, 13000.0, 300.0, 0.88, emb_solo.tobytes(), ""),
                ],
                [(str(p0), 0, 0.45), (str(p1), 0, 0.99)],
            )
            ckpt.mark_completed()
            ckpt.close()
            persons, processed_folder = reorganize_by_person(
                str(work_dir), input_folder=str(photos_dir), final_output_folder=str(out_dir), similarity_threshold=0.50
            )
            self.assertEqual(len(persons), 1)
            with open(Path(processed_folder) / "person_rep_embeddings.pkl", "rb") as fh:
                rep_map = pickle.load(fh)
            self.assertGreater(float(np.dot(np.asarray(rep_map["rename_0"], dtype=np.float32), emb_solo)), 0.999)

        # Downward pitch lowers frontality relative to level eye-contact landmarks
        level_kps = np.array([[30, 35], [70, 35], [50, 55], [35, 78], [65, 78]], dtype=np.float32)
        down_kps = np.array([[30, 35], [70, 35], [50, 62], [35, 75], [65, 75]], dtype=np.float32)
        f_level = FastFace(bbox=np.array([10, 10, 90, 90], dtype=np.float32), det_score=0.90, kps=level_kps, embedding=np.ones(4, dtype=np.float32))
        f_down = FastFace(bbox=np.array([10, 10, 90, 90], dtype=np.float32), det_score=0.90, kps=down_kps, embedding=np.ones(4, dtype=np.float32))
        fr_level = _calculate_face_frontality(f_level, (10.0, 10.0, 90.0, 90.0), (10.0, 10.0, 90.0, 90.0))
        fr_down = _calculate_face_frontality(f_down, (10.0, 10.0, 90.0, 90.0), (10.0, 10.0, 90.0, 90.0))
        self.assertGreater(fr_level, fr_down + 0.15)

        emb_core = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        emb_off = np.array([0.86, math.sqrt(1.0 - 0.86**2), 0.0, 0.0], dtype=np.float32)
        meta = {
            "downcast": {
                "embedding": emb_core, "det_score": 0.91, "blur_value": 138.0,
                "bbox": (0.0, 0.0, 100.0, 130.0), "face_area": 13000.0,
                "frontality": fr_down, "source_path": "a.jpg", "face_index": 0,
            },
            "eyecontact": {
                "embedding": emb_off, "det_score": 0.89, "blur_value": 204.0,
                "bbox": (0.0, 0.0, 100.0, 130.0), "face_area": 13000.0,
                "frontality": fr_level, "source_path": "b.jpg", "face_index": 0,
            },
        }
        chosen = _select_rep_face(["downcast", "eyecontact"], ["downcast", "eyecontact"], meta)
        self.assertEqual(chosen, "eyecontact")


if __name__ == "__main__":
    unittest.main()
