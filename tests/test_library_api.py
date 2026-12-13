import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np


class FakeFaceModel:
    def get(self, image_rgb):
        from sortmoments import DetectedFace

        return [DetectedFace(bbox=[5, 5, 30, 30], det_score=0.99)]


class MultiFaceFakeModel:
    def __init__(self, count_by_name):
        self.count_by_name = count_by_name

    def get(self, image_rgb):
        from sortmoments import DetectedFace

        # Encode face count via image top-left pixel marker for deterministic test control
        count = int(image_rgb[0, 0, 0])
        faces = []
        for idx in range(count):
            offset = idx * 35
            faces.append(
                DetectedFace(
                    bbox=[5 + offset, 5, 30 + offset, 30],
                    det_score=0.99,
                    embedding=np.array([1.0, float(idx), 0.0, 0.0], dtype=np.float32),
                )
            )
        return faces


class FakeEmbeddingModel:
    def embed(self, image_rgb, face):
        return np.ones(4, dtype=np.float32)


class FakeGroupingModel:
    def group(self, face_records, similarity_threshold=0.5):
        return {"custom_person": [record.face_path for record in face_records]}


def _make_face_test_image(path: Path, marker_r: int = 255) -> None:
    image = np.full((64, 180, 3), 255, dtype=np.uint8)
    # Draw crisp high-contrast rectangles so blur filter accepts them
    for idx in range(3):
        offset = idx * 35
        cv2.rectangle(image, (5 + offset, 5), (30 + offset, 30), (0, 0, 0), -1)
    # PIL JPEG preserves near-marker values only approximately, so write PNG when exact marker needed
    if path.suffix.lower() == ".png":
        # RGB image_rgb[0, 0, 0] corresponds to BGR[0, 0, 2]
        image[0, 0, 2] = marker_r
    cv2.imwrite(str(path), image)


class LibraryApiTests(unittest.TestCase):
    def test_organizer_class_accepts_custom_models(self):
        from sortmoments import OrganizationResult, SortMomentsConfig, SortMomentsOrganizer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "sample.jpg"
            image = np.full((64, 64, 3), 255, dtype=np.uint8)
            cv2.rectangle(image, (5, 5), (30, 30), (0, 0, 0), -1)
            cv2.imwrite(str(img_path), image)

            organizer = SortMomentsOrganizer(
                SortMomentsConfig(
                    min_face_size=10,
                    blur_threshold=0,
                    keep_intermediate=True,
                    batch_size=1,
                    max_workers=1,
                ),
                face_model=FakeFaceModel(),
                embedding_model=FakeEmbeddingModel(),
                grouping_model=FakeGroupingModel(),
            )
            result = organizer.organize(root)

            self.assertIsInstance(result, OrganizationResult)
            self.assertEqual(result.person_count, 1)
            self.assertTrue((result.output_folder / "custom_person" / "sample.jpg").exists())

    def test_organize_photos_accepts_custom_models(self):
        from sortmoments import SortMomentsConfig, organize_photos

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "sample.jpg"
            image = np.full((64, 64, 3), 255, dtype=np.uint8)
            cv2.rectangle(image, (5, 5), (30, 30), (0, 0, 0), -1)
            cv2.imwrite(str(img_path), image)

            result = organize_photos(
                root,
                config=SortMomentsConfig(
                    min_face_size=10,
                    blur_threshold=0,
                    keep_intermediate=True,
                    batch_size=1,
                    max_workers=1,
                ),
                face_model=FakeFaceModel(),
                embedding_model=FakeEmbeddingModel(),
                grouping_model=FakeGroupingModel(),
            )

            self.assertEqual(result.person_count, 1)
            self.assertEqual(result.face_count, 1)
            self.assertTrue((result.output_folder / "custom_person" / "sample.jpg").exists())
            self.assertTrue(result.embeddings_file.exists())

    def test_recursive_false_and_min_group_faces_three_plus(self):
        from sortmoments import SortMomentsConfig, organize_photos

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_face_test_image(root / "two_faces.png", marker_r=2)
            _make_face_test_image(root / "three_faces.png", marker_r=3)
            sub = root / "Nested"
            sub.mkdir()
            _make_face_test_image(sub / "ignored_nested.png", marker_r=3)

            result = organize_photos(
                root,
                config=SortMomentsConfig(
                    min_face_size=10,
                    min_face_ratio=0.001,
                    foreground_ratio_threshold=0.01,
                    blur_threshold=0,
                    batch_size=1,
                    max_workers=1,
                    recursive=False,
                    min_group_faces=3,
                ),
                face_model=MultiFaceFakeModel({}),
                grouping_model=FakeGroupingModel(),
            )

            self.assertEqual(result.face_count, 5)
            group_dir = result.output_folder / "all_group_photos"
            self.assertTrue((group_dir / "three_faces.png").exists())
            self.assertFalse((group_dir / "two_faces.png").exists())
            self.assertFalse((group_dir / "ignored_nested.png").exists())
            self.assertIn("3 or more faces", (group_dir / "README.txt").read_text(encoding="utf-8"))

    def test_organize_photos_respects_stop_event(self):
        from sortmoments import SortMomentsConfig, organize_photos

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_face_test_image(root / "sample.png", marker_r=1)
            stop_event = threading.Event()
            stop_event.set()

            result = organize_photos(
                root,
                config=SortMomentsConfig(min_face_size=10, blur_threshold=0, batch_size=1, max_workers=1),
                face_model=FakeFaceModel(),
                embedding_model=FakeEmbeddingModel(),
                stop_event=stop_event,
            )

            self.assertEqual(result.face_count, 0)
            self.assertEqual(result.person_count, 0)

    def test_default_config_matches_pipeline_face_filter_defaults(self):
        from sortmoments import SortMomentsConfig

        cfg = SortMomentsConfig()
        self.assertEqual(cfg.min_face_size, 50)
        self.assertEqual(cfg.min_confidence, 0.7)
        self.assertEqual(cfg.min_face_ratio, 0.005)
        self.assertEqual(cfg.foreground_ratio_threshold, 0.05)
        self.assertEqual(cfg.blur_threshold, 50)
        self.assertEqual(cfg.min_group_faces, 3)
        self.assertTrue(cfg.recursive)

    def test_package_root_exports_helpers(self):
        import sortmoments

        for symbol in (
            "APP_VERSION",
            "EXCLUDED_DIRS",
            "IMAGE_EXTENSIONS",
            "collect_system_diagnostics",
            "configure_logging",
            "copy_unique",
            "export_diagnostic_bundle",
            "get_log_file_path",
            "iter_image_files",
            "register_optional_image_plugins",
            "scan_folder_summary",
        ):
            self.assertTrue(hasattr(sortmoments, symbol), f"Missing export: {symbol}")


if __name__ == "__main__":
    unittest.main()
