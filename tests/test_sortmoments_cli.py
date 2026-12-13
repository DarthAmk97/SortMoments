import io
import json
import logging
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


def _close_sortmoments_handlers():
    logger = logging.getLogger("sortmoments")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


class SortMomentsCliTests(unittest.TestCase):
    def make_image_folder(self):
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        (root / "family.jpg").write_bytes(b"not really an image")
        (root / "notes.txt").write_text("ignore", encoding="utf-8")
        return temp, root

    def test_optional_organize_subcommand_is_accepted(self):
        import sortmoments_cli

        temp, input_dir = self.make_image_folder()
        self.addCleanup(temp.cleanup)

        stream = io.StringIO()
        with redirect_stdout(stream):
            code = sortmoments_cli.main([
                "organize",
                str(input_dir),
                "--dry-run",
            ])

        self.assertEqual(code, 0)
        self.assertIn("Dry run complete", stream.getvalue())

    def test_dry_run_validates_and_prints_plan_without_importing_processor(self):
        import sortmoments_cli

        temp, input_dir = self.make_image_folder()
        self.addCleanup(temp.cleanup)
        out_dir = input_dir / "sorted"

        with patch.dict(sys.modules, {"processphotos": None}):
            stream = io.StringIO()
            with redirect_stdout(stream):
                code = sortmoments_cli.main([
                    str(input_dir),
                    "--output-folder", str(out_dir),
                    "--dry-run",
                ])

        self.assertEqual(code, 0)
        output = stream.getvalue()
        self.assertIn("Dry run", output)
        self.assertIn(str(input_dir.resolve()), output)
        self.assertIn(str(out_dir.resolve()), output)
        self.assertIn("1 image", output)

    def test_config_values_are_loaded_and_cli_values_override_them(self):
        import sortmoments_cli

        temp, input_dir = self.make_image_folder()
        self.addCleanup(temp.cleanup)
        self.addCleanup(_close_sortmoments_handlers)
        configured_output = input_dir / "configured-output"
        cli_output = input_dir / "cli-output"
        config_path = input_dir / "sortmoments.json"
        config_path.write_text(json.dumps({
            "input_folder": str(input_dir),
            "output_folder": str(configured_output),
            "batch_size": 3,
            "workers": 2,
            "similarity_threshold": 0.61,
            "prefer_gpu": False,
            "keep_temp": True,
        }), encoding="utf-8")

        calls = []
        fake_processor = types.ModuleType("sortmoments.pipeline")
        fake_processor.detect_and_embed_faces = lambda *args, **kwargs: calls.append(("detect", args, kwargs)) or {"face": "embedding"}
        fake_processor.reorganize_by_person = lambda *args, **kwargs: calls.append(("reorganize", args, kwargs)) or ({"rename_0": []}, str(cli_output))
        fake_processor.clean_filenames = lambda *args, **kwargs: calls.append(("clean", args, kwargs)) or 0

        local_app_data = input_dir / "local_app_data"
        with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}), patch.dict(
            sys.modules, {"sortmoments.pipeline": fake_processor}
        ):
            code = sortmoments_cli.main([
                "--config", str(config_path),
                "--output-folder", str(cli_output),
                "--yes",
            ])

        self.assertEqual(code, 0)
        detect_call = next(call for call in calls if call[0] == "detect")
        reorganize_call = next(call for call in calls if call[0] == "reorganize")
        self.assertEqual(Path(detect_call[1][0]).resolve(), input_dir.resolve())
        self.assertEqual(detect_call[2]["batch_size"], 3)
        self.assertEqual(detect_call[2]["max_workers"], 2)
        self.assertFalse(detect_call[2]["prefer_gpu"])
        self.assertTrue(detect_call[2]["recursive"])
        self.assertEqual(Path(reorganize_call[2]["final_output_folder"]).resolve(), cli_output.resolve())
        self.assertEqual(reorganize_call[2]["similarity_threshold"], 0.61)
        self.assertEqual(reorganize_call[2]["min_group_faces"], 3)

    def test_no_recursive_and_min_group_faces_flags_and_modern_extensions(self):
        import sortmoments_cli

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(_close_sortmoments_handlers)
        root = Path(temp.name)
        (root / "root_photo.heic").write_bytes(b"heic")
        sub = root / "Subfolder"
        sub.mkdir()
        (sub / "nested_photo.jxl").write_bytes(b"jxl")

        dry_stream = io.StringIO()
        with redirect_stdout(dry_stream):
            code = sortmoments_cli.main([str(root), "--no-recursive", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertIn("1 image (top-level only)", dry_stream.getvalue())

        dry_rec_stream = io.StringIO()
        with redirect_stdout(dry_rec_stream):
            code_rec = sortmoments_cli.main([str(root), "--dry-run"])
        self.assertEqual(code_rec, 0)
        self.assertIn("2 images (recursive)", dry_rec_stream.getvalue())

        calls = []
        fake_processor = types.ModuleType("sortmoments.pipeline")
        fake_processor.detect_and_embed_faces = lambda *args, **kwargs: calls.append(("detect", args, kwargs)) or {"face": "emb"}
        fake_processor.reorganize_by_person = lambda *args, **kwargs: calls.append(("reorganize", args, kwargs)) or ({"rename_0": []}, str(root / "out"))
        fake_processor.clean_filenames = lambda *args, **kwargs: calls.append(("clean", args, kwargs)) or 0

        local_app_data = root / "local_app_data"
        with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}), patch.dict(
            sys.modules, {"sortmoments.pipeline": fake_processor}
        ):
            code_run = sortmoments_cli.main([
                str(root),
                "--no-recursive",
                "--min-group-faces", "4",
                "--yes",
            ])

        self.assertEqual(code_run, 0)
        detect_call = next(call for call in calls if call[0] == "detect")
        reorganize_call = next(call for call in calls if call[0] == "reorganize")
        self.assertFalse(detect_call[2]["recursive"])
        self.assertEqual(reorganize_call[2]["min_group_faces"], 4)

    def test_confirm_decline_stops_before_processing(self):
        import sortmoments_cli

        temp, input_dir = self.make_image_folder()
        self.addCleanup(temp.cleanup)

        fake_processor = types.ModuleType("sortmoments.pipeline")
        fake_processor.detect_and_embed_faces = lambda *args, **kwargs: self.fail("processing should not start")
        fake_processor.reorganize_by_person = lambda *args, **kwargs: self.fail("processing should not start")
        fake_processor.clean_filenames = lambda *args, **kwargs: self.fail("processing should not start")

        with patch.dict(sys.modules, {"sortmoments.pipeline": fake_processor}), patch("builtins.input", return_value="no"):
            code = sortmoments_cli.main([str(input_dir), "--confirm"])

        self.assertEqual(code, 2)

    def test_cli_default_face_filters_match_pipeline_defaults(self):
        import sortmoments_cli

        temp, input_dir = self.make_image_folder()
        self.addCleanup(temp.cleanup)

        opts = sortmoments_cli.parse_args([str(input_dir)])
        self.assertEqual(opts.min_face_size, 50)
        self.assertEqual(opts.min_confidence, 0.7)
        self.assertEqual(opts.min_face_ratio, 0.005)
        self.assertEqual(opts.foreground_ratio_threshold, 0.05)
        self.assertEqual(opts.blur_threshold, 50)
        self.assertEqual(opts.min_group_faces, 3)
        self.assertTrue(opts.recursive)


if __name__ == "__main__":
    unittest.main()
