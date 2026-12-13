import json
import logging
import os
import sys
import tempfile
import unittest
import zipfile
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import patch

from sortmoments.logging_config import (
    APP_VERSION,
    RingBufferHandler,
    collect_system_diagnostics,
    configure_logging,
    export_diagnostic_bundle,
    format_diagnostic_markdown,
    get_log_dir,
    get_log_file_path,
    get_recent_log_lines,
    redact_sensitive_text,
)


def _close_sortmoments_handlers():
    logger = logging.getLogger("sortmoments")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


class LoggingDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        _close_sortmoments_handlers()

    def tearDown(self):
        _close_sortmoments_handlers()

    def test_log_paths_windows_and_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            local_app_data = Path(tmp) / "LocalAppData"
            with patch.object(sys, "platform", "win32"), patch.dict(
                os.environ, {"LOCALAPPDATA": str(local_app_data)}
            ):
                log_dir = get_log_dir()
                log_file = get_log_file_path()
                self.assertEqual(log_dir, local_app_data / "SortMoments" / "logs")
                self.assertEqual(log_file, log_dir / "sortmoments.log")
                self.assertTrue(log_dir.is_dir())

            fake_home = Path(tmp) / "posix_home"
            with patch.object(sys, "platform", "linux"), patch.object(
                os, "name", "posix"
            ), patch.object(Path, "home", return_value=fake_home):
                log_dir_posix = get_log_dir()
                log_file_posix = get_log_file_path()
                self.assertEqual(log_dir_posix, fake_home / ".sortmoments" / "logs")
                self.assertEqual(log_file_posix, log_dir_posix / "sortmoments.log")

    def test_configure_logging_idempotent_rotation_and_persistence_across_restarts(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(_close_sortmoments_handlers)
        local_app_data = Path(temp.name) / "LocalAppData"
        with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}):
            logger1 = configure_logging(enable_file=True, level=logging.INFO)
            logger2 = configure_logging(enable_file=True, level=logging.INFO)
            self.assertIs(logger1, logger2)

            file_handlers = [
                h for h in logger1.handlers if isinstance(h, RotatingFileHandler)
            ]
            ring_handlers = [
                h for h in logger1.handlers if isinstance(h, RingBufferHandler)
            ]
            self.assertEqual(len(file_handlers), 1)
            self.assertEqual(len(ring_handlers), 1)
            self.assertEqual(file_handlers[0].maxBytes, 5 * 1024 * 1024)
            self.assertEqual(file_handlers[0].backupCount, 5)
            self.assertEqual(file_handlers[0].mode, "a")
            self.assertEqual(ring_handlers[0].capacity, 2000)

            logging.getLogger("sortmoments.pipeline").info("session-one-event")
            for h in logger1.handlers:
                h.flush()

            # Simulate application restart by clearing handlers and reconfiguring
            _close_sortmoments_handlers()
            logger_restarted = configure_logging(enable_file=True, level=logging.INFO)
            logging.getLogger("sortmoments.pipeline").info("session-two-event")
            for h in logger_restarted.handlers:
                h.flush()

            log_text = get_log_file_path().read_text(encoding="utf-8")
            self.assertIn("session-one-event", log_text)
            self.assertIn("session-two-event", log_text)

            recent = get_recent_log_lines(limit=50)
            joined = "\n".join(recent)
            self.assertIn("session-one-event", joined)
            self.assertIn("session-two-event", joined)

    def test_ring_buffer_limit_and_no_file_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            local_app_data = Path(tmp) / "LocalAppData"
            with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}):
                logger = configure_logging(enable_file=False, level=logging.INFO)
                self.assertEqual(
                    [h for h in logger.handlers if isinstance(h, RotatingFileHandler)],
                    [],
                )
                sub_logger = logging.getLogger("sortmoments.test")
                for idx in range(5):
                    sub_logger.info("line-%d", idx)

                last_two = get_recent_log_lines(limit=2)
                self.assertEqual(len(last_two), 2)
                self.assertIn("line-3", last_two[0])
                self.assertIn("line-4", last_two[1])

    def test_redact_sensitive_text_replaces_home_and_username(self):
        fake_home = Path(r"C:\Users\Secret Alice")
        with patch.object(Path, "home", return_value=fake_home), patch.dict(
            os.environ,
            {
                "USERPROFILE": r"C:\Users\Secret Alice",
                "USERNAME": "Secret Alice",
            },
        ):
            raw = (
                r"Failed reading C:\Users\Secret Alice\Pictures\trip.jpg "
                r"and C:/Users/Secret Alice/Desktop/out.jpg for Secret Alice"
            )
            redacted = redact_sensitive_text(raw)
            self.assertNotIn("Secret Alice", redacted)
            self.assertIn(r"<USER>\Pictures\trip.jpg", redacted)
            self.assertIn("<USER>/Desktop/out.jpg", redacted)
            self.assertIn("for <USER>", redacted)

    def test_collect_system_diagnostics_and_markdown_summary(self):
        self.assertIsInstance(APP_VERSION, str)
        self.assertTrue(len(APP_VERSION) > 0)

        diag = collect_system_diagnostics(extra={"stage": "unit-test", "photos": 12})
        expected_keys = {
            "app_version",
            "os",
            "python",
            "frozen",
            "onnxruntime_version",
            "available_providers",
            "selected_providers",
            "insightface_version",
            "model_root",
            "plugins",
            "extra",
        }
        self.assertTrue(expected_keys.issubset(diag.keys()))
        self.assertIn("pillow_heif", diag["plugins"])
        self.assertIn("pillow_jxl", diag["plugins"])
        self.assertEqual(diag["extra"]["stage"], "unit-test")

        fake_home = Path(r"C:\Users\PrivateOwner")
        with patch.object(Path, "home", return_value=fake_home), patch.dict(
            os.environ, {"USERPROFILE": r"C:\Users\PrivateOwner", "USERNAME": "PrivateOwner"}
        ):
            diag_with_pii = dict(diag)
            diag_with_pii["model_root"] = r"C:\Users\PrivateOwner\.insightface"
            logs = [r"2026-12-13 | INFO | scanning C:\Users\PrivateOwner\Photos"]

            md_redacted = format_diagnostic_markdown(diag_with_pii, logs, redact=True)
            self.assertNotIn("PrivateOwner", md_redacted)
            self.assertIn("<USER>", md_redacted)
            self.assertIn("## Recent Logs", md_redacted)

            md_unredacted = format_diagnostic_markdown(diag_with_pii, logs, redact=False)
            self.assertIn("PrivateOwner", md_unredacted)

    def test_export_diagnostic_bundle_zip_contains_logs_and_zero_photos(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(_close_sortmoments_handlers)
        root = Path(temp.name)
        local_app_data = root / "LocalAppData"
        fake_home = root / "PrivateUserHome"
        fake_home.mkdir()
        # Plant photos near logs and home to guarantee none are bundled
        (fake_home / "family.jpg").write_bytes(b"fake-jpg")

        with patch.object(Path, "home", return_value=fake_home), patch.dict(
            os.environ,
            {
                "LOCALAPPDATA": str(local_app_data),
                "USERPROFILE": str(fake_home),
                "USERNAME": "PrivateUserHome",
            },
        ):
            configure_logging(enable_file=True, level=logging.INFO)
            logging.getLogger("sortmoments.pipeline").info(
                "Scanning %s", fake_home / "Vacation.heic"
            )
            for h in logging.getLogger("sortmoments").handlers:
                h.flush()

            log_dir = get_log_dir()
            # Also create a rotated backup log and ensure an accidental jpg in log_dir is ignored
            (log_dir / "sortmoments.log.1").write_text(
                f"Rotated log entry in {fake_home}\n", encoding="utf-8"
            )
            (log_dir / "stray_photo.jpg").write_bytes(b"do-not-export")
            (log_dir / "stray_heic.heic").write_bytes(b"do-not-export")

            bundle_path = root / "out" / "diagnostics_bundle.zip"
            exported = export_diagnostic_bundle(
                bundle_path,
                extra_summary={"source": str(fake_home / "Album")},
                redact=True,
            )

            self.assertEqual(exported, bundle_path)
            self.assertTrue(bundle_path.is_file())

            with zipfile.ZipFile(bundle_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("summary.md", names)
                self.assertIn("diagnostics.json", names)
                self.assertIn("sortmoments.log", names)
                self.assertIn("sortmoments.log.1", names)
                for name in names:
                    self.assertFalse(name.lower().endswith((".jpg", ".jpeg", ".png", ".heic", ".jxl")))

                summary_text = zf.read("summary.md").decode("utf-8")
                diag_data = json.loads(zf.read("diagnostics.json").decode("utf-8"))
                rotated_text = zf.read("sortmoments.log.1").decode("utf-8")

                self.assertNotIn("PrivateUserHome", summary_text)
                self.assertNotIn("PrivateUserHome", json.dumps(diag_data))
                self.assertNotIn("PrivateUserHome", rotated_text)
                self.assertIn("<USER>", summary_text)
                self.assertIn("<USER>", rotated_text)

    def test_configure_logging_falls_back_on_permission_error(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(_close_sortmoments_handlers)
        root = Path(temp.name)
        local_app_data = root / "LocalAppData"
        temp_fallback_dir = root / "TempDir"
        temp_fallback_dir.mkdir(parents=True, exist_ok=True)
        real_init = RotatingFileHandler.__init__

        def fail_primary_rfh(rfh_self, filename, *args, **kwargs):
            if Path(filename).name == "sortmoments.log" and "LocalAppData" in str(filename):
                raise PermissionError("Simulated Admin-owned log ACL")
            return real_init(rfh_self, filename, *args, **kwargs)

        with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}), patch(
            "sortmoments.logging_config.tempfile.gettempdir",
            return_value=str(temp_fallback_dir),
        ), patch.object(RotatingFileHandler, "__init__", fail_primary_rfh):
            logger1 = configure_logging(enable_file=True, level=logging.INFO)
            logger2 = configure_logging(enable_file=True, level=logging.INFO)
            self.assertIs(logger1, logger2)
            file_handlers = [h for h in logger1.handlers if isinstance(h, RotatingFileHandler)]
            self.assertEqual(len(file_handlers), 1)
            self.assertIn(f"sortmoments_{os.getpid()}.log", file_handlers[0].baseFilename)
            logging.getLogger("sortmoments.gui").info("fallback-pid-event")
            file_handlers[0].flush()
            self.assertTrue(Path(file_handlers[0].baseFilename).is_file())

            bundle_path = root / "fallback_bundle.zip"
            export_diagnostic_bundle(bundle_path, redact=True)
            with zipfile.ZipFile(bundle_path, "r") as zf:
                self.assertIn(f"sortmoments_{os.getpid()}.log", zf.namelist())

        # Verify even total file-logging refusal never raises and keeps RingBufferHandler working
        _close_sortmoments_handlers()

        def fail_all_rfh(*_args, **_kwargs):
            raise PermissionError("All log paths denied")

        with patch.dict(os.environ, {"LOCALAPPDATA": str(local_app_data)}), patch.object(
            RotatingFileHandler,
            "__init__",
            fail_all_rfh,
        ):
            logger = configure_logging(enable_file=True, level=logging.INFO)
            logging.getLogger("sortmoments.gui").info("memory-only-event")
            recent = get_recent_log_lines(limit=20)
            joined = "\n".join(recent)
            self.assertIn("File logging disabled", joined)
            self.assertIn("memory-only-event", joined)


if __name__ == "__main__":
    unittest.main()
