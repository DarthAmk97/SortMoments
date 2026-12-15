import ast
import contextlib
import io
import sys
import tomllib
import types
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


class PackageMetadataTests(unittest.TestCase):
    def test_pyproject_uses_src_layout_for_library_distribution(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

        self.assertEqual(metadata["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(metadata["project"]["name"], "sortmoments")
        self.assertEqual(metadata["tool"]["setuptools"]["package-dir"][""], "src")
        self.assertEqual(metadata["tool"]["setuptools"]["packages"]["find"]["where"], ["src"])
        self.assertNotIn(
            "scripts",
            metadata["project"],
            "PyPI package should be the Python library surface; the no-GUI CLI stays repo/source based.",
        )
        self.assertTrue((ROOT / "src" / "sortmoments" / "__init__.py").exists())
        self.assertFalse(
            (ROOT / "src" / "sortmoments" / "cli.py").exists(),
            "The CLI implementation should remain the repo/source workflow, not part of the PyPI library package.",
        )
        self.assertTrue((ROOT / "sortmoments_cli.py").exists())

    def test_pyproject_includes_image_plugins_version_and_pytest_pythonpath(self):
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

        self.assertEqual(metadata["project"]["version"], "1.2.0")
        deps = metadata["project"]["dependencies"]
        self.assertTrue(any(dep.startswith("pillow-heif") for dep in deps), deps)
        self.assertTrue(any(dep.startswith("pillow-jxl-plugin") for dep in deps), deps)
        self.assertEqual(metadata["project"]["optional-dependencies"]["gui"], ["PyQt6>=6.4.0"])
        pytest_cfg = metadata["tool"]["pytest"]["ini_options"]
        self.assertEqual(pytest_cfg["pythonpath"], ["src"])
        self.assertEqual(pytest_cfg["testpaths"], ["tests"])
        self.assertIn("_local_test", pytest_cfg["norecursedirs"])

    def test_requirements_txt_includes_plugins_and_directml_note(self):
        req_text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("pillow-heif>=0.16.0", req_text)
        self.assertIn("pillow-jxl-plugin>=1.3.0", req_text)
        self.assertIn("onnxruntime-directml>=1.15.0", req_text)
        self.assertIn("pip uninstall -y onnxruntime", req_text)
        self.assertIn("pip install --no-deps --force-reinstall onnxruntime-directml", req_text)

    def test_build_exe_configuration_and_spec_preservation(self):
        build_exe_path = ROOT / "build_exe.py"
        build_text = build_exe_path.read_text(encoding="utf-8")
        ast.parse(build_text)

        for expected in (
            "--paths=src",
            "--paths=.",
            "--collect-submodules=sortmoments",
            "--collect-submodules=ui",
            "--collect-all=pillow_heif",
            "--collect-all=pillow_jxl",
            "meanshape_68.pkl",
            ";objects",
            "insightface_models/models/buffalo_l",
            "--specpath=build",
            "DmlExecutionProvider",
            "--fix-directml",
            "--no-models",
            "--console",
            "--onedir",
        ):
            self.assertIn(expected, build_text)

        for obsolete in ("sklearn", "prettytable", "easydict"):
            self.assertNotIn(obsolete, build_text)

        self.assertNotIn('os.remove("SortMoments.spec")', build_text)
        self.assertNotIn("os.remove('SortMoments.spec')", build_text)
        self.assertNotIn("unlink(", build_text)

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import build_exe

        default_args = build_exe.parse_args([])
        self.assertFalse(default_args.folder)
        self.assertFalse(default_args.console)
        self.assertFalse(default_args.no_models)
        self.assertFalse(default_args.fix_directml)

        folder_args = build_exe.parse_args(["--onedir", "--console", "--no-models", "--fix-directml"])
        self.assertTrue(folder_args.folder)
        self.assertTrue(folder_args.console)
        self.assertTrue(folder_args.no_models)
        self.assertTrue(folder_args.fix_directml)

        cmd = build_exe.build_pyinstaller_command(
            str(ROOT),
            folder=False,
            console=False,
            no_models=False,
            models_path="C:/models/buffalo_l",
            meanshape_path="C:/venv/insightface/data/objects/meanshape_68.pkl",
        )
        self.assertIn("--onefile", cmd)
        self.assertIn("--windowed", cmd)
        self.assertIn("--specpath=build", cmd)
        self.assertIn("--paths=src", cmd)
        self.assertIn("--collect-submodules=sortmoments", cmd)
        self.assertIn("--collect-submodules=ui", cmd)
        self.assertIn("--collect-all=pillow_heif", cmd)
        self.assertIn("--collect-all=pillow_jxl", cmd)
        self.assertIn(f"--add-data={ROOT / 'processphotos.py'};.", cmd)
        self.assertIn(f"--add-data={ROOT / 'logo.png'};.", cmd)
        self.assertIn("--add-data=C:/venv/insightface/data/objects/meanshape_68.pkl;objects", cmd)
        self.assertIn("--add-data=C:/models/buffalo_l;insightface_models/models/buffalo_l", cmd)
        self.assertEqual(cmd[-1], str(ROOT / "photo_organizer.py"))

        cmd_no_models = build_exe.build_pyinstaller_command(
            str(ROOT),
            folder=True,
            console=True,
            no_models=True,
            models_path="C:/models/buffalo_l",
            meanshape_path="C:/venv/insightface/data/objects/meanshape_68.pkl",
        )
        self.assertIn("--onedir", cmd_no_models)
        self.assertIn("--console", cmd_no_models)
        self.assertFalse(any("buffalo_l" in arg for arg in cmd_no_models))

        fake_ort = types.SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
        stdout = io.StringIO()
        with mock.patch.object(build_exe.sys, "platform", "win32"), mock.patch.dict(
            sys.modules, {"onnxruntime": fake_ort}
        ), contextlib.redirect_stdout(stdout):
            ok = build_exe.check_directml_preflight(fix_directml=False)
        self.assertFalse(ok)
        self.assertIn("DmlExecutionProvider", stdout.getvalue())
        self.assertIn("onnxruntime-directml", stdout.getvalue())

    def test_build_macos_and_spec_synced(self):
        spec_text = (ROOT / "SortMoments.spec").read_text(encoding="utf-8")
        ast.parse(spec_text)
        for expected in (
            "pathex=['src', '.']",
            "sortmoments",
            "ui",
            "pillow_heif",
            "pillow_jxl",
            "meanshape_68.pkl",
            "'objects'",
            "insightface_models/models/buffalo_l",
        ):
            self.assertIn(expected, spec_text)
        for obsolete in ("sklearn", "prettytable", "easydict"):
            self.assertNotIn(obsolete, spec_text)

        macos_text = (ROOT / "build_macos.py").read_text(encoding="utf-8")
        ast.parse(macos_text)
        for expected in (
            '"--specpath", "build"',
            '"--paths", "src"',
            '"--collect-submodules", "sortmoments"',
            '"--collect-submodules", "ui"',
            '"--collect-all", "pillow_heif"',
            '"--collect-all", "pillow_jxl"',
            "meanshape_68.pkl",
            '"objects"',
            "insightface_models/models/buffalo_l",
        ):
            self.assertIn(expected, macos_text)
        for obsolete in ("sklearn", "prettytable", "easydict"):
            self.assertNotIn(obsolete, macos_text)
        self.assertNotIn('f"{APP_NAME}.spec"', macos_text)

    def test_readme_documents_formats_recursive_group_directml_and_diagnostics(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for expected in (
            ".heic",
            ".heif",
            ".jxl",
            ".webp",
            "Recursive",
            "3 or more faces",
            "all_group_photos",
            "onnxruntime-directml",
            "Diagnostics & Logs",
        ):
            self.assertIn(expected, readme, f"README.md missing expected documentation: {expected}")


if __name__ == "__main__":
    unittest.main()
