"""
Build script for creating Sort Moments Windows executable.
Creates a standalone .exe (or folder distribution) for Windows.

Usage:
    1. Install dependencies: pip install -r requirements.txt
    2. Install build dependencies: pip install pyinstaller
    3. Run this script: python build_exe.py
    4. Find the executable in the 'dist' folder
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


def check_pyinstaller():
    """Check if PyInstaller is installed."""
    try:
        import PyInstaller
        print(f"PyInstaller version: {PyInstaller.__version__}")
        return True
    except ImportError:
        print("PyInstaller not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])
        return True


def check_directml_preflight(fix_directml: bool = False) -> bool:
    """Verify Windows ONNX Runtime has DmlExecutionProvider available.

    insightface>=0.7.0 declares CPU `onnxruntime` as a dependency, which can
    overwrite `onnxruntime-directml` during pip installs and disable DirectML.
    """
    if sys.platform != "win32":
        return True

    providers = []
    import_error = None
    try:
        import onnxruntime
        providers = list(onnxruntime.get_available_providers())
    except Exception as exc:
        import_error = exc

    if "DmlExecutionProvider" in providers:
        print(f"DirectML preflight OK: {providers}")
        return True

    print("=" * 60)
    print("WARNING: DmlExecutionProvider is missing from onnxruntime!")
    if import_error is not None:
        print(f"onnxruntime import failed: {import_error}")
    else:
        print(f"Available providers: {providers}")
    print()
    print("insightface>=0.7.0 installs CPU 'onnxruntime', which can shadow")
    print("'onnxruntime-directml' on Windows and disable GPU acceleration.")
    print("To restore DirectML GPU support, run:")
    print("  pip uninstall -y onnxruntime && pip install --no-deps --force-reinstall onnxruntime-directml")
    print("=" * 60)

    if not fix_directml:
        return False

    print("Applying --fix-directml: reinstalling onnxruntime-directml (--no-deps)...")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "onnxruntime"], check=False)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall", "onnxruntime-directml"]
    )
    probe = subprocess.run(
        [sys.executable, "-c", "import onnxruntime; print(onnxruntime.get_available_providers())"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"Updated ONNX Runtime providers: {probe.stdout.strip()}")
    return "DmlExecutionProvider" in probe.stdout


REQUIRED_INSIGHTFACE_MODELS = ("det_10g.onnx", "w600k_r50.onnx")


def get_insightface_models_path():
    """Get the path to InsightFace buffalo_l models if they exist."""
    models_path = Path.home() / ".insightface" / "models" / "buffalo_l"
    if models_path.exists():
        return str(models_path)
    return None


def stage_required_insightface_models(models_path: str, stage_dir: str) -> str:
    """Copy only required buffalo_l ONNX models into ``stage_dir`` (omits unused landmark/genderage)."""
    src_root = Path(models_path)
    dst_root = Path(stage_dir)
    if dst_root.exists():
        shutil.rmtree(dst_root, ignore_errors=True)
    dst_root.mkdir(parents=True, exist_ok=True)

    copied = []
    for filename in REQUIRED_INSIGHTFACE_MODELS:
        src_file = src_root / filename
        if src_file.is_file():
            shutil.copy2(src_file, dst_root / filename)
            copied.append(filename)

    if len(copied) == len(REQUIRED_INSIGHTFACE_MODELS):
        print(f"Staged required ONNX models into {dst_root}: {', '.join(copied)}")
        return str(dst_root)
    return models_path


def get_meanshape_path():
    """Locate insightface/data/objects/meanshape_68.pkl dynamically."""
    try:
        import insightface
        candidate = (
            Path(insightface.__file__).resolve().parent
            / "data"
            / "objects"
            / "meanshape_68.pkl"
        )
        if candidate.exists():
            return str(candidate)
    except ImportError:
        pass
    return None


def _build_hidden_import_args():
    """Return PyInstaller --hidden-import flags needed by SortMoments and InsightFace."""
    hidden_imports = [
        "PIL",
        "PIL.Image",
        "PIL.ImageOps",
        "cv2",
        "numpy",
        "numpy.lib.format",
        "onnxruntime",
        "onnxruntime.capi",
        "insightface",
        "insightface.app",
        "insightface.app.face_analysis",
        "insightface.model_zoo",
        "insightface.model_zoo.model_zoo",
        "insightface.utils",
        "insightface.utils.face_align",
        "scipy",
        "scipy.spatial",
        "scipy.special",
        "skimage",
        "skimage.transform",
        "onnx",
        "sqlite3",
        "sortmoments.fast_inference",
        "sortmoments.checkpoint",
        "sortmoments.clustering",
        "sortmoments.model_packs",
        "tqdm",
        "requests",
    ]
    for optional_mod in ("numpy._core._methods", "numpy.core._methods", "PIL._tkinter_finder"):
        try:
            if importlib.util.find_spec(optional_mod) is not None:
                hidden_imports.append(optional_mod)
        except (ImportError, ValueError):
            pass
    return [f"--hidden-import={mod}" for mod in hidden_imports]


def build_pyinstaller_command(
    script_dir,
    *,
    folder: bool = False,
    console: bool = False,
    no_models: bool = False,
    models_path=None,
    meanshape_path=None,
):
    """Construct the PyInstaller CLI command for SortMoments."""
    root_dir = Path(script_dir).resolve()
    mode_flag = "--onedir" if folder else "--onefile"
    window_flag = "--console" if console else "--windowed"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--name=SortMoments",
        mode_flag,
        window_flag,
        "--noconfirm",
        "--specpath=build",
        "--paths=src",
        "--paths=.",
    ]

    icon_path = root_dir / "logo.ico"
    if icon_path.exists():
        cmd.append(f"--icon={icon_path}")

    cmd.extend(_build_hidden_import_args())
    cmd.extend(
        [
            "--collect-submodules=sortmoments",
            "--collect-submodules=ui",
            "--collect-all=pillow_heif",
            "--collect-all=pillow_jxl",
            "--collect-all=insightface",
            "--collect-all=onnxruntime",
            "--collect-all=cv2",
        ]
    )

    for asset_name in ("processphotos.py", "logo.png", "logo.svg"):
        asset_path = root_dir / asset_name
        if asset_path.exists():
            cmd.append(f"--add-data={asset_path};.")

    if icon_path.exists():
        cmd.append(f"--add-data={icon_path};.")

    if meanshape_path:
        cmd.append(f"--add-data={meanshape_path};objects")

    if not no_models and models_path:
        cmd.append(f"--add-data={models_path};insightface_models/models/buffalo_l")

    cmd.append(str(root_dir / "photo_organizer.py"))
    return cmd


def build_exe(*, folder: bool = False, console: bool = False, no_models: bool = False, fix_directml: bool = False):
    """Build the standalone Windows executable or folder distribution."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    print("=" * 60)
    mode_label = "Folder Distribution (--onedir)" if folder else "Standalone Windows Executable (--onefile)"
    print(f"Sort Moments - Building {mode_label}")
    print("=" * 60)
    print()

    check_pyinstaller()
    check_directml_preflight(fix_directml=fix_directml)

    # Clean previous build artifacts without touching tracked SortMoments.spec
    for artifact_dir in ("build", "dist"):
        if os.path.exists(artifact_dir):
            print(f"Cleaning {artifact_dir}...")
            shutil.rmtree(artifact_dir)
    os.makedirs("build", exist_ok=True)

    icon_path = os.path.join(script_dir, "logo.ico")
    if not os.path.exists(icon_path):
        print("WARNING: logo.ico not found - falling back to default PyInstaller icon.")

    meanshape_path = get_meanshape_path()
    if meanshape_path:
        print(f"Found InsightFace meanshape_68.pkl at: {meanshape_path}")
    else:
        print("WARNING: insightface meanshape_68.pkl not found; frozen FaceAnalysis() may fail.")

    models_path = None if no_models else get_insightface_models_path()
    if no_models:
        print("Skipping bundled InsightFace models (--no-models specified).")
    elif models_path:
        print(f"Found InsightFace models at: {models_path}")
        print("Staging required models (det_10g.onnx, w600k_r50.onnx) for offline bundle")
        models_path = stage_required_insightface_models(
            models_path,
            os.path.join(script_dir, "build", "staged_buffalo_l"),
        )
    else:
        print("=" * 60)
        print("WARNING: InsightFace models not found!")
        print("=" * 60)
        print()
        print("For best results, run the app once first to download models:")
        print("  python -c \"from insightface.app import FaceAnalysis; FaceAnalysis('buffalo_l').prepare(ctx_id=-1)\"")
        print()
        print("Continuing without bundled models (users will need internet on first run).")

    cmd = build_pyinstaller_command(
        script_dir,
        folder=folder,
        console=console,
        no_models=no_models,
        models_path=models_path,
        meanshape_path=meanshape_path,
    )

    print()
    print("Running PyInstaller (this takes a while)...")
    print()

    build_env = os.environ.copy()
    root_dir = Path(script_dir).resolve()
    extra_pythonpath = [str(root_dir / "src"), str(root_dir)]
    if build_env.get("PYTHONPATH"):
        extra_pythonpath.append(build_env["PYTHONPATH"])
    build_env["PYTHONPATH"] = os.pathsep.join(extra_pythonpath)

    try:
        subprocess.check_call(cmd, env=build_env)

        if folder:
            out_path = os.path.join(script_dir, "dist", "SortMoments")
            exe_check = os.path.join(out_path, "SortMoments.exe")
        else:
            out_path = os.path.join(script_dir, "dist", "SortMoments.exe")
            exe_check = out_path

        if os.path.exists(exe_check):
            print()
            print("=" * 60)
            print("BUILD SUCCESSFUL!")
            print("=" * 60)
            print()
            print(f"Output: {out_path}")
            if not folder:
                size_mb = os.path.getsize(out_path) / (1024 * 1024)
                print(f"Size: {size_mb:.1f} MB")
            if no_models or not models_path:
                print("NOTE: First run requires internet to download AI models (~300MB)")
            else:
                print("AI models are bundled - works completely offline!")
            print()
            print("=" * 60)
            return True

        print("ERROR: Expected build output was not created")
        return False

    except subprocess.CalledProcessError as e:
        print()
        print("=" * 60)
        print(f"BUILD FAILED: {e}")
        print("=" * 60)
        print()
        print("Troubleshooting tips:")
        print("1. Update PyInstaller: pip install pyinstaller --upgrade")
        print("2. Install all dependencies: pip install -r requirements.txt")
        print("3. On Windows GPU issues, run: python build_exe.py --fix-directml")
        print("4. Temporarily disable antivirus (it may block the build)")
        print()
        return False


def build_single_exe():
    """Build a single standalone .exe file."""
    return build_exe(folder=False)


def build_folder_version():
    """Build folder version (faster startup, easier debugging)."""
    return build_exe(folder=True)


def parse_args(argv=None):
    """Parse CLI arguments for build_exe.py."""
    parser = argparse.ArgumentParser(description="Build Sort Moments Windows executable")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--folder",
        "--onedir",
        dest="folder",
        action="store_true",
        help="Create folder version (--onedir) instead of single exe (faster startup)",
    )
    mode_group.add_argument(
        "--onefile",
        dest="folder",
        action="store_false",
        help="Create single standalone .exe file (default)",
    )

    window_group = parser.add_mutually_exclusive_group()
    window_group.add_argument(
        "--console",
        dest="console",
        action="store_true",
        help="Show console window for debugging",
    )
    window_group.add_argument(
        "--windowed",
        dest="console",
        action="store_false",
        help="Hide console window (default)",
    )

    parser.add_argument(
        "--no-models",
        action="store_true",
        help="Skip bundling ~/.insightface/models/buffalo_l into the executable",
    )
    parser.add_argument(
        "--fix-directml",
        action="store_true",
        help="On Windows, uninstall CPU onnxruntime and reinstall onnxruntime-directml --no-deps if DmlExecutionProvider is missing",
    )
    parser.set_defaults(folder=False, console=False)
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    success = build_exe(
        folder=args.folder,
        console=args.console,
        no_models=args.no_models,
        fix_directml=args.fix_directml,
    )
    sys.exit(0 if success else 1)
