import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_NAME = "SortMoments"
ENTRYPOINT = "photo_organizer.py"


def run(cmd, env=None):
    print(">>", " ".join(cmd))
    subprocess.check_call(cmd, env=env)


def ensure_macos_icon(root_dir: Path):
    """
    Create a .icns from logo.png if needed and return icon path.
    Returns None if no source icon is available.
    """
    png_path = root_dir / "logo.png"
    icns_path = root_dir / "logo.icns"

    if icns_path.exists():
        return str(icns_path)

    if not png_path.exists():
        return None

    iconset_dir = root_dir / "build" / "logo.iconset"
    iconset_dir.mkdir(parents=True, exist_ok=True)

    sizes = [16, 32, 64, 128, 256, 512, 1024]

    for size in sizes:
        out_png = iconset_dir / f"icon_{size}x{size}.png"
        run(["sips", "-z", str(size), str(size), str(png_path), "--out", str(out_png)])

        if size <= 512:
            out_png_2x = iconset_dir / f"icon_{size}x{size}@2x.png"
            run(["sips", "-z", str(size * 2), str(size * 2), str(png_path), "--out", str(out_png_2x)])

    run(["iconutil", "-c", "icns", str(iconset_dir), "-o", str(icns_path)])

    return str(icns_path)


def get_insightface_models_path():
    models_path = Path.home() / ".insightface" / "models" / "buffalo_l"
    if models_path.exists():
        return str(models_path)
    return None


def get_meanshape_path():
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle-models",
        action="store_true",
        help="Bundle InsightFace models into the app (offline friendly)",
    )
    args = parser.parse_args()

    if sys.platform != "darwin":
        print("This script is intended to run on macOS.")
        sys.exit(1)

    root_dir = Path(__file__).resolve().parent
    os.chdir(root_dir)

    # Clean old build outputs without removing tracked SortMoments.spec
    for p in ("build", "dist"):
        path = root_dir / p
        if path.exists():
            shutil.rmtree(path)
    (root_dir / "build").mkdir(parents=True, exist_ok=True)

    # Ensure dependencies
    run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    run([sys.executable, "-m", "pip", "install", "-r", str(root_dir / "requirements.txt")])
    run([sys.executable, "-m", "pip", "install", "pyinstaller"])

    # Data files to bundle (absolute source paths so --specpath=build resolves cleanly)
    add_data = [
        (str(root_dir / "processphotos.py"), "."),
        (str(root_dir / "logo.png"), "."),
    ]
    if (root_dir / "logo.svg").exists():
        add_data.append((str(root_dir / "logo.svg"), "."))

    meanshape_path = get_meanshape_path()
    if meanshape_path:
        print(f"Bundling InsightFace meanshape_68.pkl from: {meanshape_path}")
        add_data.append((meanshape_path, "objects"))
    else:
        print("WARNING: insightface meanshape_68.pkl not found; frozen FaceAnalysis() may fail.")

    icon_path = ensure_macos_icon(root_dir)
    if icon_path:
        add_data.append((icon_path, "."))

    if args.bundle_models:
        models_path = get_insightface_models_path()
        if models_path:
            print(f"Bundling required InsightFace models from: {models_path}")
            src_models = Path(models_path)
            required_added = False
            for req_onnx in ("det_10g.onnx", "w600k_r50.onnx"):
                req_path = src_models / req_onnx
                if req_path.is_file():
                    add_data.append((str(req_path), "insightface_models/models/buffalo_l"))
                    required_added = True
            if not required_added:
                add_data.append((models_path, "insightface_models/models/buffalo_l"))
        else:
            print("WARNING: InsightFace models not found. Models will download at first run.")

    # Build command
    cmd = [
        "pyinstaller",
        "--noconfirm",
        "--windowed",
        "--name", APP_NAME,
        "--clean",
        "--specpath", "build",
        "--paths", "src",
        "--paths", ".",

        "--collect-submodules", "sortmoments",
        "--collect-submodules", "ui",
        "--collect-all", "pillow_heif",
        "--collect-all", "pillow_jxl",
        "--collect-all", "insightface",
        "--collect-all", "onnxruntime",
        "--collect-all", "cv2",
        "--collect-all", "scipy",

        "--hidden-import", "PIL",
        "--hidden-import", "PIL.Image",
        "--hidden-import", "PIL.ImageOps",
        "--hidden-import", "skimage",
        "--hidden-import", "skimage.transform",
        "--hidden-import", "onnx",
        "--hidden-import", "sqlite3",
        "--hidden-import", "sortmoments.fast_inference",
        "--hidden-import", "sortmoments.checkpoint",
        "--hidden-import", "sortmoments.clustering",
        "--hidden-import", "sortmoments.model_packs",
        "--hidden-import", "tqdm",
        "--hidden-import", "requests",
    ]

    if icon_path:
        cmd += ["--icon", icon_path]

    cmd += [str(root_dir / ENTRYPOINT)]

    # Add data safely (no orphan flags possible)
    for src, dest in add_data:
        cmd += ["--add-data", f"{src}:{dest}"]

    build_env = os.environ.copy()
    extra_pythonpath = [str(root_dir / "src"), str(root_dir)]
    if build_env.get("PYTHONPATH"):
        extra_pythonpath.append(build_env["PYTHONPATH"])
    build_env["PYTHONPATH"] = os.pathsep.join(extra_pythonpath)

    run(cmd, env=build_env)

    app_path = Path("dist") / f"{APP_NAME}.app"
    if not app_path.exists():
        print("Build finished but .app not found at:", app_path)
        sys.exit(2)

    # Zip for GitHub Releases
    zip_name = f"{APP_NAME}-macos.zip"
    zip_path = Path(zip_name)

    if zip_path.exists():
        zip_path.unlink()

    run([
        "ditto",
        "-c",
        "-k",
        "--sequesterRsrc",
        "--keepParent",
        str(app_path),
        str(zip_path),
    ])

    print(f"Built {app_path}")
    print(f"Packaged {zip_path}")


if __name__ == "__main__":
    main()
