# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

_ROOT = Path(globals().get('SPECPATH', '.')).resolve()
_SRC = _ROOT / 'src'
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

datas = []
binaries = []
hiddenimports = [
    'PIL',
    'PIL.Image',
    'PIL.ImageOps',
    'scipy',
    'scipy.spatial',
    'scipy.special',
    'skimage',
    'skimage.transform',
    'onnx',
    'sqlite3',
    'sortmoments.fast_inference',
    'sortmoments.checkpoint',
    'sortmoments.clustering',
    'sortmoments.model_packs',
    'tqdm',
    'requests',
]

for _asset in ('processphotos.py', 'logo.png', 'logo.svg', 'logo.ico', 'logo.icns'):
    _asset_path = _ROOT / _asset
    if _asset_path.exists():
        datas.append((str(_asset_path), '.'))

for _pkg in ('insightface', 'onnxruntime', 'cv2', 'scipy', 'pillow_heif', 'pillow_jxl'):
    try:
        tmp_ret = collect_all(_pkg)
        datas += tmp_ret[0]
        binaries += tmp_ret[1]
        hiddenimports += tmp_ret[2]
    except Exception:
        pass

for _local_pkg in ('sortmoments', 'ui'):
    try:
        hiddenimports += collect_submodules(_local_pkg)
    except Exception:
        pass

try:
    import insightface as _insightface
    _meanshape = (
        Path(_insightface.__file__).resolve().parent
        / 'data'
        / 'objects'
        / 'meanshape_68.pkl'
    )
    if _meanshape.exists():
        datas.append((str(_meanshape), 'objects'))
except Exception:
    pass

_buffalo_l = Path.home() / '.insightface' / 'models' / 'buffalo_l'
if _buffalo_l.exists():
    for _req_onnx in ('det_10g.onnx', 'w600k_r50.onnx'):
        _onnx_path = _buffalo_l / _req_onnx
        if _onnx_path.is_file():
            datas.append((str(_onnx_path), 'insightface_models/models/buffalo_l'))

_icon = None
if sys.platform == 'darwin' and (_ROOT / 'logo.icns').exists():
    _icon = str(_ROOT / 'logo.icns')
elif (_ROOT / 'logo.ico').exists():
    _icon = str(_ROOT / 'logo.ico')
elif (_ROOT / 'logo.icns').exists():
    _icon = str(_ROOT / 'logo.icns')

a = Analysis(
    ['photo_organizer.py'],
    pathex=['src', '.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='SortMoments',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[_icon] if _icon else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='SortMoments',
)
if sys.platform == 'darwin':
    app = BUNDLE(
        coll,
        name='SortMoments.app',
        icon=_icon,
        bundle_identifier=None,
    )
