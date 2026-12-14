"""Registry and selective on-demand downloader for InsightFace model packs.

Keeps the standalone executable compact by bundling only the trimmed default
``buffalo_l`` pack while allowing users to swap to ``antelopev2`` (ResNet100)
on demand. Uses HTTP Range requests to download only the detection and
recognition ONNX weights from upstream release archives (~236 MB vs ~344 MB),
with an automatic full-archive fallback if Range requests are unavailable.
"""

from __future__ import annotations

import logging
import os
import posixpath
import shutil
import struct
import sys
import tempfile
import threading
import zipfile
import zlib
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger("sortmoments.model_packs")

DownloadProgressCallback = Callable[[int, int, str], None]

MODEL_PACKS: dict[str, dict[str, Any]] = {
    "buffalo_l": {
        "name": "buffalo_l",
        "display_name": "buffalo_l",
        "subtitle": "Fast & Balanced (ResNet50) • Bundled Offline",
        "description": "Default lightweight backbone bundled offline (~182 MB). Great speed and accuracy for large photo libraries.",
        "det_file": "det_10g.onnx",
        "rec_file": "w600k_r50.onnx",
        "download_url": "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip",
        "download_size_mb": 182,
        "bundled": True,
    },
    "antelopev2": {
        "name": "antelopev2",
        "display_name": "antelopev2",
        "subtitle": "Higher Accuracy (ResNet100) • ~236 MB Download",
        "description": "Stronger glintr100 ResNet100 recognition backbone for tricky lighting, profiles, and large family events.",
        "det_file": "scrfd_10g_bnkps.onnx",
        "rec_file": "glintr100.onnx",
        "download_url": "https://github.com/deepinsight/insightface/releases/download/model-zoo/antelopev2.zip",
        "download_size_mb": 236,
        "bundled": False,
    },
}

SUPPORTED_MODEL_NAMES: tuple[str, ...] = ("buffalo_l", "antelopev2")


class _RangeUnsupportedError(RuntimeError):
    """Internal signal to fall back to streaming the full zip archive."""


def get_model_pack_spec(model_name: str) -> dict[str, Any]:
    """Return metadata for a known model pack, raising ``KeyError`` if unknown."""
    key = str(model_name or "buffalo_l").strip()
    if key not in MODEL_PACKS:
        raise KeyError(f"Unsupported model pack: {model_name!r}")
    return dict(MODEL_PACKS[key])


def get_user_models_dir() -> Path:
    """Return the per-user InsightFace models directory (``~/.insightface/models``)."""
    return Path.home() / ".insightface" / "models"


def _has_pack_files(directory: Path, det_file: str, rec_file: str) -> bool:
    return (directory / det_file).is_file() and (directory / rec_file).is_file()


def find_installed_model_dir(
    model_name: str = "buffalo_l",
    *,
    insightface_root: Optional[str | Path] = None,
) -> Optional[Path]:
    """Locate an already-installed directory containing the pack's ONNX files.

    Never initiates any network request. Handles both flat
    ``~/.insightface/models/<name>`` layouts and stock InsightFace's nested
    ``~/.insightface/models/<name>/<name>`` extraction layout.
    """
    spec = MODEL_PACKS.get(str(model_name or "buffalo_l"))
    if spec is not None:
        det_file = str(spec["det_file"])
        rec_file = str(spec["rec_file"])
    else:
        det_file = "det_10g.onnx"
        rec_file = "w600k_r50.onnx"

    candidates: list[Path] = []
    if insightface_root:
        root_p = Path(insightface_root)
        candidates.extend(
            [
                root_p / "models" / model_name,
                root_p / model_name / model_name,
                root_p / model_name,
                root_p,
            ]
        )

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mei_base = Path(meipass) / "insightface_models"
        candidates.extend(
            [
                mei_base / "models" / model_name,
                mei_base / model_name,
            ]
        )

    user_models = get_user_models_dir()
    candidates.extend(
        [
            user_models / model_name,
            user_models / model_name / model_name,
        ]
    )

    direct = Path(str(model_name)).expanduser()
    if direct.is_dir():
        candidates.append(direct)

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_dir() and _has_pack_files(cand, det_file, rec_file):
            return cand

    return None


def is_model_pack_installed(
    model_name: str = "buffalo_l",
    *,
    insightface_root: Optional[str | Path] = None,
) -> bool:
    """Return True if the pack's required ONNX files already exist locally."""
    return find_installed_model_dir(model_name, insightface_root=insightface_root) is not None


def _check_cancelled(stop_event: Optional[threading.Event]) -> None:
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("Model download cancelled")


def _download_via_http_range(
    url: str,
    dest_dir: Path,
    required_files: tuple[str, str],
    *,
    model_name: str,
    progress_callback: Optional[DownloadProgressCallback],
    stop_event: Optional[threading.Event],
) -> Path:
    import requests

    _check_cancelled(stop_event)
    if progress_callback:
        progress_callback(0, 0, f"Connecting to download {model_name}...")

    head = requests.head(url, allow_redirects=True, timeout=20)
    if head.status_code >= 400:
        raise _RangeUnsupportedError(f"HEAD returned HTTP {head.status_code}")

    final_url = head.url or url
    try:
        total_size = int(head.headers.get("Content-Length", "0") or "0")
    except ValueError:
        total_size = 0
    if total_size < 64 or total_size >= 0xFFFFFFFF:
        raise _RangeUnsupportedError(f"Unsupported archive length {total_size}")

    tail_len = min(65536, total_size)
    tail_start = total_size - tail_len
    tail_resp = requests.get(
        final_url,
        headers={"Range": f"bytes={tail_start}-{total_size - 1}"},
        timeout=25,
    )
    if tail_resp.status_code != 206:
        raise _RangeUnsupportedError(f"Range tail returned HTTP {tail_resp.status_code}")

    tail_buf = tail_resp.content
    eocd = tail_buf.rfind(b"PK\x05\x06")
    if eocd < 0 or eocd + 22 > len(tail_buf):
        raise _RangeUnsupportedError("EOCD record not found in tail bytes")

    cd_size, cd_offset = struct.unpack("<II", tail_buf[eocd + 12 : eocd + 20])
    if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF or cd_offset + cd_size > total_size:
        raise _RangeUnsupportedError("Unsupported ZIP64 or invalid central directory bounds")

    _check_cancelled(stop_event)
    cd_resp = requests.get(
        final_url,
        headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"},
        timeout=30,
    )
    if cd_resp.status_code != 206 or len(cd_resp.content) != cd_size:
        raise _RangeUnsupportedError(f"Range central directory returned HTTP {cd_resp.status_code}")

    cd = cd_resp.content
    req_set = set(required_files)
    entries: dict[str, tuple[int, int, int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
        crc_exp, comp_sz, uncomp_sz, fn_len, ex_len, cm_len = struct.unpack(
            "<IIIHHH", cd[pos + 16 : pos + 34]
        )
        local_hdr_offset = struct.unpack("<I", cd[pos + 42 : pos + 46])[0]
        fn_end = pos + 46 + fn_len
        if fn_end > len(cd):
            break
        fn = cd[pos + 46 : fn_end].decode("utf-8", errors="replace")
        pos = fn_end + ex_len + cm_len

        if fn.endswith("/"):
            continue
        base = posixpath.basename(fn)
        if base in req_set and base not in entries:
            if comp_sz == 0xFFFFFFFF or uncomp_sz == 0xFFFFFFFF or local_hdr_offset == 0xFFFFFFFF:
                raise _RangeUnsupportedError("ZIP64 entry encountered")
            entries[base] = (method, crc_exp, comp_sz, uncomp_sz, local_hdr_offset)

    if set(entries.keys()) != req_set:
        missing = sorted(req_set - set(entries.keys()))
        raise _RangeUnsupportedError(f"Archive missing required files: {missing}")

    total_comp_bytes = sum(item[2] for item in entries.values())
    bytes_done = 0
    dest_dir.mkdir(parents=True, exist_ok=True)
    part_paths: list[Path] = []

    try:
        for base in required_files:
            _check_cancelled(stop_event)
            method, crc_exp, comp_sz, uncomp_sz, local_hdr_offset = entries[base]
            if method not in (0, 8):
                raise _RangeUnsupportedError(f"Unsupported compression method {method} for {base}")

            lhdr_resp = requests.get(
                final_url,
                headers={"Range": f"bytes={local_hdr_offset}-{local_hdr_offset + 29}"},
                timeout=20,
            )
            if lhdr_resp.status_code != 206 or len(lhdr_resp.content) < 30:
                raise _RangeUnsupportedError(f"Local header range failed for {base}")
            lhdr = lhdr_resp.content
            if lhdr[:4] != b"PK\x03\x04":
                raise _RangeUnsupportedError(f"Invalid local header signature for {base}")

            lfn_len, lex_len = struct.unpack("<HH", lhdr[26:30])
            data_start = local_hdr_offset + 30 + lfn_len + lex_len
            data_end = data_start + comp_sz - 1
            if comp_sz == 0:
                data_end = data_start

            part_path = dest_dir / f".{base}.part"
            final_path = dest_dir / base
            part_paths.append(part_path)

            decomp = zlib.decompressobj(-zlib.MAX_WBITS) if method == 8 else None
            crc_actual = 0
            plain_written = 0

            with requests.get(
                final_url,
                headers={"Range": f"bytes={data_start}-{data_end}"},
                stream=True,
                timeout=60,
            ) as stream_resp:
                if stream_resp.status_code != 206:
                    raise _RangeUnsupportedError(f"Data range failed with HTTP {stream_resp.status_code}")

                remaining = comp_sz
                with open(part_path, "wb") as out_f:
                    for raw_chunk in stream_resp.iter_content(chunk_size=262144):
                        _check_cancelled(stop_event)
                        if not raw_chunk:
                            continue
                        if len(raw_chunk) > remaining:
                            raw_chunk = raw_chunk[:remaining]
                        remaining -= len(raw_chunk)
                        bytes_done += len(raw_chunk)

                        plain = decomp.decompress(raw_chunk) if decomp is not None else raw_chunk
                        if plain:
                            crc_actual = zlib.crc32(plain, crc_actual)
                            out_f.write(plain)
                            plain_written += len(plain)

                        if progress_callback:
                            done_mb = bytes_done / (1024.0 * 1024.0)
                            tot_mb = max(0.1, total_comp_bytes / (1024.0 * 1024.0))
                            progress_callback(
                                bytes_done,
                                total_comp_bytes,
                                f"Downloading {base} ({done_mb:.1f} / {tot_mb:.1f} MB)...",
                            )
                        if remaining <= 0:
                            break

                    if decomp is not None:
                        tail_plain = decomp.flush()
                        if tail_plain:
                            crc_actual = zlib.crc32(tail_plain, crc_actual)
                            out_f.write(tail_plain)
                            plain_written += len(tail_plain)

            if plain_written != uncomp_sz:
                raise IOError(
                    f"Size mismatch extracting {base}: expected {uncomp_sz}, got {plain_written}"
                )
            if (crc_actual & 0xFFFFFFFF) != (crc_exp & 0xFFFFFFFF):
                raise IOError(f"CRC32 checksum mismatch for {base}")

            os.replace(part_path, final_path)
            part_paths.remove(part_path)

        return dest_dir
    except Exception:
        for p in part_paths:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise


def _download_via_full_zip(
    url: str,
    dest_dir: Path,
    required_files: tuple[str, str],
    *,
    model_name: str,
    progress_callback: Optional[DownloadProgressCallback],
    stop_event: Optional[threading.Event],
) -> Path:
    import requests

    _check_cancelled(stop_event)
    dest_dir.mkdir(parents=True, exist_ok=True)
    req_set = set(required_files)
    tmp_zip = Path(tempfile.mkdtemp(prefix=f"sm_{model_name}_")) / f"{model_name}.zip"
    part_paths: list[Path] = []

    try:
        with requests.get(url, stream=True, allow_redirects=True, timeout=60) as resp:
            resp.raise_for_status()
            try:
                total = int(resp.headers.get("Content-Length", "0") or "0")
            except ValueError:
                total = 0

            done = 0
            with open(tmp_zip, "wb") as zf_out:
                for chunk in resp.iter_content(chunk_size=262144):
                    _check_cancelled(stop_event)
                    if not chunk:
                        continue
                    zf_out.write(chunk)
                    done += len(chunk)
                    if progress_callback:
                        done_mb = done / (1024.0 * 1024.0)
                        if total > 0:
                            tot_mb = total / (1024.0 * 1024.0)
                            msg = f"Downloading {model_name} ({done_mb:.1f} / {tot_mb:.1f} MB)..."
                        else:
                            msg = f"Downloading {model_name} ({done_mb:.1f} MB)..."
                        progress_callback(done, total, msg)

        if progress_callback:
            progress_callback(done, max(done, 1), f"Extracting {model_name} ONNX weights...")

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            found: dict[str, zipfile.ZipInfo] = {}
            for info in zf.infolist():
                if info.is_dir():
                    continue
                base = posixpath.basename(info.filename)
                if base in req_set and base not in found:
                    found[base] = info

            if set(found.keys()) != req_set:
                missing = sorted(req_set - set(found.keys()))
                raise FileNotFoundError(f"Zip archive missing required files: {missing}")

            for base in required_files:
                _check_cancelled(stop_event)
                info = found[base]
                part_path = dest_dir / f".{base}.part"
                part_paths.append(part_path)
                with zf.open(info, "r") as src, open(part_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1048576)
                os.replace(part_path, dest_dir / base)
                part_paths.remove(part_path)

        return dest_dir
    except Exception:
        for p in part_paths:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(tmp_zip.parent, ignore_errors=True)


def download_model_pack(
    model_name: str,
    *,
    target_root: Optional[str | Path] = None,
    progress_callback: Optional[DownloadProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> Path:
    """Download required detection & recognition weights for ``model_name``.

    Installs flat into ``<target_root>/<model_name>`` (defaulting to
    ``~/.insightface/models/<model_name>``). Uses HTTP Range partial fetching
    when supported by the remote server to omit landmark/genderage weights.
    """
    spec = get_model_pack_spec(model_name)
    root_dir = Path(target_root) if target_root is not None else get_user_models_dir()
    dest_dir = root_dir / str(spec["name"])
    required_files = (str(spec["det_file"]), str(spec["rec_file"]))

    if _has_pack_files(dest_dir, *required_files):
        if progress_callback:
            progress_callback(1, 1, f"{spec['name']} is ready")
        return dest_dir

    url = str(spec["download_url"])
    try:
        return _download_via_http_range(
            url,
            dest_dir,
            required_files,
            model_name=str(spec["name"]),
            progress_callback=progress_callback,
            stop_event=stop_event,
        )
    except InterruptedError:
        raise
    except _RangeUnsupportedError as exc:
        logger.info("HTTP Range selective download unavailable (%s); falling back to full archive", exc)
    except Exception as exc:
        logger.warning("Selective Range download failed (%s); falling back to full archive", exc)

    return _download_via_full_zip(
        url,
        dest_dir,
        required_files,
        model_name=str(spec["name"]),
        progress_callback=progress_callback,
        stop_event=stop_event,
    )
