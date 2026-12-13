"""Centralized rotating logging, path redaction, and diagnostic bundle export."""

from __future__ import annotations

import getpass
import json
import logging
import os
import platform
import re
import sys
import tempfile
import zipfile
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Iterable

from .formats import IMAGE_EXTENSIONS, register_optional_image_plugins


def _read_app_version() -> str:
    """Read application version from pyproject.toml or package metadata."""
    pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            text = pyproject_path.read_text(encoding="utf-8")
            try:
                import tomllib

                data = tomllib.loads(text)
                version = data.get("project", {}).get("version")
                if isinstance(version, str) and version.strip():
                    return version.strip()
            except ImportError:
                match = re.search(
                    r'(?m)^version\s*=\s*["\']([^"\']+)["\']', text
                )
                if match:
                    return match.group(1).strip()
        except Exception:
            pass

    try:
        from importlib import metadata

        return metadata.version("sortmoments")
    except Exception:
        return "1.1.0"


APP_VERSION: str = _read_app_version()

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


class RingBufferHandler(logging.Handler):
    """In-memory bounded log handler keeping the most recent formatted lines."""

    def __init__(self, capacity: int = 2000) -> None:
        super().__init__()
        self.capacity = max(1, int(capacity))
        self._records: deque[str] = deque(maxlen=self.capacity)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            self.handleError(record)
            return
        self.acquire()
        try:
            self._records.append(msg)
        finally:
            self.release()

    def seed_lines(self, lines: Iterable[str]) -> None:
        self.acquire()
        try:
            for line in lines:
                cleaned = line.rstrip("\r\n")
                if cleaned:
                    self._records.append(cleaned)
        finally:
            self.release()

    def get_lines(self, limit: int = 400) -> list[str]:
        if limit <= 0:
            return []
        self.acquire()
        try:
            if limit >= len(self._records):
                return list(self._records)
            return list(self._records)[-limit:]
        finally:
            self.release()


def get_log_dir() -> Path:
    """Return (and ensure) the platform-specific Sort Moments log directory."""
    if sys.platform == "win32" or os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA") or str(
            Path.home() / "AppData" / "Local"
        )
        log_dir = Path(local_app_data) / "SortMoments" / "logs"
    else:
        log_dir = Path.home() / ".sortmoments" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def get_log_file_path() -> Path:
    """Return the active Sort Moments rotating log file path."""
    return get_log_dir() / "sortmoments.log"


def _find_ring_handler(logger: logging.Logger) -> RingBufferHandler | None:
    for handler in logger.handlers:
        if isinstance(handler, RingBufferHandler):
            return handler
    return None


def _tail_file_lines(path: Path, limit: int) -> list[str]:
    if limit <= 0 or not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            tail = deque((line.rstrip("\r\n") for line in fh), maxlen=limit)
        return [line for line in tail if line]
    except OSError:
        return []


def _open_rotating_handler(
    log_file: Path,
    formatter: logging.Formatter,
) -> RotatingFileHandler:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        str(log_file),
        mode="a",
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(formatter)
    return handler


def _norm_path_key(path: Path | str) -> str:
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except OSError:
        return os.path.normcase(str(path))


def configure_logging(
    *,
    enable_file: bool = True,
    level: int = logging.INFO,
) -> logging.Logger:
    """Idempotently configure the ``sortmoments`` logger with rotation and ring buffer."""
    logger = logging.getLogger("sortmoments")
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)

    ring_handler = _find_ring_handler(logger)
    ring_created = False
    if ring_handler is None:
        ring_handler = RingBufferHandler(capacity=2000)
        ring_handler.setLevel(logging.DEBUG)
        ring_handler.setFormatter(formatter)
        logger.addHandler(ring_handler)
        ring_created = True
    else:
        ring_handler.setFormatter(formatter)

    existing_file_handlers = [
        h for h in logger.handlers if isinstance(h, RotatingFileHandler)
    ]

    if enable_file:
        primary_log: Path | None = None
        candidates: list[Path] = []
        try:
            primary_log = get_log_file_path()
            candidates.append(primary_log)
            candidates.append(primary_log.with_name(f"sortmoments_{os.getpid()}.log"))
        except OSError:
            primary_log = None
        candidates.append(Path(tempfile.gettempdir()) / "SortMoments" / "logs" / "sortmoments.log")

        candidate_keys = {_norm_path_key(p) for p in candidates}
        matched: RotatingFileHandler | None = None

        for handler in existing_file_handlers:
            handler_norm = _norm_path_key(handler.baseFilename)
            if handler_norm in candidate_keys and matched is None:
                matched = handler
            else:
                logger.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass

        if matched is None:
            opened_path: Path | None = None
            file_handler: RotatingFileHandler | None = None
            last_error: OSError | None = None

            for candidate in candidates:
                if ring_created and candidate.is_file():
                    ring_handler.seed_lines(
                        _tail_file_lines(candidate, ring_handler.capacity)
                    )
                try:
                    file_handler = _open_rotating_handler(candidate, formatter)
                    opened_path = candidate
                    break
                except OSError as exc:
                    last_error = exc

            if file_handler is not None:
                logger.addHandler(file_handler)
                if primary_log is None or _norm_path_key(opened_path) != _norm_path_key(primary_log):
                    logger.warning(
                        "Primary log file unavailable (%s); writing logs to %s",
                        last_error or "permission denied",
                        opened_path,
                    )
            else:
                logger.warning(
                    "File logging disabled (%s); keeping in-memory diagnostics buffer only.",
                    last_error or "permission denied",
                )
        else:
            matched.setFormatter(formatter)
    else:
        for handler in existing_file_handlers:
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    return logger


def get_recent_log_lines(limit: int = 400) -> list[str]:
    """Return up to ``limit`` recent log lines from the active ring buffer or disk."""
    if limit <= 0:
        return []
    logger = logging.getLogger("sortmoments")
    ring_handler = _find_ring_handler(logger)
    if ring_handler is not None:
        return ring_handler.get_lines(limit)
    try:
        return _tail_file_lines(get_log_file_path(), limit)
    except OSError:
        return []


def redact_sensitive_text(text: str) -> str:
    """Replace user home directory paths and OS username occurrences with ``<USER>``."""
    if not text:
        return text

    redacted = text
    flags = re.IGNORECASE if (sys.platform == "win32" or os.name == "nt") else 0

    home_candidates: list[Path] = []
    try:
        home_candidates.append(Path.home())
    except Exception:
        pass
    for env_key in ("USERPROFILE", "HOME"):
        val = os.environ.get(env_key)
        if val:
            home_candidates.append(Path(val))

    home_variants: set[str] = set()
    for candidate in home_candidates:
        raw = str(candidate)
        if not raw or raw in {"/", "\\"}:
            continue
        home_variants.add(raw)
        home_variants.add(candidate.as_posix())
        home_variants.add(raw.replace("\\", "\\\\"))

    for variant in sorted(home_variants, key=len, reverse=True):
        redacted = re.sub(re.escape(variant), "<USER>", redacted, flags=flags)

    username_candidates: set[str] = set()
    try:
        if Path.home().name:
            username_candidates.add(Path.home().name)
    except Exception:
        pass
    for env_key in ("USERNAME", "USER"):
        val = os.environ.get(env_key)
        if val:
            username_candidates.add(val)
    try:
        user = getpass.getuser()
        if user:
            username_candidates.add(user)
    except Exception:
        pass

    generic_words = {"user", "admin", "root", "test", "app", "logs", "<user>"}
    for uname in sorted(username_candidates, key=len, reverse=True):
        cleaned = uname.strip()
        if len(cleaned) < 2 or cleaned.lower() == "<user>":
            continue
        # Always redact inside path segments like \alice\ or /alice/
        redacted = re.sub(
            r"(?<=[\\/])" + re.escape(cleaned) + r"(?=[\\/]|$)",
            "<USER>",
            redacted,
            flags=flags,
        )
        if cleaned.lower() not in generic_words:
            redacted = re.sub(re.escape(cleaned), "<USER>", redacted, flags=flags)

    return redacted


def collect_system_diagnostics(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Collect non-photo environment and runtime diagnostics for troubleshooting."""
    ort_version: str | None = None
    available_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_version = getattr(ort, "__version__", None)
        available_providers = list(ort.get_available_providers())
    except Exception:
        pass

    selected_providers: list[str] = []
    model_root: str | None = None
    insightface_version: str | None = None
    try:
        import insightface

        insightface_version = getattr(insightface, "__version__", None)
    except Exception:
        pass

    try:
        from . import pipeline

        selected_providers = list(pipeline.get_execution_providers(prefer_gpu=True))
        model_root = pipeline.resolve_insightface_root()
    except Exception:
        pass

    if model_root is None:
        default_root = Path.home() / ".insightface"
        model_root = str(default_root) if default_root.exists() else "~/.insightface"

    plugins = register_optional_image_plugins()

    return {
        "app_version": APP_VERSION,
        "os": platform.platform(),
        "python": platform.python_version(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "onnxruntime_version": ort_version,
        "available_providers": available_providers,
        "selected_providers": selected_providers,
        "insightface_version": insightface_version,
        "model_root": model_root,
        "plugins": plugins,
        "extra": dict(extra) if extra else {},
    }


def format_diagnostic_markdown(
    summary: dict[str, Any],
    recent_logs: list[str],
    *,
    redact: bool = True,
) -> str:
    """Format diagnostics summary and recent log lines as Markdown."""
    plugins = summary.get("plugins") or {}
    lines = [
        "# Sort Moments Diagnostics",
        "",
        "## Environment",
        f"- **App Version**: `{summary.get('app_version', APP_VERSION)}`",
        f"- **OS**: `{summary.get('os', 'unknown')}`",
        f"- **Python**: `{summary.get('python', 'unknown')}`",
        f"- **Frozen**: `{summary.get('frozen', False)}`",
        f"- **ONNX Runtime**: `{summary.get('onnxruntime_version')}`",
        f"- **Available Providers**: `{summary.get('available_providers', [])}`",
        f"- **Selected Providers**: `{summary.get('selected_providers', [])}`",
        f"- **InsightFace**: `{summary.get('insightface_version')}`",
        f"- **Model Root**: `{summary.get('model_root')}`",
        (
            "- **Plugins**: "
            f"`pillow_heif={plugins.get('pillow_heif', False)}`, "
            f"`pillow_jxl={plugins.get('pillow_jxl', False)}`"
        ),
    ]

    extra = summary.get("extra")
    if isinstance(extra, dict) and extra:
        lines.extend(["", "## Context"])
        for key, value in extra.items():
            lines.append(f"- **{key}**: `{value}`")

    lines.extend(["", "## Recent Logs", "```text"])
    if recent_logs:
        lines.extend(str(item) for item in recent_logs)
    else:
        lines.append("(no log entries)")
    lines.append("```")

    markdown = "\n".join(lines) + "\n"
    return redact_sensitive_text(markdown) if redact else markdown


def export_diagnostic_bundle(
    output_zip_path: str | os.PathLike[str],
    *,
    extra_summary: dict[str, Any] | None = None,
    redact: bool = True,
) -> Path:
    """Write ``summary.md``, ``diagnostics.json``, and rotated log files into a ZIP.

    User photos are never included in diagnostic bundles.
    """
    out_path = Path(output_zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary = collect_system_diagnostics(extra=extra_summary)
    recent_logs = get_recent_log_lines(limit=400)
    summary_md = format_diagnostic_markdown(summary, recent_logs, redact=redact)

    diag_json = json.dumps(summary, indent=2, default=str)
    if redact:
        diag_json = redact_sensitive_text(diag_json)

    log_files_by_key: dict[str, Path] = {}
    try:
        log_dir = get_log_dir()
        for p in sorted(log_dir.iterdir()):
            if (
                p.is_file()
                and ".log" in p.name.lower()
                and p.suffix.lower() not in IMAGE_EXTENSIONS
            ):
                log_files_by_key[_norm_path_key(p)] = p
    except OSError:
        pass

    for handler in logging.getLogger("sortmoments").handlers:
        if isinstance(handler, RotatingFileHandler):
            p = Path(handler.baseFilename)
            if p.is_file() and p.suffix.lower() not in IMAGE_EXTENSIONS:
                log_files_by_key.setdefault(_norm_path_key(p), p)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.md", summary_md.encode("utf-8"))
        zf.writestr("diagnostics.json", diag_json.encode("utf-8"))
        used_names: set[str] = set()
        for log_file in log_files_by_key.values():
            try:
                content = log_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if redact:
                content = redact_sensitive_text(content)
            arcname = log_file.name if log_file.name not in used_names else f"fallback_{log_file.name}"
            used_names.add(arcname)
            zf.writestr(arcname, content.encode("utf-8"))

    return out_path
