"""Sort Moments Python library API.

This package wraps the existing Sort Moments processing pipeline so it can be
used from Python code without launching the desktop UI.
"""

from .api import (
    FaceRecord,
    OrganizationResult,
    ProcessingResult,
    SortMomentsConfig,
    SortMomentsOrganizer,
    detect_faces,
    group_faces,
    organize_photos,
)
from .formats import (
    EXCLUDED_DIRS,
    IMAGE_EXTENSIONS,
    copy_unique,
    iter_image_files,
    register_optional_image_plugins,
    scan_folder_summary,
)
from .logging_config import (
    APP_VERSION,
    collect_system_diagnostics,
    configure_logging,
    export_diagnostic_bundle,
    get_log_file_path,
)
from .models import DetectedFace, EmbeddingModel, FaceModel, GroupingModel
from .pipeline import (
    compute_merge_suggestions,
    compute_rep_embeddings_from_folder,
    face_cosine_to_match_pct,
)

__all__ = [
    "APP_VERSION",
    "DetectedFace",
    "EXCLUDED_DIRS",
    "EmbeddingModel",
    "FaceModel",
    "FaceRecord",
    "GroupingModel",
    "IMAGE_EXTENSIONS",
    "OrganizationResult",
    "ProcessingResult",
    "SortMomentsConfig",
    "SortMomentsOrganizer",
    "collect_system_diagnostics",
    "compute_merge_suggestions",
    "compute_rep_embeddings_from_folder",
    "configure_logging",
    "copy_unique",
    "detect_faces",
    "export_diagnostic_bundle",
    "face_cosine_to_match_pct",
    "get_log_file_path",
    "group_faces",
    "iter_image_files",
    "organize_photos",
    "register_optional_image_plugins",
    "scan_folder_summary",
]
