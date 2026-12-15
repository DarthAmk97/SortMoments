import math
import os
import pickle
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PyQt6.QtWidgets import QApplication  # noqa: E402

import build_exe  # noqa: E402
from photo_organizer import MainView, ProcessingThread, SortMomentsApp  # noqa: E402
from sortmoments.checkpoint import (  # noqa: E402
    DetectionCheckpoint,
    compute_settings_hash,
    inspect_checkpoint,
)
from sortmoments.clustering import cluster_face_embeddings  # noqa: E402
from sortmoments.fast_inference import (  # noqa: E402
    estimate_norm_fast,
    norm_crop_fast,
    patch_arcface_for_batching,
    patch_scrfd_for_batching,
    resolve_model_pack_dir,
)
from sortmoments.pipeline import (  # noqa: E402
    compute_merge_suggestions,
    face_cosine_to_match_pct,
    reorganize_by_person,
)
from ui.theme import STYLESHEET  # noqa: E402
from ui.widgets import LiveProgressStrip, TopUtilityBar  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    app.setStyleSheet(STYLESHEET)
    return app


def _make_sample_jpeg(path: Path, size=(96, 96), color=(64, 128, 220)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")
    return path


def _make_unit_emb(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


# ---------------------------------------------------------------------------
# Fast Inference, Checkpoint & Clustering
# ---------------------------------------------------------------------------


def test_fast_inference_norm_crop_and_onnx_patches():
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    img[60:180, 60:180] = (180, 120, 60)
    lmk = np.array(
        [
            [95.0, 105.0],
            [145.0, 105.0],
            [120.0, 128.0],
            [102.0, 152.0],
            [138.0, 152.0],
        ],
        dtype=np.float32,
    )
    M = estimate_norm_fast(lmk, image_size=112)
    assert M.shape == (2, 3)
    crop = norm_crop_fast(img, lmk, image_size=112)
    assert crop.shape == (112, 112, 3)
    assert crop.dtype == np.uint8

    # Equivalence against insightface's face_align if installed
    try:
        from insightface.utils import face_align  # type: ignore

        ref_crop = face_align.norm_crop(img, landmark=lmk, image_size=112)
        diff = float(np.max(np.abs(crop.astype(np.int32) - ref_crop.astype(np.int32))))
        assert diff <= 2.0
    except ImportError:
        pass

    pack_dir = resolve_model_pack_dir("buffalo_l")
    if pack_dir is not None and (pack_dir / "det_10g.onnx").is_file() and (pack_dir / "w600k_r50.onnx").is_file():
        import onnx

        det_bytes = patch_scrfd_for_batching(pack_dir / "det_10g.onnx")
        det_model = onnx.load_model_from_string(det_bytes)
        bad_transposes = [
            n
            for n in det_model.graph.node
            if n.op_type == "Transpose"
            and any(a.name == "perm" and list(a.ints) == [2, 3, 0, 1] for a in n.attribute)
        ]
        assert bad_transposes == []
        assert det_model.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "N"

        arc_bytes = patch_arcface_for_batching(pack_dir / "w600k_r50.onnx")
        arc_model = onnx.load_model_from_string(arc_bytes)
        graph_outs = {o.name for o in arc_model.graph.output}
        trailing_bns = [
            n for n in arc_model.graph.node if n.op_type == "BatchNormalization" and n.output[0] in graph_outs
        ]
        assert trailing_bns == []
        assert arc_model.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "N"


def test_detection_checkpoint_resume_invalidation_and_windows_cleanup(tmp_path):
    work_dir = tmp_path / "face_detection_output"
    h1 = compute_settings_hash(
        model_name="buffalo_l",
        det_size=(640, 640),
        recursive=True,
        min_face_size=50,
        min_confidence=0.7,
        min_face_ratio=0.005,
        foreground_ratio_threshold=0.05,
        blur_threshold=50,
    )
    h2 = compute_settings_hash(
        model_name="buffalo_l",
        det_size=(640, 640),
        recursive=False,
        min_face_size=50,
        min_confidence=0.7,
        min_face_ratio=0.005,
        foreground_ratio_threshold=0.05,
        blur_threshold=50,
    )
    assert h1 != h2

    emb1 = _make_unit_emb(1)
    emb2 = _make_unit_emb(2)

    # Session 1: partial progress (incomplete)
    ckpt1 = DetectionCheckpoint(
        work_dir, settings_hash=h1, total_images=3, input_folder=str(tmp_path), resume=True
    )
    assert ckpt1.resumed is False
    ckpt1.record_batch(
        [
            ("a.jpg", 100, 10, 1, "ok"),
            ("b.jpg", 200, 20, 1, "ok"),
        ],
        [
            ("a.jpg", 0, 1.0, 2.0, 51.0, 52.0, 2500.0, 120.0, 0.95, emb1.tobytes(), ""),
            ("b.jpg", 0, 3.0, 4.0, 53.0, 54.0, 2500.0, 140.0, 0.91, emb2.tobytes(), ""),
        ],
    )
    ckpt1.close()

    info_mid = inspect_checkpoint(work_dir, settings_hash=h1)
    assert info_mid is not None
    assert info_mid["compatible"] is True
    assert info_mid["completed"] is False
    assert info_mid["processed_count"] == 2
    assert info_mid["face_count"] == 2

    # Incompatible settings hash detection
    info_bad = inspect_checkpoint(work_dir, settings_hash=h2)
    assert info_bad is not None
    assert info_bad["compatible"] is False

    # Session 2: resume cleanly & complete
    ckpt2 = DetectionCheckpoint(
        work_dir, settings_hash=h1, total_images=3, input_folder=str(tmp_path), resume=True
    )
    assert ckpt2.resumed is True
    assert set(ckpt2.load_processed_map().keys()) == {"a.jpg", "b.jpg"}
    ckpt2.record_batch([("c.jpg", 300, 30, 0, "ok")], [])
    ckpt2.mark_completed()
    recs, mat = ckpt2.load_all_faces()
    assert len(recs) == 2
    assert mat.shape == (2, 512)
    assert np.allclose(mat[0], emb1, atol=1e-6)
    ckpt2.close()

    info_done = inspect_checkpoint(work_dir, settings_hash=h1)
    assert info_done is not None and info_done["completed"] is True

    # Must release Windows SQLite/WAL handles completely on close()
    shutil.rmtree(work_dir)
    assert not work_dir.exists()


@pytest.mark.parametrize("force_ivf_k", [None, 8])
def test_clustering_exact_and_ivf_regimes(force_ivf_k):
    rng = np.random.default_rng(42)
    n_people = 15
    faces_per_person = 18  # 270 total >= 64*... cleanly testable in both exact and IVF=8
    centers = rng.standard_normal((n_people, 512)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    true_labels = np.repeat(np.arange(n_people, dtype=np.int32), faces_per_person)
    noise = rng.standard_normal((len(true_labels), 512)).astype(np.float32)
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    embs = 0.88 * centers[true_labels] + 0.45 * noise
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    labels_a = cluster_face_embeddings(embs, similarity_threshold=0.50, force_ivf_k=force_ivf_k)
    labels_b = cluster_face_embeddings(embs, similarity_threshold=0.50, force_ivf_k=force_ivf_k)
    assert labels_a is not None and labels_b is not None
    assert np.array_equal(labels_a, labels_b)
    assert int(np.max(labels_a)) + 1 == n_people

    # Each ground-truth person maps cleanly onto one unique predicted cluster
    for pid in range(n_people):
        slice_lbls = labels_a[pid * faces_per_person : (pid + 1) * faces_per_person]
        assert len(np.unique(slice_lbls)) == 1

    # Stop event cancellation returns None
    ev = threading.Event()
    ev.set()
    assert cluster_face_embeddings(embs, stop_event=ev, force_ivf_k=force_ivf_k) is None


@pytest.mark.parametrize("force_ivf_k", [None, 8])
def test_clustering_photo_ids_cannot_link_and_guarded_merges(force_ivf_k):
    basis = np.eye(128, 512, dtype=np.float32)
    rng = np.random.default_rng(77)
    vecs = []
    pids = []
    tags = []

    def _add(v: np.ndarray, pid: str, tag: str) -> None:
        vn = np.asarray(v, dtype=np.float32)
        vn = vn / np.linalg.norm(vn)
        vecs.append(vn)
        pids.append(pid)
        tags.append(tag)

    # 1. Lookalike A vs B + high-matching later bridge (must pick B, not break onto A)
    v_a = basis[0]
    v_b = 0.44 * basis[0] + math.sqrt(1.0 - 0.44**2) * basis[1]
    v_bridge = 0.53 * basis[0] + math.sqrt(1.0 - 0.53**2) * basis[1]
    for k in range(6):
        _add(v_a, f"a_{k}.jpg", "A")
    for k in range(6):
        _add(v_b, f"b_{k}.jpg", "B")
    _add(v_bridge, "bridge_b.jpg", "B_bridge")

    # 2. Same-photo cannot-link: identical embeddings from the same photo must stay split
    _add(basis[2], "shared_collision.jpg", "COLL_0")
    _add(basis[2], "shared_collision.jpg", "COLL_1")

    # 3. Medium-to-medium split merge (cooccur == 0, strong centroid + top3)
    for k in range(4):
        _add(basis[3] + 0.04 * basis[20 + k], f"c1_{k}.jpg", "C")
    v_c2 = 0.65 * basis[3] + math.sqrt(1.0 - 0.65**2) * basis[4]
    for k in range(4):
        _add(v_c2 + 0.04 * basis[24 + k], f"c2_{k}.jpg", "C")

    # 4. Singleton-to-singleton merge
    _add(basis[5], "d1.jpg", "D")
    _add(0.60 * basis[5] + 0.80 * basis[6], "d2.jpg", "D")

    # 5. Lookalike medium anti-chaining guard (bridge top3~0.53, cent~0.46 -> must NOT merge)
    for k in range(4):
        _add(basis[7], f"e1_{k}.jpg", "E1")
    v_e2_far = 0.40 * basis[7] + math.sqrt(1.0 - 0.40**2) * basis[8]
    v_e2_near = 0.53 * basis[7] + math.sqrt(1.0 - 0.53**2) * basis[8]
    for k in range(2):
        _add(v_e2_far, f"e2_f_{k}.jpg", "E2")
    for k in range(2):
        _add(v_e2_near, f"e2_n_{k}.jpg", "E2")

    # 6. High-similarity clusters sharing one photo_id must NOT merge
    v_f2 = 0.82 * basis[9] + math.sqrt(1.0 - 0.82**2) * basis[10]
    for k in range(4):
        pid = "cooccur_f.jpg" if k == 0 else f"f1_{k}.jpg"
        _add(basis[9], pid, "F1")
    for k in range(4):
        pid = "cooccur_f.jpg" if k == 0 else f"f2_{k}.jpg"
        _add(v_f2, pid, "F2")

    # Pad to >= 260 faces with distinct well-separated identities so force_ivf_k=8 activates cleanly
    for p in range(45):
        center = rng.standard_normal(512).astype(np.float32)
        center[:30] = 0.0
        center /= np.linalg.norm(center)
        for j in range(5):
            _add(center, f"pad_{p}_{j}.jpg", f"PAD_{p}")

    embs = np.vstack(vecs)
    labels = cluster_face_embeddings(
        embs, similarity_threshold=0.50, photo_ids=pids, force_ivf_k=force_ivf_k
    )
    assert labels is not None

    by_tag: dict[str, set[int]] = {}
    by_photo: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels.tolist()):
        by_tag.setdefault(tags[idx], set()).add(lbl)
        by_photo.setdefault(pids[idx], []).append(lbl)

    # Zero same-photo collisions anywhere
    for pid, pid_lbls in by_photo.items():
        assert len(pid_lbls) == len(set(pid_lbls)), f"Same-photo collision on {pid}: {pid_lbls}"

    # No-break bridge joins B, not A
    assert len(by_tag["A"]) == 1
    assert len(by_tag["B"]) == 1
    assert by_tag["A"].isdisjoint(by_tag["B"])
    assert by_tag["B_bridge"] == by_tag["B"]

    # Pass 2 merges C and D, rejects lookalike E1/E2 and co-occurring F1/F2
    assert len(by_tag["C"]) == 1
    assert len(by_tag["D"]) == 1
    assert len(by_tag["E1"]) == 1 and len(by_tag["E2"]) == 1
    assert by_tag["E1"].isdisjoint(by_tag["E2"])
    assert by_tag["F1"].isdisjoint(by_tag["F2"])


@pytest.mark.parametrize("force_ivf_k", [None, 8])
def test_clustering_universal_small_cluster_anti_chain_guard(force_ivf_k):
    """Ensure a tight 2-face lookalike below top3 floor never merges regardless of order."""
    basis = np.eye(64, 512, dtype=np.float32)
    rng = np.random.default_rng(101)
    vecs = []
    pids = []
    tags = []

    def _add(v: np.ndarray, pid: str, tag: str) -> None:
        vn = np.asarray(v, dtype=np.float32)
        vn = vn / np.linalg.norm(vn)
        vecs.append(vn)
        pids.append(pid)
        tags.append(tag)

    # Boy cluster (5 faces around basis[0])
    for k in range(5):
        _add(basis[0] + 0.05 * basis[10 + k], f"boy_{k}.jpg", "BOY")

    # Lookalike cluster (2 tight faces, ~0.73 self-sim, ~0.38 top3 to Boy < 0.425 sm_thresh, ~0.41 cent >= 0.35)
    b_orth = math.sqrt(1.0 - 0.38**2 - 0.85**2)
    _add(0.38 * basis[0] + 0.85 * basis[1] + b_orth * basis[2], "girl_0.jpg", "GIRL")
    _add(0.38 * basis[0] + 0.85 * basis[1] - b_orth * basis[2], "girl_1.jpg", "GIRL")

    # Reorder so girl_0 immediately follows boy_0 before the remaining boy/girl faces arrive
    order_vecs = [vecs[0], vecs[5], vecs[6], vecs[1], vecs[2], vecs[3], vecs[4]]
    order_pids = [pids[0], pids[5], pids[6], pids[1], pids[2], pids[3], pids[4]]
    order_tags = [tags[0], tags[5], tags[6], tags[1], tags[2], tags[3], tags[4]]
    vecs, pids, tags = order_vecs, order_pids, order_tags

    # Pad to >= 260 faces so force_ivf_k=8 activates cleanly
    for p in range(52):
        c = rng.standard_normal(512).astype(np.float32)
        c[:20] = 0.0
        c /= np.linalg.norm(c)
        for j in range(5):
            _add(c, f"pad_{p}_{j}.jpg", f"PAD_{p}")

    labels = cluster_face_embeddings(
        np.vstack(vecs), similarity_threshold=0.50, photo_ids=pids, force_ivf_k=force_ivf_k
    )
    assert labels is not None
    boy_lbls = {labels[i] for i, t in enumerate(tags) if t == "BOY"}
    girl_lbls = {labels[i] for i, t in enumerate(tags) if t == "GIRL"}
    assert len(boy_lbls) == 1
    assert len(girl_lbls) == 1
    assert boy_lbls.isdisjoint(girl_lbls)


@pytest.mark.parametrize("force_ivf_k", [None, 8])
def test_clustering_universal_consolidation_and_ivf_guards(force_ivf_k):
    """Verify Exact & IVF parity for the 3 size-continuous universal clustering rules."""
    basis = np.eye(128, 512, dtype=np.float32)
    rng = np.random.default_rng(202)
    vecs, pids, tags = [], [], []

    def _add(v: np.ndarray, pid: str, tag: str) -> None:
        vn = np.asarray(v, dtype=np.float32)
        vn = vn / np.linalg.norm(vn)
        vecs.append(vn)
        pids.append(pid)
        tags.append(tag)

    # 1. Multi <-> Multi (4f vs 4f) with cent >= 0.50 and top3 >= 0.50 -> must merge
    for k in range(2):
        _add(0.90 * basis[0] + 0.4359 * basis[1], f"m1a_{k}.jpg", "MED_MERGE")
    for k in range(2):
        _add(0.90 * basis[0] - 0.4359 * basis[1], f"m1b_{k}.jpg", "MED_MERGE")
    for k in range(2):
        _add(0.50 * basis[0] + 0.24 * basis[1] + 0.78 * basis[2] + 0.289 * basis[3], f"m2a_{k}.jpg", "MED_MERGE")
    for k in range(2):
        _add(0.50 * basis[0] - 0.24 * basis[1] + 0.78 * basis[2] - 0.289 * basis[3], f"m2b_{k}.jpg", "MED_MERGE")

    # 2. Small (2f) <-> Multi (5f) with self-sim 0.625, top3 ~ 0.470 >= 0.425, cent >= 0.35 -> must merge
    sm_orth = math.sqrt(1.0 - 0.50**2 - 0.75**2)
    _add(0.50 * basis[4] + 0.75 * basis[5] + sm_orth * basis[6], "sm_s0.jpg", "SMALL_MERGE")
    _add(0.50 * basis[4] + 0.75 * basis[5] - sm_orth * basis[6], "sm_s1.jpg", "SMALL_MERGE")
    for k in range(5):
        _add(0.94 * basis[4] + 0.341 * basis[20 + k], f"sm_m_{k}.jpg", "SMALL_MERGE")

    # 3. High-max single-link bridge (1f) with cent < 0.35 must NOT bridge into unrelated cluster
    for k in range(5):
        _add(basis[7], f"hm_c_{k}.jpg", "HMAX_A")
    _add(0.85 * basis[7] + math.sqrt(1.0 - 0.85**2) * basis[8], "hm_outlier.jpg", "HMAX_A")
    _add(0.24 * basis[7] + 0.85 * basis[8] + math.sqrt(max(0.0, 1.0 - 0.24**2 - 0.85**2)) * basis[9], "hm_diff.jpg", "HMAX_DIFF")

    # 4. Near-miss child clusters (4f vs 3f) with cent > 0.50 but top3 < 0.50 -> must NEVER merge even in IVF Phase 2
    for k in range(4):
        _add(0.97 * basis[10] + 0.243 * basis[40 + k], f"ch1_{k}.jpg", "CHILD_A")
    _add(0.49 * basis[10] + 0.70 * basis[11] + 0.519 * basis[12], "ch2_0.jpg", "CHILD_B")
    _add(0.49 * basis[10] + 0.70 * basis[11] - 0.519 * basis[12], "ch2_1.jpg", "CHILD_B")
    _add(0.49 * basis[10] + 0.872 * basis[11], "ch2_2.jpg", "CHILD_B")

    # Pad to >= 260 faces so force_ivf_k=8 activates cleanly
    for p in range(52):
        c = rng.standard_normal(512).astype(np.float32)
        c[:45] = 0.0
        c /= np.linalg.norm(c)
        for j in range(5):
            _add(c, f"pad_{p}_{j}.jpg", f"PAD_{p}")

    labels = cluster_face_embeddings(
        np.vstack(vecs), similarity_threshold=0.50, photo_ids=pids, force_ivf_k=force_ivf_k
    )
    assert labels is not None
    by_tag = {
        tag: {int(labels[i]) for i, t in enumerate(tags) if t == tag}
        for tag in ("MED_MERGE", "SMALL_MERGE", "HMAX_A", "HMAX_DIFF", "CHILD_A", "CHILD_B")
    }
    assert len(by_tag["MED_MERGE"]) == 1
    assert len(by_tag["SMALL_MERGE"]) == 1
    assert by_tag["HMAX_A"].isdisjoint(by_tag["HMAX_DIFF"])
    assert len(by_tag["CHILD_A"]) == 1 and len(by_tag["CHILD_B"]) == 1
    assert by_tag["CHILD_A"].isdisjoint(by_tag["CHILD_B"])


# ---------------------------------------------------------------------------
# Independent Full Copies (No Hard Links) & Vectorized Merge Suggestions
# ---------------------------------------------------------------------------


def test_reorganize_produces_independent_full_copies_and_deduplicates(tmp_path):
    src_root = tmp_path / "photos"
    p_a = _make_sample_jpeg(src_root / "day1" / "photo.jpg", color=(200, 10, 10))
    p_b = _make_sample_jpeg(src_root / "day2" / "photo.jpg", color=(10, 200, 10))
    orig_a_bytes = p_a.read_bytes()

    work_dir = tmp_path / "work"
    out_dir = tmp_path / "organized"
    work_dir.mkdir()

    emb = _make_unit_emb(99)
    ckpt = DetectionCheckpoint(
        work_dir, settings_hash="test", total_images=2, input_folder=str(src_root), resume=False
    )
    ckpt.record_batch(
        [
            (str(p_a), p_a.stat().st_size, p_a.stat().st_mtime_ns, 1, "ok"),
            (str(p_b), p_b.stat().st_size, p_b.stat().st_mtime_ns, 1, "ok"),
        ],
        [
            (str(p_a), 0, 10.0, 10.0, 70.0, 70.0, 3600.0, 120.0, 0.95, emb.tobytes(), ""),
            (str(p_b), 0, 10.0, 10.0, 70.0, 70.0, 3600.0, 120.0, 0.94, emb.tobytes(), ""),
        ],
    )
    ckpt.mark_completed()
    ckpt.close()

    persons, organized_dir = reorganize_by_person(
        str(work_dir),
        input_folder=str(src_root),
        final_output_folder=str(out_dir),
        similarity_threshold=0.50,
    )
    assert len(persons) == 1
    person_dir = Path(organized_dir) / "rename_0"
    copied_1 = person_dir / "photo.jpg"
    copied_2 = person_dir / "photo_2.jpg"
    assert copied_1.is_file()
    assert copied_2.is_file()
    assert (person_dir / "rename_0_representative_face.jpg").is_file()

    # Must be full independent copies (never hard links)
    st_src = os.stat(p_a)
    st_dst = os.stat(copied_1)
    assert st_src.st_ino != st_dst.st_ino
    assert st_dst.st_nlink == 1

    # Editing an organized copy must NEVER modify the source image
    copied_1.write_bytes(b"EDITED_IMAGE_BYTES")
    assert p_a.read_bytes() == orig_a_bytes


def test_vectorized_compute_merge_suggestions_parity():
    rng = np.random.default_rng(1234)
    embs = {}
    counts = {}
    for i in range(40):
        v = rng.standard_normal(512).astype(np.float32)
        embs[f"rename_{i}"] = (v / np.linalg.norm(v)).tolist()
        counts[f"rename_{i}"] = (i % 7) + 1
    # High-similarity pair + edge-boundary pair + mixed-dimension folder
    base_v = np.asarray(embs["rename_0"], dtype=np.float32)
    embs["rename_1"] = (base_v * 0.92 + _make_unit_emb(77) * 0.25).tolist()
    embs["rename_2"] = base_v.copy().tolist()
    embs["odd_dim"] = [0.5, 0.5, 0.707]
    counts["odd_dim"] = 5
    dismissed = {("rename_0", "rename_2")}

    def _brute(rep_embs, min_pct, folder_counts, dismissed_set):
        names = sorted(rep_embs.keys())
        nv = {
            k: np.asarray(v, dtype=np.float32) / np.linalg.norm(v)
            for k, v in rep_embs.items()
        }
        cands = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                na, nb = names[i], names[j]
                if nv[na].shape != nv[nb].shape:
                    continue
                if tuple(sorted((na, nb))) in dismissed_set:
                    continue
                cos = float(np.dot(nv[na], nv[nb]))
                pct = face_cosine_to_match_pct(cos)
                if pct > min_pct:
                    ca, cb = folder_counts[na], folder_counts[nb]
                    if (cb, na.lower()) > (ca, nb.lower()) and cb != ca:
                        l, r = nb, na
                    elif ca == cb and nb.lower() < na.lower():
                        l, r = nb, na
                    else:
                        l, r = na, nb
                    cands.append((pct, ca + cb, l, r, cos))
        cands.sort(key=lambda x: (-x[0], -x[1], x[2].lower(), x[3].lower()))
        used = set()
        out = []
        for pct, _, l, r, cos in cands:
            if l in used or r in used:
                continue
            used.add(l)
            used.add(r)
            out.append({"left": l, "right": r, "similarity_pct": round(pct, 1), "cosine": round(cos, 4)})
        return out

    for thresh in (50, 75, 80, 90, 99, 100):
        vec_res = compute_merge_suggestions(
            embs, min_similarity_pct=float(thresh), folder_counts=counts, dismissed_pairs=dismissed
        )
        ref_res = _brute(embs, float(thresh), counts, dismissed)
        assert vec_res == ref_res


# ---------------------------------------------------------------------------
# UI Tests: Merge Slider, Honest Progress Strip, Resume UX & Pagination
# ---------------------------------------------------------------------------


def test_merge_threshold_slider_live_sync_and_filtering(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    out_dir = tmp_path / "all_images_processed"
    for name in ("rename_0", "rename_1"):
        pdir = out_dir / name
        pdir.mkdir(parents=True)
        _make_sample_jpeg(pdir / f"{name}_representative_face.jpg")
        _make_sample_jpeg(pdir / "img.jpg")

    v0 = _make_unit_emb(10)
    # Cosine ~0.39 -> calibrated score ~81.9%
    v_close = 0.39 * v0 + math.sqrt(max(0.0, 1.0 - 0.39**2)) * _make_unit_emb(11)
    v_close = v_close / np.linalg.norm(v_close)
    with open(out_dir / "person_rep_embeddings.pkl", "wb") as fh:
        pickle.dump({"rename_0": v0.tolist(), "rename_1": v_close.tolist()}, fh)

    window = SortMomentsApp()
    try:
        window.main_view.load_person_folders(str(out_dir))
        qapp.processEvents()
        assert len(window.main_view.merge_suggestions) == 1

        # Raising gallery slider above ~82% filters out the pair live & syncs SettingsView
        window.main_view.merge_threshold_slider.setValue(90)
        qapp.processEvents()
        assert len(window.main_view.merge_suggestions) == 0
        assert window.settings_view.get_settings()["merge_suggestion_threshold"] == 90

        # Lowering gallery slider back to 75% restores the suggestion immediately
        window.main_view.merge_threshold_slider.setValue(75)
        qapp.processEvents()
        assert len(window.main_view.merge_suggestions) == 1
        assert window.settings_view.get_settings()["merge_suggestion_threshold"] == 75
    finally:
        window.close()
        window.deleteLater()


def test_live_progress_strip_units_eta_and_resumed_badge(qapp):
    strip = LiveProgressStrip()
    strip.start_run()
    strip.update_stage_progress(
        {
            "step": 1,
            "substage": "detect",
            "current": 400,
            "total": 1600,
            "unit": "photos",
            "percent": 18,
            "message": "Processed IMG_0400.jpg",
            "faces_found": 912,
            "resumed_count": 300,
            "rate": 32.5,
            "eta_seconds": 3665.0,  # >= 1 hour -> HH:MM:SS
        }
    )
    qapp.processEvents()

    assert strip.step_pill.text() == "Step 1/3"
    assert strip.counter_label.text() == "400 / 1,600 photos"
    assert strip.progress_bar.value() == 18
    assert not strip.resumed_badge.isHidden()
    assert "Resumed (300 cached)" in strip.resumed_badge.text()
    meta = strip.meta_label.text()
    assert "912 faces" in meta
    assert "32.5 img/s" in meta
    assert "ETA 01:01:05" in meta

    # File-copy stage switches unit to files & files/s without resumed badge
    strip.update_stage_progress(
        {
            "step": 2,
            "substage": "copy",
            "current": 250,
            "total": 500,
            "unit": "files",
            "percent": 91,
            "message": "Copying files",
            "faces_found": 912,
            "resumed_count": 0,
            "rate": 45.0,
            "eta_seconds": 5.5,
        }
    )
    assert strip.counter_label.text() == "250 / 500 files"
    assert strip.resumed_badge.isHidden()
    assert "45.0 files/s" in strip.meta_label.text()
    assert "ETA 00:06" in strip.meta_label.text()
    strip.deleteLater()


def test_crash_safe_resume_ui_and_gallery_pagination(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))
    folder = tmp_path / "album"
    _make_sample_jpeg(folder / "p1.jpg")
    _make_sample_jpeg(folder / "p2.jpg")
    _make_sample_jpeg(folder / "p3.jpg")

    work_dir = folder / "face_detection_output"
    settings_hash = compute_settings_hash(
        model_name="buffalo_l",
        det_size=(640, 640),
        recursive=True,
        min_face_size=50,
        min_confidence=0.7,
        min_face_ratio=0.005,
        foreground_ratio_threshold=0.05,
        blur_threshold=50,
    )
    ckpt = DetectionCheckpoint(
        work_dir, settings_hash=settings_hash, total_images=3, input_folder=str(folder), resume=True
    )
    ckpt.record_batch([("p1.jpg", 10, 1, 0, "ok")], [])
    ckpt.close()

    bar = TopUtilityBar()
    bar.set_can_start(True)
    bar.set_resume_available(1, 3)
    assert bar.action_btn.text() == "Resume Organizing"
    assert not bar.start_fresh_btn.isHidden()
    bar.set_resume_available(0)
    assert bar.action_btn.text() == "Start Organizing"
    assert bar.start_fresh_btn.isHidden()
    bar.deleteLater()

    window = SortMomentsApp()
    try:
        window.main_view.selected_folder = os.path.normpath(str(folder))
        ckpt_info = window.main_view.check_resume_state()
        qapp.processEvents()
        assert ckpt_info is not None and ckpt_info["processed_count"] == 1
        assert window.top_bar.action_btn.text() == "Resume Organizing"
        assert not window.top_bar.start_fresh_btn.isHidden()

        # Startup/close cleanup must preserve incomplete face_detection_output for crash recovery
        window.cleanup_temp_folders_on_startup()
        window.cleanup_temp_folders_on_close()
        assert (work_dir / "checkpoint.sqlite").is_file()

        # Gallery pagination renders INITIAL_CARDS_LIMIT cards initially, then appends pages
        out_dir = tmp_path / "many_people"
        for i in range(150):
            pdir = out_dir / f"rename_{i}"
            pdir.mkdir(parents=True)
            _make_sample_jpeg(pdir / f"rename_{i}_representative_face.jpg")
            _make_sample_jpeg(pdir / "img.jpg")
        with open(out_dir / "person_rep_embeddings.pkl", "wb") as fh:
            pickle.dump({"rename_0": [1.0, 0.0]}, fh)
        window.main_view.load_person_folders(str(out_dir))
        qapp.processEvents()
        assert len(window.main_view.visible_cards) == MainView.INITIAL_CARDS_LIMIT
        assert len(window.main_view._pending_cards) == 150 - MainView.INITIAL_CARDS_LIMIT
        added = window.main_view._maybe_load_more_cards()
        assert added == 150 - MainView.INITIAL_CARDS_LIMIT
        assert len(window.main_view.visible_cards) == 150
    finally:
        window.close()
        window.deleteLater()


def test_stage_required_insightface_models_trims_unused(tmp_path):
    src = tmp_path / "buffalo_l"
    src.mkdir()
    for name in (
        "det_10g.onnx",
        "w600k_r50.onnx",
        "1k3d68.onnx",
        "2d106det.onnx",
        "genderage.onnx",
    ):
        (src / name).write_bytes(b"dummy-" + name.encode("ascii"))

    stage = tmp_path / "staged"
    result_dir = Path(build_exe.stage_required_insightface_models(str(src), str(stage)))
    assert result_dir == stage
    bundled_names = sorted(p.name for p in result_dir.iterdir())
    assert bundled_names == ["det_10g.onnx", "w600k_r50.onnx"]


# ---------------------------------------------------------------------------
# Multi-Backend (antelopev2) Selective Download & Interactive Badge / Switcher
# ---------------------------------------------------------------------------


def _build_fake_antelopev2_zip() -> bytes:
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("antelopev2/scrfd_10g_bnkps.onnx", b"SCRFD_ANTELOPE_" * 120)
        zf.writestr("antelopev2/glintr100.onnx", b"GLINTR100_WEIGHTS_" * 250)
        zf.writestr("antelopev2/1k3d68.onnx", b"UNUSED_3D_" * 300)
        zf.writestr("antelopev2/2d106det.onnx", b"UNUSED_2D_" * 100)
        zf.writestr("antelopev2/genderage.onnx", b"UNUSED_GA_" * 50)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes, headers: dict[str, str], url: str) -> None:
        self.status_code = status_code
        self.content = body
        self.headers = headers
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 262144):
        for pos in range(0, len(self.content), chunk_size):
            yield self.content[pos : pos + chunk_size]


@pytest.mark.parametrize("support_range", [True, False])
def test_selective_model_pack_download_range_and_fallback(tmp_path, monkeypatch, support_range):
    import requests
    from sortmoments.model_packs import download_model_pack, find_installed_model_dir

    zip_bytes = _build_fake_antelopev2_zip()
    final_url = "https://cdn.example.com/antelopev2.zip"
    seen_ranges: list[str] = []

    def fake_head(url, allow_redirects=True, timeout=20):
        return _FakeResponse(
            200,
            b"",
            {"Content-Length": str(len(zip_bytes))},
            final_url,
        )

    def fake_get(url, headers=None, stream=False, allow_redirects=True, timeout=30):
        hdrs = headers or {}
        if support_range and "Range" in hdrs:
            seen_ranges.append(hdrs["Range"])
            spec = hdrs["Range"].removeprefix("bytes=")
            start_s, end_s = spec.split("-")
            start_i, end_i = int(start_s), int(end_s)
            slice_bytes = zip_bytes[start_i : end_i + 1]
            return _FakeResponse(
                206,
                slice_bytes,
                {"Content-Length": str(len(slice_bytes))},
                final_url,
            )
        return _FakeResponse(
            200,
            zip_bytes,
            {"Content-Length": str(len(zip_bytes))},
            final_url,
        )

    monkeypatch.setattr(requests, "head", fake_head)
    monkeypatch.setattr(requests, "get", fake_get)

    progress_events: list[tuple[int, int, str]] = []
    dest = download_model_pack(
        "antelopev2",
        target_root=tmp_path,
        progress_callback=lambda d, t, m: progress_events.append((d, t, m)),
    )
    assert dest == tmp_path / "antelopev2"
    assert sorted(p.name for p in dest.iterdir()) == ["glintr100.onnx", "scrfd_10g_bnkps.onnx"]
    assert (dest / "scrfd_10g_bnkps.onnx").read_bytes() == b"SCRFD_ANTELOPE_" * 120
    assert (dest / "glintr100.onnx").read_bytes() == b"GLINTR100_WEIGHTS_" * 250
    assert progress_events
    if support_range:
        assert len(seen_ranges) >= 4
    assert find_installed_model_dir("antelopev2", insightface_root=tmp_path) == dest


def test_find_installed_model_dir_handles_nested_layout(tmp_path):
    from sortmoments.model_packs import find_installed_model_dir

    nested = tmp_path / "antelopev2" / "antelopev2"
    nested.mkdir(parents=True)
    (nested / "scrfd_10g_bnkps.onnx").write_bytes(b"a")
    (nested / "glintr100.onnx").write_bytes(b"b")
    assert find_installed_model_dir("antelopev2", insightface_root=tmp_path) == nested


def test_antelopev2_batched_analyzer_patches_cleanly():
    from sortmoments.model_packs import find_installed_model_dir

    pack_dir = find_installed_model_dir("antelopev2")
    if pack_dir is None:
        pytest.skip("antelopev2 not downloaded locally")

    import onnx

    det_bytes = patch_scrfd_for_batching(pack_dir / "scrfd_10g_bnkps.onnx")
    det_model = onnx.load_model_from_string(det_bytes)
    assert det_model.graph.input[0].type.tensor_type.shape.dim[0].dim_param == "N"

    rec_bytes = patch_arcface_for_batching(pack_dir / "glintr100.onnx")
    rec_model = onnx.load_model_from_string(rec_bytes)
    graph_outs = {o.name for o in rec_model.graph.output}
    trailing_bns = [
        n for n in rec_model.graph.node if n.op_type == "BatchNormalization" and n.output[0] in graph_outs
    ]
    assert trailing_bns == []


def test_model_switcher_ui_and_animated_badge(qapp, tmp_path, monkeypatch):
    from sortmoments.model_packs import MODEL_PACKS
    from ui.dialogs import ModelSwitcherDialog
    from ui.widgets import SidebarWidget

    monkeypatch.setenv("SM_CONFIG_PATH", str(tmp_path / "config.json"))

    # Sidebar badge is clickable and animates/stops cleanly without altering layout or drag rules
    sidebar = SidebarWidget(version_text="v1.1")
    clicks: list[bool] = []
    sidebar.model_switch_clicked.connect(lambda: clicks.append(True))
    assert not sidebar.model_badge.acceptDrops()
    assert "buffalo_l" in sidebar.model_badge.text()

    sidebar.model_badge.click()
    assert clicks == [True]
    sidebar.trigger_model_badge_attention()
    qapp.processEvents()
    sidebar.stop_animations()
    assert sidebar.model_badge.property("pulse") == "false"
    sidebar.deleteLater()

    # ModelSwitcherDialog switches seamlessly between installed packs and updates SortMomentsApp
    root_dir = tmp_path / "models"
    for name in ("buffalo_l", "antelopev2"):
        pdir = root_dir / name
        pdir.mkdir(parents=True)
        (pdir / MODEL_PACKS[name]["det_file"]).write_bytes(b"det")
        (pdir / MODEL_PACKS[name]["rec_file"]).write_bytes(b"rec")

    dlg = ModelSwitcherDialog(current_model="buffalo_l", target_root=str(root_dir))
    assert dlg.selected_model() == "buffalo_l"
    dlg._select_model("antelopev2")
    assert dlg.selected_model() == "antelopev2"
    assert "Switch to antelopev2" in dlg.primary_btn.text()
    dlg.accept()
    dlg.deleteLater()

    # Verify SortMomentsApp persists model_name and separates checkpoints per model
    monkeypatch.setattr(
        "photo_organizer.ModelSwitcherDialog.exec",
        lambda self: (self._select_model("antelopev2"), self.DialogCode.Accepted)[1],
    )
    window = SortMomentsApp()
    try:
        assert window.open_model_switcher() is True
        qapp.processEvents()
        assert window.settings_view.get_settings()["model_name"] == "antelopev2"
        assert "antelopev2" in window.sidebar.model_badge.text()
        assert window.main_view.settings["model_name"] == "antelopev2"
    finally:
        window.close()
        window.deleteLater()
