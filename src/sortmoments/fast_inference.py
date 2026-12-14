"""High-throughput batched ONNX Runtime inference for InsightFace buffalo_l.

Provides:
- In-memory ONNX graph patching so ``det_10g.onnx`` (SCRFD) and ``w600k_r50.onnx``
  (ArcFace) run with dynamic batch sizes on DirectML, CUDA, and CPU without
  modifying any model file on disk.
- Closed-form 5-point Umeyama similarity alignment (``norm_crop_fast``) without
  ``skimage`` deprecation overhead.
- ``BatchedFaceAnalyzer`` exposing both high-throughput batched detection /
  recognition and an InsightFace-compatible ``.get(img)`` method.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .model_packs import MODEL_PACKS, download_model_pack, find_installed_model_dir

logger = logging.getLogger("sortmoments.fast_inference")

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class FastFace:
    """Lightweight face container matching InsightFace ``Face`` attributes."""

    __slots__ = ("bbox", "kps", "det_score", "embedding", "_normed_embedding")

    def __init__(
        self,
        bbox: np.ndarray,
        det_score: float,
        kps: Optional[np.ndarray] = None,
        embedding: Optional[np.ndarray] = None,
    ) -> None:
        self.bbox = np.asarray(bbox, dtype=np.float32)
        self.det_score = float(det_score)
        self.kps = np.asarray(kps, dtype=np.float32) if kps is not None else None
        self.embedding = np.asarray(embedding, dtype=np.float32) if embedding is not None else None
        self._normed_embedding: Optional[np.ndarray] = None

    @property
    def normed_embedding(self) -> Optional[np.ndarray]:
        if self.embedding is None:
            return None
        if self._normed_embedding is None:
            norm = float(np.linalg.norm(self.embedding))
            self._normed_embedding = self.embedding / norm if norm > 0.0 else self.embedding
        return self._normed_embedding


def estimate_norm_fast(lmk: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Closed-form 2D similarity transform (Umeyama) matching ``face_align.estimate_norm``."""
    src = np.asarray(lmk, dtype=np.float64)
    if src.shape != (5, 2):
        raise ValueError(f"Expected (5, 2) landmarks, got {src.shape}")
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    elif image_size % 128 == 0:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    else:
        raise ValueError(f"Unsupported alignment image_size={image_size}")

    dst = ARCFACE_DST.astype(np.float64) * ratio
    dst[:, 0] += diff_x

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    var_src = float(np.mean(np.sum(src_c * src_c, axis=1)))
    cov = (dst_c.T @ src_c) / float(src.shape[0])
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[1] = -1.0
    r = u @ np.diag(d) @ vt
    scale = float(s @ d) / var_src if var_src > 1e-12 else 1.0
    t = dst_mean - scale * (r @ src_mean)

    mat = np.empty((2, 3), dtype=np.float64)
    mat[:, :2] = scale * r
    mat[:, 2] = t
    return mat


def norm_crop_fast(img: np.ndarray, landmark: np.ndarray, image_size: int = 112) -> np.ndarray:
    """Warp a 5-point aligned face crop matching ``insightface.utils.face_align.norm_crop``."""
    mat = estimate_norm_fast(landmark, image_size=image_size)
    return cv2.warpAffine(img, mat, (image_size, image_size), borderValue=0.0)


def patch_scrfd_for_batching(onnx_path: str | Path) -> bytes:
    """Patch SCRFD ``det_10g.onnx`` in memory to support dynamic batch size ``N``.

    Fixes the 9 output-head ``Transpose`` nodes whose exported permutation
    ``[2, 3, 0, 1]`` mixes batch elements when ``N > 1`` to ``[0, 2, 3, 1]``,
    and marks input/output batch dimensions as dynamic.
    """
    import onnx

    model = onnx.load(str(onnx_path))
    for node in model.graph.node:
        if node.op_type == "Transpose":
            for attr in node.attribute:
                if attr.name == "perm" and list(attr.ints) == [2, 3, 0, 1]:
                    attr.ints[:] = [0, 2, 3, 1]

    inp_dims = model.graph.input[0].type.tensor_type.shape.dim
    if len(inp_dims) >= 1:
        inp_dims[0].ClearField("dim_value")
        inp_dims[0].dim_param = "N"

    for idx, out in enumerate(model.graph.output):
        out_dims = out.type.tensor_type.shape.dim
        if len(out_dims) >= 1:
            out_dims[0].ClearField("dim_value")
            out_dims[0].dim_param = f"A_{idx}"

    del model.graph.value_info[:]
    return model.SerializeToString()


def patch_arcface_for_batching(onnx_path: str | Path) -> bytes:
    """Patch ArcFace ``w600k_r50.onnx`` in memory for dynamic batch size ``N`` on DirectML.

    Algebraically folds the trailing 2D ``BatchNormalization`` node into its
    preceding ``Gemm`` layer (avoiding DirectML's ``BatchNormalization_129``
    parameter error when ``N > 1``) and marks input/output dim 0 as dynamic.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(onnx_path))
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}

    # Find Gemm -> BatchNormalization pattern at graph tail
    node_by_output = {}
    for node in model.graph.node:
        for out_name in node.output:
            node_by_output[out_name] = node

    bn_to_fuse = None
    gemm_to_fuse = None
    graph_out_names = {o.name for o in model.graph.output}
    for node in model.graph.node:
        if node.op_type == "BatchNormalization" and node.output[0] in graph_out_names:
            pred = node_by_output.get(node.input[0])
            if pred is not None and pred.op_type == "Gemm":
                bn_to_fuse = node
                gemm_to_fuse = pred
                break

    if bn_to_fuse is not None and gemm_to_fuse is not None:
        eps = 1e-5
        for attr in bn_to_fuse.attribute:
            if attr.name == "epsilon":
                eps = float(attr.f)

        w = inits[gemm_to_fuse.input[1]].astype(np.float64)
        b = inits[gemm_to_fuse.input[2]].astype(np.float64)
        gamma = inits[bn_to_fuse.input[1]].astype(np.float64)
        beta = inits[bn_to_fuse.input[2]].astype(np.float64)
        mean = inits[bn_to_fuse.input[3]].astype(np.float64)
        var = inits[bn_to_fuse.input[4]].astype(np.float64)

        scale = gamma / np.sqrt(var + eps)
        trans_b = any(a.name == "transB" and a.i == 1 for a in gemm_to_fuse.attribute)
        w_fused = (w * scale[:, None] if trans_b else w * scale[None, :]).astype(np.float32)
        b_fused = ((b - mean) * scale + beta).astype(np.float32)

        for init in model.graph.initializer:
            if init.name == gemm_to_fuse.input[1]:
                init.CopyFrom(numpy_helper.from_array(w_fused, name=init.name))
            elif init.name == gemm_to_fuse.input[2]:
                init.CopyFrom(numpy_helper.from_array(b_fused, name=init.name))

        gemm_to_fuse.output[0] = bn_to_fuse.output[0]
        model.graph.node.remove(bn_to_fuse)

    for inp in model.graph.input:
        dims = inp.type.tensor_type.shape.dim
        if len(dims) >= 1:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "N"

    for out in model.graph.output:
        dims = out.type.tensor_type.shape.dim
        if len(dims) >= 1:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "N"

    del model.graph.value_info[:]
    return model.SerializeToString()


def _arcface_norm_params(onnx_path: str | Path) -> tuple[float, float]:
    """Detect whether ArcFace ONNX embeds Sub/Mul normalization in the graph."""
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        nodes = model.graph.node[:8]
        find_sub = any(n.name.startswith(("Sub", "_minus")) for n in nodes)
        find_mul = any(n.name.startswith(("Mul", "_mul")) for n in nodes)
        if find_sub and find_mul:
            return 0.0, 1.0
    except Exception:
        pass
    return 127.5, 127.5


def _distance2bbox_fast(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps_fast(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, i])
        preds.append(points[:, 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _nms_fast(dets: np.ndarray, thresh: float) -> list[int]:
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / (areas[i] + areas[rest] - inter)
        order = rest[np.where(ovr <= thresh)[0]]
    return keep


def prepare_det_blob(
    img: np.ndarray,
    det_size: tuple[int, int] = (640, 640),
    *,
    swap_rb: bool = True,
) -> tuple[np.ndarray, float]:
    """Letterbox and normalize an image into a ``(3, H, W)`` float32 SCRFD blob."""
    h, w = img.shape[:2]
    target_w, target_h = int(det_size[0]), int(det_size[1])
    im_ratio = float(h) / float(w)
    model_ratio = float(target_h) / float(target_w)
    if im_ratio > model_ratio:
        new_height = target_h
        new_width = max(1, int(new_height / im_ratio))
    else:
        new_width = target_w
        new_height = max(1, int(new_width * im_ratio))

    det_scale = float(new_height) / float(h)
    resized = cv2.resize(img, (new_width, new_height))
    det_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    det_img[:new_height, :new_width, :] = resized
    blob = cv2.dnn.blobFromImage(
        det_img,
        1.0 / 128.0,
        (target_w, target_h),
        (127.5, 127.5, 127.5),
        swapRB=swap_rb,
    )
    return blob[0], det_scale


def resolve_model_pack_dir(model_name: str = "buffalo_l", insightface_root: Optional[str] = None) -> Optional[Path]:
    """Locate or download the directory containing required ONNX files for ``model_name``."""
    installed = find_installed_model_dir(model_name, insightface_root=insightface_root)
    if installed is not None:
        return installed

    if model_name in MODEL_PACKS:
        try:
            target_root = (
                Path(insightface_root) / "models" if insightface_root else None
            )
            return download_model_pack(model_name, target_root=target_root)
        except Exception as exc:
            logger.debug("Selective download for %s failed (%s); falling back to InsightFace storage", model_name, exc)

    try:
        from insightface.utils.storage import ensure_available

        root_arg = insightface_root if insightface_root else "~/.insightface"
        resolved = Path(ensure_available("models", model_name, root=root_arg))
        spec = MODEL_PACKS.get(model_name)
        det_name = str(spec["det_file"]) if spec else "det_10g.onnx"
        rec_name = str(spec["rec_file"]) if spec else "w600k_r50.onnx"
        for cand in (resolved, resolved / model_name):
            if (cand / det_name).is_file() and (cand / rec_name).is_file():
                return cand
    except Exception as exc:
        logger.debug("Could not resolve model pack dir via InsightFace storage: %s", exc)

    return None


def _resolve_onnx_pair(model_dir: Path, model_name: str = "buffalo_l") -> tuple[Path, Path]:
    spec = MODEL_PACKS.get(model_name)
    if spec is not None:
        det_p = model_dir / str(spec["det_file"])
        rec_p = model_dir / str(spec["rec_file"])
        if det_p.is_file() and rec_p.is_file():
            return det_p, rec_p

    for candidate_spec in MODEL_PACKS.values():
        det_p = model_dir / str(candidate_spec["det_file"])
        rec_p = model_dir / str(candidate_spec["rec_file"])
        if det_p.is_file() and rec_p.is_file():
            return det_p, rec_p

    raise FileNotFoundError(f"Expected InsightFace detection and recognition ONNX files in {model_dir}")


class BatchedFaceAnalyzer:
    """High-throughput batched SCRFD + ArcFace analyzer sharing InsightFace weights."""

    def __init__(
        self,
        model_dir: str | Path,
        providers: Sequence[str],
        *,
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
        nms_thresh: float = 0.4,
    ) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        self.model_dir = Path(model_dir)
        self.model_name = str(model_name or "buffalo_l")
        self.providers = list(providers)
        self.det_size = (int(det_size[0]), int(det_size[1]))
        self.det_thresh = float(det_thresh)
        self.nms_thresh = float(nms_thresh)

        det_path, rec_path = _resolve_onnx_pair(self.model_dir, self.model_name)

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in self.providers:
            sess_opts.enable_mem_pattern = False
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        det_bytes = patch_scrfd_for_batching(det_path)
        rec_bytes = patch_arcface_for_batching(rec_path)

        self.det_session = ort.InferenceSession(det_bytes, sess_options=sess_opts, providers=self.providers)
        self.rec_session = ort.InferenceSession(rec_bytes, sess_options=sess_opts, providers=self.providers)

        active_det_prov = self.det_session.get_providers()
        self.is_gpu = any(p != "CPUExecutionProvider" for p in active_det_prov)
        self.det_batch_size = 16 if self.is_gpu else 4
        self.rec_batch_size = 32 if self.is_gpu else 8

        self.det_input_name = self.det_session.get_inputs()[0].name
        self.det_output_names = [o.name for o in self.det_session.get_outputs()]
        num_out = len(self.det_output_names)
        if num_out in (6, 9):
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = num_out == 9
        elif num_out in (10, 15):
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = num_out == 15
        else:
            raise ValueError(f"Unexpected SCRFD output count: {num_out}")

        self.rec_input_name = self.rec_session.get_inputs()[0].name
        self.rec_output_names = [o.name for o in self.rec_session.get_outputs()]
        rec_shape = self.rec_session.get_inputs()[0].shape
        self.rec_input_size = (int(rec_shape[3]), int(rec_shape[2]))
        self.rec_mean, self.rec_std = _arcface_norm_params(rec_path)

        self._center_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_anchor_centers(self, height: int, width: int, stride: int) -> np.ndarray:
        key = (height, width, stride)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached
        anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
        anchor_centers = (anchor_centers * stride).reshape((-1, 2))
        if self._num_anchors > 1:
            anchor_centers = np.stack([anchor_centers] * self._num_anchors, axis=1).reshape((-1, 2))
        self._center_cache[key] = anchor_centers
        return anchor_centers

    def detect_blobs_batch(
        self,
        blobs_nchw: np.ndarray,
        det_scales: Sequence[float],
        *,
        det_thresh: Optional[float] = None,
        max_num: int = 0,
        metric: str = "default",
    ) -> list[tuple[np.ndarray, Optional[np.ndarray]]]:
        """Run batched SCRFD detection on ``(B, 3, H, W)`` blobs."""
        batch_len = int(blobs_nchw.shape[0])
        if batch_len == 0:
            return []

        thresh = self.det_thresh if det_thresh is None else float(det_thresh)
        input_h = int(blobs_nchw.shape[2])
        input_w = int(blobs_nchw.shape[3])

        net_outs = self.det_session.run(
            self.det_output_names,
            {self.det_input_name: np.ascontiguousarray(blobs_nchw, dtype=np.float32)},
        )

        # Precompute per-stride slice sizes and anchor centers once for the batch
        fmc = self.fmc
        stride_meta: list[tuple[int, int, np.ndarray]] = []
        for stride in self._feat_stride_fpn:
            fh = input_h // stride
            fw = input_w // stride
            k_anchors = fh * fw * self._num_anchors
            centers = self._get_anchor_centers(fh, fw, stride)
            stride_meta.append((stride, k_anchors, centers))

        results: list[tuple[np.ndarray, Optional[np.ndarray]]] = []
        for b in range(batch_len):
            det_scale = float(det_scales[b])
            scores_list = []
            bboxes_list = []
            kpss_list = []

            for idx, (stride, k_anchors, centers) in enumerate(stride_meta):
                start = b * k_anchors
                end = start + k_anchors
                scores = net_outs[idx][start:end]
                pos_inds = np.where(scores >= thresh)[0]
                if pos_inds.size == 0:
                    continue

                pos_scores = scores[pos_inds]
                pos_centers = centers[pos_inds]
                bbox_preds = net_outs[idx + fmc][start:end][pos_inds] * stride
                pos_bboxes = _distance2bbox_fast(pos_centers, bbox_preds)

                scores_list.append(pos_scores)
                bboxes_list.append(pos_bboxes)

                if self.use_kps:
                    kps_preds = net_outs[idx + fmc * 2][start:end][pos_inds] * stride
                    kpss = _distance2kps_fast(pos_centers, kps_preds).reshape((-1, 5, 2))
                    kpss_list.append(kpss)

            if not scores_list:
                empty_det = np.empty((0, 5), dtype=np.float32)
                empty_kps = np.empty((0, 5, 2), dtype=np.float32) if self.use_kps else None
                results.append((empty_det, empty_kps))
                continue

            scores_cat = np.vstack(scores_list)
            order = scores_cat.ravel().argsort()[::-1]
            bboxes_cat = np.vstack(bboxes_list) / det_scale
            pre_det = np.hstack((bboxes_cat, scores_cat)).astype(np.float32, copy=False)[order, :]

            kpss_cat: Optional[np.ndarray] = None
            if self.use_kps and len(kpss_list) == len(scores_list):
                kpss_cat = (np.vstack(kpss_list) / det_scale)[order, :, :]

            keep = _nms_fast(pre_det, self.nms_thresh)
            det = pre_det[keep, :]
            if kpss_cat is not None:
                kpss_cat = kpss_cat[keep, :, :]

            if max_num > 0 and det.shape[0] > max_num:
                area = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
                cx = int(round((input_w / det_scale) / 2.0))
                cy = int(round((input_h / det_scale) / 2.0))
                offsets = np.vstack([
                    (det[:, 0] + det[:, 2]) / 2.0 - cx,
                    (det[:, 1] + det[:, 3]) / 2.0 - cy,
                ])
                offset_dist_sq = np.sum(offsets * offsets, axis=0)
                values = area if metric == "max" else area - offset_dist_sq * 2.0
                bindex = np.argsort(values)[::-1][:max_num]
                det = det[bindex, :]
                if kpss_cat is not None:
                    kpss_cat = kpss_cat[bindex, :]

            results.append((det, kpss_cat))

        return results

    def recognize_crops_batch(
        self,
        aligned_crops: Sequence[np.ndarray],
        *,
        swap_rb: bool = True,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Run batched ArcFace recognition on aligned ``(112, 112, 3)`` uint8 crops."""
        if not aligned_crops:
            return np.empty((0, 512), dtype=np.float32)

        bs = int(batch_size) if batch_size else self.rec_batch_size
        crops_list = [np.ascontiguousarray(c, dtype=np.uint8) for c in aligned_crops]
        outputs = []
        for start in range(0, len(crops_list), bs):
            chunk = crops_list[start : start + bs]
            blob = cv2.dnn.blobFromImages(
                chunk,
                1.0 / self.rec_std,
                self.rec_input_size,
                (self.rec_mean, self.rec_mean, self.rec_mean),
                swapRB=swap_rb,
            )
            blob = np.ascontiguousarray(blob, dtype=np.float32)
            out = self.rec_session.run(self.rec_output_names, {self.rec_input_name: blob})[0]
            outputs.append(np.asarray(out, dtype=np.float32))
        return np.vstack(outputs)

    def get(
        self,
        img: np.ndarray,
        max_num: int = 0,
        det_metric: str = "default",
        *,
        swap_rb: bool = True,
    ) -> list[FastFace]:
        """Single-image InsightFace-compatible detection + embedding pass."""
        if img is None or getattr(img, "size", 0) == 0:
            return []
        blob, det_scale = prepare_det_blob(img, det_size=self.det_size, swap_rb=swap_rb)
        dets, kpss = self.detect_blobs_batch(
            blob[None, ...],
            [det_scale],
            max_num=max_num,
            metric=det_metric,
        )[0]
        if dets.shape[0] == 0:
            return []

        crops = []
        faces = []
        for idx in range(dets.shape[0]):
            kps = kpss[idx] if kpss is not None else None
            face = FastFace(bbox=dets[idx, :4], det_score=float(dets[idx, 4]), kps=kps)
            faces.append(face)
            if kps is not None:
                crops.append(norm_crop_fast(img, kps, image_size=self.rec_input_size[0]))

        if crops and len(crops) == len(faces):
            embeddings = self.recognize_crops_batch(crops, swap_rb=swap_rb)
            for face, emb in zip(faces, embeddings):
                face.embedding = emb

        return faces
