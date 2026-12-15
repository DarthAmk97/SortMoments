"""Scalable vectorized pure-NumPy face clustering for large photo libraries.

Provides a deterministic two-regime pipeline for ``reorganize_by_person``:

- **Exact vectorized regime** (``N <= 12,000`` and ``force_ivf_k is None``):
  Evaluates all non-colliding candidate clusters in Pass 1 (selecting the
  highest ``mean(top_3)`` affinity without premature early-break) while
  enforcing per-photo cannot-link constraints via ``photo_ids``, followed by a
  size-continuous agglomerative Pass 2 (covering ``1<->1``, ``small->multi``,
  and ``multi<->multi`` merges using uniform centroid + top-3 linkage).
- **Large-scale IVF + top-3 exemplar regime** (``N > 12,000`` or
  ``force_ivf_k is not None``):
  1. Coarse spherical IVF partitioning into ``k`` buckets.
  2. Within-bucket exemplar clustering using up to ``max_exemplars`` diverse
     poses, best-match ``mean(top_3)`` selection, ``photo_ids`` cannot-link
     enforcement, and a centroid-checked fast path.
  3. Cross-bucket union-find merging with uniform centroid + top-3 guards and
     cannot-link verification.
  4. Cross-bucket ``small->any`` and ``multi<->multi`` cluster refinement over
     exemplars and centroids.
  5. Deterministic canonical re-indexing ordered by earliest face occurrence.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import logging
import math
import threading
from typing import Any, Callable, Optional, Sequence

import numpy as np

logger = logging.getLogger("sortmoments.clustering")

ClusteringProgressCallback = Callable[[int, int, str], None]

EXACT_REGIME_MAX_FACES = 12_000


@dataclass(frozen=True)
class _ClusterMergeGuards:
    """Universal anti-chaining similarity guards derived from cluster parameters."""

    sim_thresh: float
    sm_thresh: float
    cent_floor: float
    min_cent_gate: float


def _build_merge_guards(sim_thresh: float, sm_thresh: float) -> _ClusterMergeGuards:
    cent_floor = sim_thresh * 0.70
    min_cent_gate = min(sm_thresh, cent_floor) - 1e-4
    return _ClusterMergeGuards(
        sim_thresh=sim_thresh,
        sm_thresh=sm_thresh,
        cent_floor=cent_floor,
        min_cent_gate=min_cent_gate,
    )


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray(arr / safe, dtype=np.float32)


def _sets_disjoint(sa: set[int], sb: set[int]) -> bool:
    if not sa or not sb:
        return True
    if len(sa) > len(sb):
        sa, sb = sb, sa
    return sa.isdisjoint(sb)


def _encode_photo_ids(photo_ids: Optional[Sequence[Any]], n: int) -> Optional[np.ndarray]:
    if photo_ids is None:
        return None
    if len(photo_ids) != n:
        raise ValueError(f"photo_ids length ({len(photo_ids)}) must match embeddings ({n})")
    pmap: dict[Any, int] = {}
    out = np.full(n, -1, dtype=np.int32)
    for idx, val in enumerate(photo_ids):
        if val is None or val == "":
            continue
        pid = pmap.get(val)
        if pid is None:
            pid = len(pmap)
            pmap[val] = pid
        out[idx] = pid
    return out


def _top3_affinity(sims: np.ndarray) -> tuple[float, float]:
    """Return ``(top3_or_max_affinity, max_sim)`` for a single cluster's member sims."""
    mx = float(np.max(sims))
    if sims.size > 3:
        return float(np.mean(np.partition(sims, -3)[-3:])), mx
    return mx, mx


def _pair_top3_and_max(ea: np.ndarray, eb: np.ndarray) -> tuple[float, float]:
    """Return ``(mean_top3_cross_sim, max_cross_sim)`` between two member/exemplar sets."""
    cross = ea @ eb.T
    flat = cross.ravel()
    mx = float(np.max(flat))
    if flat.size <= 3:
        top3 = float(np.mean(flat))
    else:
        top3 = float(np.mean(np.partition(flat, -3)[-3:]))
    return top3, mx


def _score_cluster_pair(
    len_a: int,
    len_b: int,
    cent_sim: float,
    top3: float,
    _mx: float,
    *,
    small_cluster_threshold: int,
    guards: _ClusterMergeGuards,
) -> float:
    """Return merge priority ``>= 0.0`` if cluster pair passes universal linkage rules.

    Three size-continuous rules scaled strictly from ``similarity_threshold`` and
    ``small_merge_ratio``:
      1. ``1 <-> 1`` singletons: ``cent_sim >= sm_thresh``.
      2. Small cluster (``min_l <= small_cluster_threshold``):
         ``top3 >= sm_thresh and cent_sim >= cent_floor``.
      3. Multi-face clusters (``min_l > small_cluster_threshold``):
         ``cent_sim >= sim_thresh and top3 >= sim_thresh``.
    """
    min_l = min(len_a, len_b)
    max_l = max(len_a, len_b)

    if max_l == 1:
        return cent_sim if cent_sim >= guards.sm_thresh else -1.0

    if min_l <= small_cluster_threshold:
        if top3 >= guards.sm_thresh and cent_sim >= guards.cent_floor:
            return 0.55 * top3 + 0.45 * cent_sim
        return -1.0

    if cent_sim >= guards.sim_thresh and top3 >= guards.sim_thresh:
        return 0.55 * cent_sim + 0.45 * top3
    return -1.0


def _merge_exemplar_lists(ex_lists: list[list[int]], ra: int, rb: int, cap: int) -> None:
    """Append up to ``cap`` exemplars from ``rb`` into ``ra`` and clear ``rb``."""
    if len(ex_lists[ra]) < cap and ex_lists[rb]:
        ex_lists[ra].extend(ex_lists[rb][: cap - len(ex_lists[ra])])
    ex_lists[rb].clear()


def _train_spherical_ivf(embs: np.ndarray, k: int) -> np.ndarray:
    """Train ``k`` deterministic unit-norm coarse centroids via mini-batch spherical k-means."""
    n = embs.shape[0]
    rng = np.random.default_rng(0)
    sample_n = min(n, max(8192, k * 48))
    if n > sample_n:
        sample_idx = rng.choice(n, size=sample_n, replace=False)
        sample = embs[sample_idx]
    else:
        sample = embs

    init_idx = rng.choice(sample.shape[0], size=k, replace=False)
    coarse = sample[init_idx].copy()

    for _ in range(4):
        assign = np.argmax(sample @ coarse.T, axis=1)
        order_a = np.argsort(assign, kind="mergesort")
        a_sorted = assign[order_a]
        uniq_a, starts_a = np.unique(a_sorted, return_index=True)
        new_coarse = np.zeros_like(coarse)
        new_coarse[uniq_a] = np.add.reduceat(sample[order_a], starts_a, axis=0)
        norms = np.linalg.norm(new_coarse, axis=1, keepdims=True)
        empty = norms[:, 0] == 0.0
        if np.any(empty):
            fill_idx = rng.choice(sample.shape[0], size=int(np.sum(empty)), replace=False)
            new_coarse[empty] = sample[fill_idx]
            norms = np.linalg.norm(new_coarse, axis=1, keepdims=True)
        coarse = new_coarse / np.where(norms > 0.0, norms, 1.0)

    return np.ascontiguousarray(coarse, dtype=np.float32)


def _ivf_post_buckets(vectors: np.ndarray, coarse: np.ndarray, probe_k: int) -> list[list[int]]:
    """Assign each row of ``vectors`` to its ``probe_k`` nearest coarse IVF buckets."""
    k = int(coarse.shape[0])
    total = int(vectors.shape[0])
    bucket_posts: list[list[int]] = [[] for _ in range(k)]
    for s0 in range(0, total, 8192):
        s1 = min(s0 + 8192, total)
        cs = vectors[s0:s1] @ coarse.T
        if probe_k >= k:
            for sid in range(s0, s1):
                for bk in range(k):
                    bucket_posts[bk].append(sid)
        else:
            tp = np.argpartition(cs, -probe_k, axis=1)[:, -probe_k:]
            for idx_local, row_tp in enumerate(tp.tolist()):
                sid = s0 + idx_local
                for bk in row_tp:
                    bucket_posts[bk].append(sid)
    return bucket_posts


def _canonical_reindex(raw_labels: np.ndarray, n: int) -> np.ndarray:
    """Re-index cluster labels deterministically by earliest face index."""
    if n == 0:
        return np.empty(0, dtype=np.int32)
    uniq_labels = np.unique(raw_labels)
    max_lbl = int(np.max(uniq_labels)) + 1
    min_pos = np.full(max_lbl, n, dtype=np.int64)
    np.minimum.at(min_pos, raw_labels, np.arange(n, dtype=np.int64))
    ordered_clusters = uniq_labels[np.argsort(min_pos[uniq_labels], kind="mergesort")]
    canonical_map = np.empty(max_lbl, dtype=np.int32)
    canonical_map[ordered_clusters] = np.arange(len(ordered_clusters), dtype=np.int32)
    return canonical_map[raw_labels]


def _cluster_exact_vectorized(
    embs: np.ndarray,
    *,
    sim_thresh: float,
    small_cluster_threshold: int,
    guards: _ClusterMergeGuards,
    photo_int: Optional[np.ndarray],
    progress_callback: Optional[ClusteringProgressCallback],
    stop_event: Optional[threading.Event],
) -> Optional[np.ndarray]:
    """Exact chunked BLAS Pass 1 + guarded agglomerative Pass 2 for N <= 12,000."""
    n = int(embs.shape[0])
    if progress_callback:
        progress_callback(10, 100, f"Grouping {n:,} face embeddings...")

    clusters: list[list[int]] = []
    c_photos: list[set[int]] = []
    seen_cid = np.empty(n, dtype=np.int32)
    chunk_sz = 512

    for i0 in range(0, n, chunk_sz):
        if stop_event is not None and stop_event.is_set():
            return None
        i1 = min(i0 + chunk_sz, n)
        block_sims = embs[i0:i1] @ embs[:i1].T

        for bi in range(i1 - i0):
            i = i0 + bi
            pi = int(photo_int[i]) if photo_int is not None else -1
            if i == 0:
                clusters.append([0])
                c_photos.append({pi} if pi >= 0 else set())
                seen_cid[0] = 0
                continue

            sims = block_sims[bi, :i]
            cand_mask = sims > sim_thresh
            if not np.any(cand_mask):
                nid = len(clusters)
                clusters.append([i])
                c_photos.append({pi} if pi >= 0 else set())
                seen_cid[i] = nid
                continue

            cand_owners = seen_cid[:i][cand_mask]
            first_owner = cand_owners[0]
            if np.all(cand_owners == first_owner):
                cand_cids: list[int] | tuple[int, ...] = (int(first_owner),)
            else:
                cand_cids = np.unique(cand_owners).tolist()

            best_score = -1.0
            best_pid = -1
            for p_int in cand_cids:
                if pi >= 0 and pi in c_photos[p_int]:
                    continue
                avg_sim, _ = _top3_affinity(sims[clusters[p_int]])
                if avg_sim > best_score:
                    best_score = avg_sim
                    best_pid = p_int

            if best_pid >= 0 and best_score > sim_thresh:
                clusters[best_pid].append(i)
                if pi >= 0:
                    c_photos[best_pid].add(pi)
                seen_cid[i] = best_pid
            else:
                nid = len(clusters)
                clusters.append([i])
                c_photos.append({pi} if pi >= 0 else set())
                seen_cid[i] = nid

        if progress_callback:
            pct = 10 + int((i1 / n) * 65)
            progress_callback(pct, 100, f"Grouping faces ({i1:,}/{n:,})...")

    if stop_event is not None and stop_event.is_set():
        return None

    # Pass 2: Precision-guarded greedy agglomerative cluster-to-cluster merge
    if progress_callback:
        progress_callback(80, 100, "Refining split clusters...")

    c_count = len(clusters)
    if c_count > 1:
        cents_list = []
        for members in clusters:
            v = embs[members].mean(axis=0)
            nrm = float(np.linalg.norm(v))
            cents_list.append(v / nrm if nrm > 0.0 else v)
        cents_mat = np.vstack(cents_list).astype(np.float32, copy=False)
        alive = np.ones(c_count, dtype=bool)
        ver = [0] * c_count
        heap: list[tuple[float, int, int, int, int]] = []

        for r0 in range(0, c_count, 512):
            if stop_event is not None and stop_event.is_set():
                return None
            r1 = min(r0 + 512, c_count)
            blk = cents_mat[r0:r1] @ cents_mat.T
            rows, cols = np.where(blk >= guards.min_cent_gate)
            for r, c in zip(rows.tolist(), cols.tolist()):
                ci = r0 + r
                if ci >= c:
                    continue
                if photo_int is not None and not _sets_disjoint(c_photos[ci], c_photos[c]):
                    continue
                top3, mx = _pair_top3_and_max(embs[clusters[ci]], embs[clusters[c]])
                sc = _score_cluster_pair(
                    len(clusters[ci]),
                    len(clusters[c]),
                    float(blk[r, c]),
                    top3,
                    mx,
                    small_cluster_threshold=small_cluster_threshold,
                    guards=guards,
                )
                if sc >= 0.0:
                    heapq.heappush(heap, (-sc, ci, c, 0, 0))

        while heap:
            if stop_event is not None and stop_event.is_set():
                return None
            _neg_sc, ci, cj, vi, vj = heapq.heappop(heap)
            if not alive[ci] or not alive[cj] or ver[ci] != vi or ver[cj] != vj:
                continue
            if photo_int is not None and not _sets_disjoint(c_photos[ci], c_photos[cj]):
                continue

            a, b = (ci, cj) if len(clusters[ci]) >= len(clusters[cj]) else (cj, ci)
            clusters[a].extend(clusters[b])
            if photo_int is not None:
                c_photos[a].update(c_photos[b])
                c_photos[b].clear()
            clusters[b] = []
            alive[b] = False
            ver[a] += 1

            v = embs[clusters[a]].mean(axis=0)
            nrm = float(np.linalg.norm(v))
            new_cent = v / nrm if nrm > 0.0 else v
            cents_mat[a] = new_cent

            cs_vec = cents_mat @ new_cent
            cand_others = np.flatnonzero(alive & (cs_vec >= guards.min_cent_gate))
            la = len(clusters[a])
            va = ver[a]
            embs_a = embs[clusters[a]]
            for other in cand_others.tolist():
                if other == a:
                    continue
                if photo_int is not None and not _sets_disjoint(c_photos[a], c_photos[other]):
                    continue
                top3, mx = _pair_top3_and_max(embs_a, embs[clusters[other]])
                sc = _score_cluster_pair(
                    la,
                    len(clusters[other]),
                    float(cs_vec[other]),
                    top3,
                    mx,
                    small_cluster_threshold=small_cluster_threshold,
                    guards=guards,
                )
                if sc >= 0.0:
                    lo, hi = (a, other) if a < other else (other, a)
                    heapq.heappush(heap, (-sc, lo, hi, va if lo == a else ver[lo], ver[hi] if hi != a else va))

    raw_labels = np.empty(n, dtype=np.int32)
    for pid, members in enumerate(clusters):
        if members:
            raw_labels[members] = pid

    if progress_callback:
        progress_callback(95, 100, "Finalizing person groups...")

    final_labels = _canonical_reindex(raw_labels, n)

    if progress_callback:
        n_people = int(np.max(final_labels)) + 1 if n > 0 else 0
        progress_callback(100, 100, f"Grouped into {n_people:,} people")

    return final_labels


def _cluster_ivf(
    embs: np.ndarray,
    *,
    sim_thresh: float,
    small_cluster_threshold: int,
    max_exemplars: int,
    guards: _ClusterMergeGuards,
    photo_int: Optional[np.ndarray],
    progress_callback: Optional[ClusteringProgressCallback],
    stop_event: Optional[threading.Event],
    force_ivf_k: Optional[int],
) -> Optional[np.ndarray]:
    """Large-scale spherical IVF + exemplar clustering for N > 12,000 or forced IVF."""
    n, d = int(embs.shape[0]), int(embs.shape[1])

    if force_ivf_k is not None and force_ivf_k >= 1:
        k = min(int(force_ivf_k), max(1, n // 32)) if n >= 64 else 1
    else:
        k = min(640, max(16, int(math.sqrt(n) * 0.65)))

    if progress_callback:
        progress_callback(5, 100, f"Indexing {n:,} face embeddings...")

    # Phase 0: Coarse spherical partitioning
    coarse: Optional[np.ndarray] = None
    if k > 1:
        coarse = _train_spherical_ivf(embs, k)
        if stop_event is not None and stop_event.is_set():
            return None
        top1 = np.empty(n, dtype=np.int32)
        for s in range(0, n, 16384):
            e = min(s + 16384, n)
            top1[s:e] = np.argmax(embs[s:e] @ coarse.T, axis=1)
        order = np.argsort(top1, kind="mergesort")
        counts_b = np.bincount(top1, minlength=k)
        starts_b = np.zeros(k + 1, dtype=np.int64)
        np.cumsum(counts_b, out=starts_b[1:])
    else:
        order = np.arange(n, dtype=np.int32)
        starts_b = np.array([0, n], dtype=np.int64)

    # Phase 1: Within-bucket top-3 exemplar clustering with photo_ids + best-match selection
    sub_sums_list: list[np.ndarray] = []
    sub_cnts_list: list[np.ndarray] = []
    sub_ex_vecs_list: list[np.ndarray] = []
    sub_ex_owner_list: list[np.ndarray] = []
    sub_photos_list: list[set[int]] = []
    face_to_sub = np.empty(n, dtype=np.int32)
    next_sub = 0
    mini_bs = 512

    for b in range(k):
        if stop_event is not None and stop_event.is_set():
            return None

        b_idx = order[starts_b[b] : starts_b[b + 1]]
        m = len(b_idx)
        if m == 0:
            continue

        bucket_embs = embs[b_idx]
        cap_c = min(m, 128)
        cap_e = min(m * 2, 512)
        sums = np.empty((cap_c, d), dtype=np.float32)
        cents = np.empty((cap_c, d), dtype=np.float32)
        counts = np.zeros(cap_c, dtype=np.int32)
        ex_per_c = np.zeros(cap_c, dtype=np.int32)
        c_ex_lists: list[list[int]] = []
        c_photos_local: list[set[int]] = []
        ex_vecs = np.empty((cap_e, d), dtype=np.float32)
        ex_owner = np.empty(cap_e, dtype=np.int32)
        c_count = 0
        e_count = 0

        def _add_ex(cid: int, vec: np.ndarray) -> None:
            nonlocal cap_e, ex_vecs, ex_owner, e_count
            if e_count == cap_e:
                cap_e *= 2
                ex_vecs = np.resize(ex_vecs, (cap_e, d))
                ex_owner = np.resize(ex_owner, cap_e)
            ex_vecs[e_count] = vec
            ex_owner[e_count] = cid
            c_ex_lists[cid].append(e_count)
            ex_per_c[cid] += 1
            e_count += 1

        def _new_cluster(gi: int, vec: np.ndarray) -> None:
            nonlocal cap_c, sums, cents, counts, ex_per_c, c_count
            if c_count == cap_c:
                cap_c = min(m, cap_c * 2) if cap_c * 2 <= m else cap_c + 128
                sums = np.resize(sums, (cap_c, d))
                cents = np.resize(cents, (cap_c, d))
                counts = np.resize(counts, cap_c)
                ex_per_c = np.resize(ex_per_c, cap_c)
            cid = c_count
            c_count += 1
            face_to_sub[gi] = next_sub + cid
            sums[cid] = vec
            cents[cid] = vec
            counts[cid] = 1
            ex_per_c[cid] = 0
            c_ex_lists.append([])
            pi = int(photo_int[gi]) if photo_int is not None else -1
            c_photos_local.append({pi} if pi >= 0 else set())
            _add_ex(cid, vec)

        def _assign_to(gi: int, cid: int, vec: np.ndarray, max_in_c: float) -> None:
            face_to_sub[gi] = next_sub + cid
            sums[cid] += vec
            counts[cid] += 1
            nrm = float(np.linalg.norm(sums[cid]))
            if nrm > 0.0:
                cents[cid] = sums[cid] / nrm
            if photo_int is not None:
                pi = int(photo_int[gi])
                if pi >= 0:
                    c_photos_local[cid].add(pi)
            if ex_per_c[cid] < 3 or (max_in_c < 0.78 and ex_per_c[cid] < max_exemplars):
                _add_ex(cid, vec)

        for i0 in range(0, m, mini_bs):
            if stop_event is not None and stop_event.is_set():
                return None

            i1 = min(i0 + mini_bs, m)
            chunk = bucket_embs[i0:i1]
            clen = i1 - i0
            base_e = e_count

            if base_e > 0:
                sims = chunk @ ex_vecs[:base_e].T
                be = np.argmax(sims, axis=1)
                bv = sims[np.arange(clen), be]
                bc = ex_owner[be]

                fast_cand = (bv > 0.65) & (ex_per_c[bc] >= 3)
                fast_hit = np.zeros(clen, dtype=bool)
                if np.any(fast_cand):
                    fci = np.flatnonzero(fast_cand)
                    cdots = (chunk[fci] * cents[bc[fci]]).sum(axis=1)
                    ok_idx = fci[cdots > sim_thresh]
                    if photo_int is not None and len(ok_idx) > 0:
                        kept_ok: list[int] = []
                        ok_p = photo_int[b_idx[i0 + ok_idx]].tolist()
                        ok_c = bc[ok_idx].tolist()
                        for pos_o, idx_o in enumerate(ok_idx.tolist()):
                            pi_o = ok_p[pos_o]
                            if pi_o >= 0:
                                pset = c_photos_local[ok_c[pos_o]]
                                if pi_o in pset:
                                    continue
                                pset.add(pi_o)
                            kept_ok.append(idx_o)
                        ok_idx = np.asarray(kept_ok, dtype=ok_idx.dtype)
                    fast_hit[ok_idx] = True
                    if len(ok_idx) > 0:
                        hc = bc[ok_idx]
                        chunk_ok = chunk[ok_idx]
                        face_to_sub[b_idx[i0 + ok_idx]] = next_sub + hc
                        if len(ok_idx) == 1:
                            c0 = int(hc[0])
                            counts[c0] += 1
                            sums[c0] += chunk_ok[0]
                            nrm0 = float(np.linalg.norm(sums[c0]))
                            if nrm0 > 0.0:
                                cents[c0] = sums[c0] / nrm0
                        else:
                            ord_h = np.argsort(hc)
                            hc_s = hc[ord_h]
                            uc, starts_u, cnts_u = np.unique(hc_s, return_index=True, return_counts=True)
                            counts[uc] += cnts_u
                            sums[uc] += np.add.reduceat(chunk_ok[ord_h], starts_u, axis=0)
                            un = np.linalg.norm(sums[uc], axis=1, keepdims=True)
                            cents[uc] = sums[uc] / np.where(un > 0.0, un, 1.0)
                        need_ex_pos = np.flatnonzero((bv[ok_idx] < 0.78) & (ex_per_c[hc] < max_exemplars))
                        for pos_e in need_ex_pos.tolist():
                            idx_o = int(ok_idx[pos_e])
                            c_o = int(hc[pos_e])
                            if ex_per_c[c_o] < max_exemplars:
                                _add_ex(c_o, chunk[idx_o])
            else:
                sims = None
                fast_hit = np.zeros(clen, dtype=bool)

            for ri in np.flatnonzero(~fast_hit):
                vec = chunk[ri]
                gi = int(b_idx[i0 + ri])
                pi = int(photo_int[gi]) if photo_int is not None else -1

                s_base = sims[ri] if (base_e > 0 and sims is not None) else np.empty(0, dtype=np.float32)
                if e_count > base_e:
                    s_new = ex_vecs[base_e:e_count] @ vec
                    s_all = np.concatenate((s_base, s_new)) if base_e > 0 else s_new
                else:
                    s_all = s_base

                if s_all.size == 0:
                    _new_cluster(gi, vec)
                    continue

                cmask = s_all > sim_thresh
                if not np.any(cmask):
                    _new_cluster(gi, vec)
                    continue

                cand_owners = ex_owner[:e_count][cmask]
                first_owner = cand_owners[0]
                if np.all(cand_owners == first_owner):
                    cand_cids: list[int] | tuple[int, ...] = (int(first_owner),)
                else:
                    cand_cids = np.unique(cand_owners).tolist()

                best_score = -1.0
                best_cid = -1
                best_mx = 0.0
                for c_int in cand_cids:
                    if pi >= 0 and pi in c_photos_local[c_int]:
                        continue
                    avg, mx = _top3_affinity(s_all[c_ex_lists[c_int]])
                    if avg > best_score:
                        best_score = avg
                        best_cid = c_int
                        best_mx = mx

                if best_cid >= 0 and best_score > sim_thresh:
                    _assign_to(gi, best_cid, vec, best_mx)
                else:
                    _new_cluster(gi, vec)

        sub_sums_list.append(sums[:c_count])
        sub_cnts_list.append(counts[:c_count])
        sub_ex_vecs_list.append(ex_vecs[:e_count])
        sub_ex_owner_list.append(ex_owner[:e_count] + next_sub)
        sub_photos_list.extend(c_photos_local)
        next_sub += c_count

        if progress_callback and (k == 1 or (b + 1) % max(1, k // 16) == 0 or b + 1 == k):
            pct = 10 + int(((b + 1) / k) * 45)
            progress_callback(pct, 100, f"Clustering faces ({b + 1}/{k} partitions)...")

    all_sums = np.vstack(sub_sums_list)
    all_cnts = np.concatenate(sub_cnts_list)
    all_ex_vecs = np.vstack(sub_ex_vecs_list)
    all_ex_owner = np.concatenate(sub_ex_owner_list)
    all_cents = _normalize_rows(all_sums)
    s_count = int(all_cents.shape[0])

    # Phase 2: Cross-bucket union-find merge with size-aware centroid guard + photo_ids check
    if progress_callback:
        progress_callback(60, 100, f"Merging split identities across {s_count:,} clusters...")

    if s_count > 1 and k > 1 and coarse is not None:
        parent = np.arange(s_count, dtype=np.int32)
        root_sums = all_sums.copy()
        root_cents = all_cents.copy()
        root_cnts = all_cnts.copy()
        root_photos = sub_photos_list
        root_ex_lists: list[list[int]] = [[] for _ in range(s_count)]
        for ex_i, ow in enumerate(all_ex_owner.tolist()):
            root_ex_lists[ow].append(ex_i)
        high_cent_bypass = min(0.95, sim_thresh + 0.12)

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        def try_union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if photo_int is not None and not _sets_disjoint(root_photos[ra], root_photos[rb]):
                return
            cs = float(np.dot(root_cents[ra], root_cents[rb]))
            if cs <= sim_thresh:
                return
            if cs < high_cent_bypass:
                top3, _ = _pair_top3_and_max(
                    all_ex_vecs[root_ex_lists[ra]], all_ex_vecs[root_ex_lists[rb]]
                )
                if top3 < sim_thresh:
                    return
            if root_cnts[ra] < root_cnts[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            root_sums[ra] += root_sums[rb]
            root_cnts[ra] += root_cnts[rb]
            if photo_int is not None:
                root_photos[ra].update(root_photos[rb])
                root_photos[rb].clear()
            _merge_exemplar_lists(root_ex_lists, ra, rb, max_exemplars * 2)
            nrm = float(np.linalg.norm(root_sums[ra]))
            if nrm > 0.0:
                root_cents[ra] = root_sums[ra] / nrm

        probe_k = min(8, k)
        bucket_posts = _ivf_post_buckets(all_cents, coarse, probe_k)

        for bk in range(k):
            if stop_event is not None and stop_event.is_set():
                return None
            ids = np.array(bucket_posts[bk], dtype=np.int32)
            if len(ids) < 2:
                continue
            ids_list = ids.tolist()
            m_mat = all_cents[ids]
            for i0 in range(0, len(ids), 1024):
                i1 = min(i0 + 1024, len(ids))
                sim_mat = m_mat[i0:i1] @ m_mat.T
                rows, cols = np.where(sim_mat > sim_thresh)
                for r, c in zip(rows.tolist(), cols.tolist()):
                    gi = i0 + r
                    if gi < c:
                        try_union(ids_list[gi], ids_list[c])

        roots = np.array([find(i) for i in range(s_count)], dtype=np.int32)
        uniq_roots, inv = np.unique(roots, return_inverse=True)
        m_count = len(uniq_roots)
        mid_cnts = np.bincount(inv, weights=all_cnts, minlength=m_count).astype(np.int32)
        ord_m = np.argsort(inv)
        _, starts_m = np.unique(inv[ord_m], return_index=True)
        mid_sums = np.add.reduceat(all_sums[ord_m], starts_m, axis=0)
        mid_cents = _normalize_rows(mid_sums)
        mid_photos: list[set[int]] = [root_photos[int(ur)] for ur in uniq_roots]
        ex_owner_mid = inv[all_ex_owner]
        face_to_mid = inv[face_to_sub]
    else:
        m_count = s_count
        mid_cnts = all_cnts
        mid_sums = all_sums
        mid_cents = all_cents
        mid_photos = sub_photos_list
        ex_owner_mid = all_ex_owner
        face_to_mid = face_to_sub

    if stop_event is not None and stop_event.is_set():
        return None

    # Phase 3: Cross-bucket cluster-to-cluster refinement (small->any & medium->medium)
    if progress_callback:
        progress_callback(80, 100, "Refining split clusters...")

    uf_parent = np.arange(m_count, dtype=np.int32)
    uf_cnts = mid_cnts.copy()
    uf_sums = mid_sums.copy()
    uf_cents = mid_cents.copy()
    uf_photos = mid_photos

    def find_m(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = int(uf_parent[x])
        return x

    mid_ex_lists: list[list[int]] = [[] for _ in range(m_count)]
    for ex_i, ow in enumerate(ex_owner_mid.tolist()):
        mid_ex_lists[ow].append(ex_i)

    def _merge_clusters(ra: int, rb: int) -> None:
        if uf_cnts[ra] < uf_cnts[rb]:
            ra, rb = rb, ra
        uf_parent[rb] = ra
        uf_cnts[ra] += uf_cnts[rb]
        uf_sums[ra] += uf_sums[rb]
        nrm = float(np.linalg.norm(uf_sums[ra]))
        if nrm > 0.0:
            uf_cents[ra] = uf_sums[ra] / nrm
        if photo_int is not None:
            uf_photos[ra].update(uf_photos[rb])
            uf_photos[rb].clear()
        _merge_exemplar_lists(mid_ex_lists, ra, rb, max_exemplars * 2)

    if m_count > 1:
        cand_edges: dict[tuple[int, int], float] = {}
        total_ex = len(all_ex_vecs)
        cent_probe_floor = guards.min_cent_gate
        ex_probe_floor = guards.sm_thresh - 1e-4
        small_ex_idx = np.flatnonzero(mid_cnts[ex_owner_mid] <= small_cluster_threshold)

        if k > 1 and coarse is not None and total_ex > 8192:
            probe_k = min(12, k)
            mb_posts = _ivf_post_buckets(mid_cents, coarse, probe_k)
            for bk in range(k):
                if stop_event is not None and stop_event.is_set():
                    return None
                ids = np.array(mb_posts[bk], dtype=np.int32)
                if len(ids) < 2:
                    continue
                ids_list = ids.tolist()
                m_mat = mid_cents[ids]
                for i0 in range(0, len(ids), 1024):
                    i1 = min(i0 + 1024, len(ids))
                    sim_mat = m_mat[i0:i1] @ m_mat.T
                    rows, cols = np.where(sim_mat >= cent_probe_floor)
                    for r, c in zip(rows.tolist(), cols.tolist()):
                        gi = i0 + r
                        if gi < c:
                            a, b = ids_list[gi], ids_list[c]
                            if a > b:
                                a, b = b, a
                            val = float(sim_mat[r, c])
                            if val > cand_edges.get((a, b), -1.0):
                                cand_edges[(a, b)] = val

            if len(small_ex_idx) > 0:
                ex_top1 = np.empty(total_ex, dtype=np.int32)
                for l0 in range(0, total_ex, 16384):
                    l1 = min(l0 + 16384, total_ex)
                    ex_top1[l0:l1] = np.argmax(all_ex_vecs[l0:l1] @ coarse.T, axis=1)
                ex_order = np.argsort(ex_top1, kind="mergesort")
                e_cnts = np.bincount(ex_top1, minlength=k)
                e_starts = np.zeros(k + 1, dtype=np.int64)
                np.cumsum(e_cnts, out=e_starts[1:])

                small_posts = _ivf_post_buckets(all_ex_vecs[small_ex_idx], coarse, probe_k)
                for bk in range(k):
                    if stop_event is not None and stop_event.is_set():
                        return None
                    q_local = small_posts[bk]
                    t_idx = ex_order[e_starts[bk] : e_starts[bk + 1]]
                    if not q_local or len(t_idx) == 0:
                        continue
                    q_idx = small_ex_idx[np.asarray(q_local, dtype=np.int32)]
                    q_owners = ex_owner_mid[q_idx].tolist()
                    t_owners = ex_owner_mid[t_idx].tolist()
                    t_vecs = all_ex_vecs[t_idx]
                    for q0 in range(0, len(q_idx), 1024):
                        q1 = min(q0 + 1024, len(q_idx))
                        sim_mat = all_ex_vecs[q_idx[q0:q1]] @ t_vecs.T
                        rows, cols = np.where(sim_mat >= ex_probe_floor)
                        for r, c in zip(rows.tolist(), cols.tolist()):
                            soid = q_owners[q0 + r]
                            toid = t_owners[c]
                            if soid == toid:
                                continue
                            a, b = (soid, toid) if soid < toid else (toid, soid)
                            val = float(sim_mat[r, c])
                            if val > cand_edges.get((a, b), -1.0):
                                cand_edges[(a, b)] = val
        else:
            for i0 in range(0, m_count, 512):
                if stop_event is not None and stop_event.is_set():
                    return None
                i1 = min(i0 + 512, m_count)
                cblk = mid_cents[i0:i1] @ mid_cents.T
                rows, cols = np.where(cblk >= cent_probe_floor)
                for r, c in zip(rows.tolist(), cols.tolist()):
                    gi = i0 + r
                    if gi < c:
                        cand_edges[(gi, c)] = float(cblk[r, c])

            for s0 in range(0, len(small_ex_idx), 1024):
                if stop_event is not None and stop_event.is_set():
                    return None
                s1 = min(s0 + 1024, len(small_ex_idx))
                se_sl = small_ex_idx[s0:s1]
                sc_owners = ex_owner_mid[se_sl].tolist()
                sims = all_ex_vecs[se_sl] @ all_ex_vecs.T
                rows, cols = np.where(sims >= ex_probe_floor)
                ex_owner_list = ex_owner_mid.tolist()
                for r, c in zip(rows.tolist(), cols.tolist()):
                    soid = sc_owners[r]
                    toid = ex_owner_list[c]
                    if soid == toid:
                        continue
                    a, b = (soid, toid) if soid < toid else (toid, soid)
                    val = float(sims[r, c])
                    if val > cand_edges.get((a, b), -1.0):
                        cand_edges[(a, b)] = val

        scored_cands: list[tuple[float, int, int]] = []
        for a, b in cand_edges:
            if photo_int is not None and not _sets_disjoint(uf_photos[a], uf_photos[b]):
                continue
            cs = float(np.dot(uf_cents[a], uf_cents[b]))
            top3, mx = _pair_top3_and_max(all_ex_vecs[mid_ex_lists[a]], all_ex_vecs[mid_ex_lists[b]])
            sc = _score_cluster_pair(
                int(uf_cnts[a]),
                int(uf_cnts[b]),
                cs,
                top3,
                mx,
                small_cluster_threshold=small_cluster_threshold,
                guards=guards,
            )
            if sc >= 0.0:
                scored_cands.append((sc, a, b))

        scored_cands.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _sc, a0, b0 in scored_cands:
            ra, rb = find_m(a0), find_m(b0)
            if ra == rb:
                continue
            if photo_int is not None and not _sets_disjoint(uf_photos[ra], uf_photos[rb]):
                continue
            cs = float(np.dot(uf_cents[ra], uf_cents[rb]))
            top3, mx = _pair_top3_and_max(
                all_ex_vecs[mid_ex_lists[ra]], all_ex_vecs[mid_ex_lists[rb]]
            )
            if (
                _score_cluster_pair(
                    int(uf_cnts[ra]),
                    int(uf_cnts[rb]),
                    cs,
                    top3,
                    mx,
                    small_cluster_threshold=small_cluster_threshold,
                    guards=guards,
                )
                >= 0.0
            ):
                _merge_clusters(ra, rb)

    mid_roots = np.array([find_m(i) for i in range(m_count)], dtype=np.int32)
    raw_labels = mid_roots[face_to_mid]

    # Phase 4: Deterministic canonical re-indexing
    if progress_callback:
        progress_callback(95, 100, "Finalizing person groups...")

    final_labels = _canonical_reindex(raw_labels, n)

    if progress_callback:
        n_people = int(np.max(final_labels)) + 1 if n > 0 else 0
        progress_callback(100, 100, f"Grouped into {n_people:,} people")

    return final_labels


def cluster_face_embeddings(
    embeddings: np.ndarray,
    *,
    similarity_threshold: float = 0.50,
    profile_ratio: float = 0.90,
    small_merge_ratio: float = 0.85,
    small_cluster_threshold: int = 2,
    max_exemplars: int = 16,
    photo_ids: Optional[Sequence[Any]] = None,
    progress_callback: Optional[ClusteringProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
    force_ivf_k: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Cluster normalized face embeddings and return integer labels ``(N,)``.

    Optional ``photo_ids`` enforces per-photo cannot-link constraints so two faces
    from the same source photo are never placed in the same person cluster.
    Returns ``None`` if cancelled via ``stop_event``.
    """
    embs = _normalize_rows(embeddings)
    n = int(embs.shape[0])
    photo_int = _encode_photo_ids(photo_ids, n)

    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n == 1:
        if progress_callback:
            progress_callback(100, 100, "Grouped into 1 person")
        return np.zeros(1, dtype=np.int32)
    if stop_event is not None and stop_event.is_set():
        return None

    sim_thresh = float(similarity_threshold)
    sm_thresh = sim_thresh * float(small_merge_ratio)
    guards = _build_merge_guards(sim_thresh, sm_thresh)

    if force_ivf_k is None and n <= EXACT_REGIME_MAX_FACES:
        return _cluster_exact_vectorized(
            embs,
            sim_thresh=sim_thresh,
            small_cluster_threshold=small_cluster_threshold,
            guards=guards,
            photo_int=photo_int,
            progress_callback=progress_callback,
            stop_event=stop_event,
        )

    return _cluster_ivf(
        embs,
        sim_thresh=sim_thresh,
        small_cluster_threshold=small_cluster_threshold,
        max_exemplars=max_exemplars,
        guards=guards,
        photo_int=photo_int,
        progress_callback=progress_callback,
        stop_event=stop_event,
        force_ivf_k=force_ivf_k,
    )
