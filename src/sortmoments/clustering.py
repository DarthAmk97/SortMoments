"""Scalable vectorized pure-NumPy face clustering for large photo libraries.

Designed to replace O(N^2) / O(N^3) Python clustering loops in
``reorganize_by_person`` with a deterministic two-regime pipeline:

- **Exact vectorized regime** (``N <= 12,000`` and ``force_ivf_k is None``):
  Executes batched BLAS similarity computations with chronological cluster
  creation, exact ``mean(top_3)`` cluster affinity (when ``len > 3``), and
  cached vectorized Pass 2 small-to-large merging (<0.7s at 3.2K faces).
- **Large-scale IVF + top-3 exemplar regime** (``N > 12,000`` or
  ``force_ivf_k is not None``):
  1. Coarse spherical IVF partitioning into ``k`` buckets.
  2. Within-bucket exemplar clustering using real unit-norm pose exemplars
     (up to ``max_exemplars=16`` diverse poses per cluster) and exact
     ``mean(top_3)`` affinity rather than drifted centroids, plus a fast-path
     centroid+exemplar double check for obvious frontal matches.
  3. Cross-bucket centroid union-find merge with an anti-chaining guard.
  4. Vectorized small-cluster (``<= 2`` faces) to large-cluster merge over the
     rich exemplar bank.
  5. Deterministic canonical re-indexing ordered by earliest face occurrence.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger("sortmoments.clustering")

ClusteringProgressCallback = Callable[[int, int, str], None]

EXACT_REGIME_MAX_FACES = 12_000


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray(arr / safe, dtype=np.float32)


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
        new_coarse = np.zeros_like(coarse)
        np.add.at(new_coarse, assign, sample)
        norms = np.linalg.norm(new_coarse, axis=1, keepdims=True)
        empty = norms[:, 0] == 0.0
        if np.any(empty):
            fill_idx = rng.choice(sample.shape[0], size=int(np.sum(empty)), replace=False)
            new_coarse[empty] = sample[fill_idx]
            norms = np.linalg.norm(new_coarse, axis=1, keepdims=True)
        coarse = new_coarse / np.where(norms > 0.0, norms, 1.0)

    return np.ascontiguousarray(coarse, dtype=np.float32)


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
    prof_thresh: float,
    sm_thresh: float,
    small_cluster_threshold: int,
    progress_callback: Optional[ClusteringProgressCallback],
    stop_event: Optional[threading.Event],
) -> Optional[np.ndarray]:
    """Exact chunked BLAS Pass 1 + cached vectorized Pass 2 for N <= 12,000."""
    n = int(embs.shape[0])
    if progress_callback:
        progress_callback(10, 100, f"Grouping {n:,} face embeddings...")

    clusters: list[list[int]] = []
    seen_cid = np.empty(n, dtype=np.int32)
    chunk_sz = 512

    for i0 in range(0, n, chunk_sz):
        if stop_event is not None and stop_event.is_set():
            return None
        i1 = min(i0 + chunk_sz, n)
        block_sims = embs[i0:i1] @ embs[:i1].T

        for bi in range(i1 - i0):
            i = i0 + bi
            if i == 0:
                clusters.append([0])
                seen_cid[0] = 0
                continue

            sims = block_sims[bi, :i]
            cand_mask = sims > prof_thresh
            if not np.any(cand_mask):
                nid = len(clusters)
                clusters.append([i])
                seen_cid[i] = nid
                continue

            # np.unique returns sorted ascending creation order (preserving break order)
            cand_cids = np.unique(seen_cid[:i][cand_mask])
            best_score = 0.0
            best_pid = -1
            assigned = False

            for pid in cand_cids:
                p_int = int(pid)
                psims = sims[clusters[p_int]]
                if len(psims) > 3:
                    avg_sim = float(np.mean(np.partition(psims, -3)[-3:]))
                else:
                    avg_sim = float(np.max(psims))

                if avg_sim > best_score:
                    best_score = avg_sim
                    best_pid = p_int

                if avg_sim > sim_thresh:
                    clusters[p_int].append(i)
                    seen_cid[i] = p_int
                    assigned = True
                    break

            if not assigned:
                if best_score > prof_thresh and best_pid >= 0:
                    clusters[best_pid].append(i)
                    seen_cid[i] = best_pid
                else:
                    nid = len(clusters)
                    clusters.append([i])
                    seen_cid[i] = nid

        if progress_callback:
            pct = 10 + int((i1 / n) * 65)
            progress_callback(pct, 100, f"Grouping faces ({i1:,}/{n:,})...")

    if stop_event is not None and stop_event.is_set():
        return None

    # Pass 2: Small (<= small_cluster_threshold) -> Large (> small_cluster_threshold) merge
    # Caches initial small-to-large similarities and only evaluates newly absorbed faces per merge.
    if progress_callback:
        progress_callback(80, 100, "Refining small clusters...")

    small = [pid for pid, members in enumerate(clusters) if len(members) <= small_cluster_threshold]
    large = [pid for pid, members in enumerate(clusters) if len(members) > small_cluster_threshold]

    if small and large:
        small_set = set(small)
        best_sim: dict[int, float] = {sp: -1.0 for sp in small}
        best_target: dict[int, int] = {sp: -1 for sp in small}

        small_idx = np.concatenate([np.array(clusters[p], dtype=np.int32) for p in small])
        large_idx = np.concatenate([np.array(clusters[p], dtype=np.int32) for p in large])
        large_own = np.concatenate([np.full(len(clusters[p]), p, dtype=np.int32) for p in large])

        sl_sims = embs[small_idx] @ embs[large_idx].T
        row_start = 0
        for sp in small:
            cnt = len(clusters[sp])
            sub = sl_sims[row_start : row_start + cnt]
            row_start += cnt
            mx = float(np.max(sub))
            if mx > best_sim[sp]:
                col = int(np.argmax(sub)) % len(large_idx)
                best_sim[sp] = mx
                best_target[sp] = int(large_own[col])

        while small_set:
            if stop_event is not None and stop_event.is_set():
                return None

            chosen_sp = -1
            for sp in small:
                if sp in small_set and best_sim[sp] > sm_thresh:
                    chosen_sp = sp
                    break

            if chosen_sp < 0:
                break

            target_lpid = best_target[chosen_sp]
            absorbed_faces = clusters[chosen_sp]
            clusters[target_lpid].extend(absorbed_faces)
            clusters[chosen_sp] = []
            small_set.remove(chosen_sp)

            if not small_set or not absorbed_faces:
                continue

            rem_small = [sp for sp in small if sp in small_set]
            rem_idx = np.concatenate([np.array(clusters[sp], dtype=np.int32) for sp in rem_small])
            delta_sims = embs[rem_idx] @ embs[np.array(absorbed_faces, dtype=np.int32)].T
            row_offset = 0
            for sp in rem_small:
                cnt = len(clusters[sp])
                sub_mx = float(np.max(delta_sims[row_offset : row_offset + cnt]))
                row_offset += cnt
                if sub_mx > best_sim[sp]:
                    best_sim[sp] = sub_mx
                    best_target[sp] = target_lpid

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


def cluster_face_embeddings(
    embeddings: np.ndarray,
    *,
    similarity_threshold: float = 0.50,
    profile_ratio: float = 0.90,
    small_merge_ratio: float = 0.85,
    small_cluster_threshold: int = 2,
    max_exemplars: int = 16,
    progress_callback: Optional[ClusteringProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
    force_ivf_k: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Cluster normalized face embeddings and return integer labels ``(N,)``.

    Returns ``None`` if cancelled via ``stop_event``.
    """
    embs = _normalize_rows(embeddings)
    n = int(embs.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n == 1:
        if progress_callback:
            progress_callback(100, 100, "Grouped into 1 person")
        return np.zeros(1, dtype=np.int32)
    if stop_event is not None and stop_event.is_set():
        return None

    d = int(embs.shape[1])
    sim_thresh = float(similarity_threshold)
    prof_thresh = sim_thresh * float(profile_ratio)
    sm_thresh = sim_thresh * float(small_merge_ratio)

    if force_ivf_k is None and n <= EXACT_REGIME_MAX_FACES:
        return _cluster_exact_vectorized(
            embs,
            sim_thresh=sim_thresh,
            prof_thresh=prof_thresh,
            sm_thresh=sm_thresh,
            small_cluster_threshold=small_cluster_threshold,
            progress_callback=progress_callback,
            stop_event=stop_event,
        )

    if force_ivf_k is not None and force_ivf_k >= 1:
        k = min(int(force_ivf_k), max(1, n // 32)) if n >= 64 else 1
    else:
        k = min(256, max(16, int(math.sqrt(n) // 2)))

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

    # Phase 1: Within-bucket top-3 exemplar clustering (no unguarded centroid drift)
    sub_sums_list: list[np.ndarray] = []
    sub_cnts_list: list[np.ndarray] = []
    sub_ex_vecs_list: list[np.ndarray] = []
    sub_ex_owner_list: list[np.ndarray] = []
    face_to_sub = np.empty(n, dtype=np.int32)
    next_sub = 0
    mini_bs = 256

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
            _add_ex(cid, vec)

        def _assign_to(gi: int, cid: int, vec: np.ndarray, max_in_c: float) -> None:
            face_to_sub[gi] = next_sub + cid
            sums[cid] += vec
            counts[cid] += 1
            nrm = float(np.linalg.norm(sums[cid]))
            if nrm > 0.0:
                cents[cid] = sums[cid] / nrm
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

                # Fast-path unambiguous hits: high exemplar sim + mature cluster (>= 3 exemplars) + centroid agreement
                fast_cand = (bv > 0.65) & (ex_per_c[bc] >= 3)
                fast_hit = np.zeros(clen, dtype=bool)
                if np.any(fast_cand):
                    fci = np.flatnonzero(fast_cand)
                    cdots = np.einsum("ij,ij->i", chunk[fci], cents[bc[fci]])
                    ok_idx = fci[cdots > sim_thresh]
                    fast_hit[ok_idx] = True
                    if len(ok_idx) > 0:
                        hc = bc[ok_idx]
                        face_to_sub[b_idx[i0 + ok_idx]] = next_sub + hc
                        np.add.at(counts, hc, 1)
                        np.add.at(sums, hc, chunk[ok_idx])
                        uc = np.unique(hc)
                        un = np.linalg.norm(sums[uc], axis=1, keepdims=True)
                        cents[uc] = sums[uc] / np.where(un > 0.0, un, 1.0)
                        for idx_o in ok_idx:
                            c_o = int(bc[idx_o])
                            if bv[idx_o] < 0.78 and ex_per_c[c_o] < max_exemplars:
                                _add_ex(c_o, chunk[idx_o])
            else:
                sims = None
                fast_hit = np.zeros(clen, dtype=bool)

            for ri in np.flatnonzero(~fast_hit):
                vec = chunk[ri]
                gi = int(b_idx[i0 + ri])

                s_base = sims[ri] if (base_e > 0 and sims is not None) else np.empty(0, dtype=np.float32)
                if e_count > base_e:
                    s_new = ex_vecs[base_e:e_count] @ vec
                    s_all = np.concatenate((s_base, s_new)) if base_e > 0 else s_new
                else:
                    s_all = s_base

                if s_all.size == 0:
                    _new_cluster(gi, vec)
                    continue

                cmask = s_all > prof_thresh
                if not np.any(cmask):
                    _new_cluster(gi, vec)
                    continue

                cand_cids = np.unique(ex_owner[:e_count][cmask])
                best_score = 0.0
                best_cid = -1
                best_mx = 0.0
                assigned = False

                for cid in cand_cids:
                    c_int = int(cid)
                    psims = s_all[c_ex_lists[c_int]]
                    mx = float(np.max(psims))
                    if len(psims) > 3:
                        avg = float(np.mean(np.partition(psims, -3)[-3:]))
                    else:
                        avg = mx

                    if avg > best_score:
                        best_score = avg
                        best_cid = c_int
                        best_mx = mx

                    if avg > sim_thresh:
                        _assign_to(gi, c_int, vec, mx)
                        assigned = True
                        break

                if not assigned:
                    if best_score > prof_thresh and best_cid >= 0:
                        _assign_to(gi, best_cid, vec, best_mx)
                    else:
                        _new_cluster(gi, vec)

        sub_sums_list.append(sums[:c_count])
        sub_cnts_list.append(counts[:c_count])
        sub_ex_vecs_list.append(ex_vecs[:e_count])
        sub_ex_owner_list.append(ex_owner[:e_count] + next_sub)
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

    # Phase 2: Cross-bucket union-find merge with live root centroid anti-chaining guard
    if progress_callback:
        progress_callback(60, 100, f"Merging split identities across {s_count:,} clusters...")

    if s_count > 1 and k > 1 and coarse is not None:
        parent = np.arange(s_count, dtype=np.int32)
        root_sums = all_sums.copy()
        root_cents = all_cents.copy()
        root_cnts = all_cnts.copy()

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = int(parent[x])
            return x

        def try_union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            if float(np.dot(root_cents[ra], root_cents[rb])) <= sim_thresh:
                return
            if root_cnts[ra] < root_cnts[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            root_sums[ra] += root_sums[rb]
            root_cnts[ra] += root_cnts[rb]
            nrm = float(np.linalg.norm(root_sums[ra]))
            if nrm > 0.0:
                root_cents[ra] = root_sums[ra] / nrm

        probe_k = min(12, k)
        bucket_posts: list[list[int]] = [[] for _ in range(k)]
        for s0 in range(0, s_count, 8192):
            s1 = min(s0 + 8192, s_count)
            cs = all_cents[s0:s1] @ coarse.T
            tp = np.argpartition(cs, -probe_k, axis=1)[:, -probe_k:]
            for idx_local in range(s1 - s0):
                sid = s0 + idx_local
                for bk in tp[idx_local]:
                    bucket_posts[int(bk)].append(sid)

        for bk in range(k):
            if stop_event is not None and stop_event.is_set():
                return None
            ids = np.array(bucket_posts[bk], dtype=np.int32)
            if len(ids) < 2:
                continue
            m_mat = all_cents[ids]
            for i0 in range(0, len(ids), 1024):
                i1 = min(i0 + 1024, len(ids))
                sim_mat = m_mat[i0:i1] @ m_mat.T
                rows, cols = np.where(sim_mat > sim_thresh)
                for r, c in zip(rows, cols):
                    gi = i0 + int(r)
                    gc = int(c)
                    if gi < gc:
                        try_union(int(ids[gi]), int(ids[gc]))

        roots = np.array([find(i) for i in range(s_count)], dtype=np.int32)
        uniq_roots, inv = np.unique(roots, return_inverse=True)
        m_count = len(uniq_roots)
        mid_cnts = np.zeros(m_count, dtype=np.int32)
        np.add.at(mid_cnts, inv, all_cnts)
        ex_owner_mid = inv[all_ex_owner]
        face_to_mid = inv[face_to_sub]
    else:
        m_count = s_count
        mid_cnts = all_cnts
        ex_owner_mid = all_ex_owner
        face_to_mid = face_to_sub

    if stop_event is not None and stop_event.is_set():
        return None

    # Phase 3: Merge small clusters (<= small_cluster_threshold) into large clusters via rich exemplar bank
    if progress_callback:
        progress_callback(80, 100, "Refining small clusters...")

    small_c_mask = mid_cnts <= small_cluster_threshold
    large_c_mask = mid_cnts > small_cluster_threshold
    small_ex_idx = np.flatnonzero(small_c_mask[ex_owner_mid])
    large_ex_idx = np.flatnonzero(large_c_mask[ex_owner_mid])
    remap = np.arange(m_count, dtype=np.int32)

    if len(small_ex_idx) > 0 and len(large_ex_idx) > 0:
        best_sim_for_small = np.full(m_count, -1.0, dtype=np.float32)
        best_target_for_small = np.arange(m_count, dtype=np.int32)

        if k > 1 and coarse is not None and len(large_ex_idx) > 8192:
            probe_k = min(12, k)
            large_vecs = all_ex_vecs[large_ex_idx]
            large_owners = ex_owner_mid[large_ex_idx]
            large_top1 = np.empty(len(large_ex_idx), dtype=np.int32)
            for l0 in range(0, len(large_ex_idx), 16384):
                l1 = min(l0 + 16384, len(large_ex_idx))
                large_top1[l0:l1] = np.argmax(large_vecs[l0:l1] @ coarse.T, axis=1)

            large_order = np.argsort(large_top1, kind="mergesort")
            l_cnts = np.bincount(large_top1, minlength=k)
            l_starts = np.zeros(k + 1, dtype=np.int64)
            np.cumsum(l_cnts, out=l_starts[1:])

            small_vecs = all_ex_vecs[small_ex_idx]
            small_owners = ex_owner_mid[small_ex_idx]
            for s0 in range(0, len(small_ex_idx), 2048):
                if stop_event is not None and stop_event.is_set():
                    return None
                s1 = min(s0 + 2048, len(small_ex_idx))
                sc_vecs = small_vecs[s0:s1]
                sc_owners = small_owners[s0:s1]
                tp = np.argpartition(sc_vecs @ coarse.T, -probe_k, axis=1)[:, -probe_k:]
                for row_i in range(s1 - s0):
                    cand_chunks = [
                        large_order[l_starts[int(bk)] : l_starts[int(bk) + 1]]
                        for bk in tp[row_i]
                        if l_starts[int(bk) + 1] > l_starts[int(bk)]
                    ]
                    if not cand_chunks:
                        continue
                    c_idx = np.concatenate(cand_chunks)
                    sims = large_vecs[c_idx] @ sc_vecs[row_i]
                    pos = int(np.argmax(sims))
                    sim_val = float(sims[pos])
                    if sim_val > sm_thresh:
                        soid = int(sc_owners[row_i])
                        if sim_val > best_sim_for_small[soid]:
                            best_sim_for_small[soid] = sim_val
                            best_target_for_small[soid] = int(large_owners[c_idx[pos]])
        else:
            large_vecs = all_ex_vecs[large_ex_idx]
            large_owners = ex_owner_mid[large_ex_idx]
            for s0 in range(0, len(small_ex_idx), 1024):
                if stop_event is not None and stop_event.is_set():
                    return None
                s1 = min(s0 + 1024, len(small_ex_idx))
                se_slice = small_ex_idx[s0:s1]
                se_owners = ex_owner_mid[se_slice]
                sims = all_ex_vecs[se_slice] @ large_vecs.T
                bl = np.argmax(sims, axis=1)
                bv = sims[np.arange(s1 - s0), bl]
                for idx_h in np.flatnonzero(bv > sm_thresh):
                    soid = int(se_owners[idx_h])
                    val = float(bv[idx_h])
                    if val > best_sim_for_small[soid]:
                        best_sim_for_small[soid] = val
                        best_target_for_small[soid] = int(large_owners[bl[idx_h]])

        merged_small = np.flatnonzero(best_sim_for_small > sm_thresh)
        if len(merged_small) > 0:
            remap[merged_small] = best_target_for_small[merged_small]

    raw_labels = remap[face_to_mid]

    # Phase 4: Deterministic canonical re-indexing
    if progress_callback:
        progress_callback(95, 100, "Finalizing person groups...")

    final_labels = _canonical_reindex(raw_labels, n)

    if progress_callback:
        n_people = int(np.max(final_labels)) + 1 if n > 0 else 0
        progress_callback(100, 100, f"Grouped into {n_people:,} people")

    return final_labels
