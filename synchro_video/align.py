"""Visual sequence alignment between two frame-hash sequences.

Global sequence alignment (Needleman-Wunsch with affine gap penalties), not
DTW: gaps are first-class, representing footage present on one side with no
counterpart on the other (a cut), as opposed to DTW's forced many-to-one
warping.

A coarse-to-fine banded scheme was tried first (sampling every 5s to build an
approximate warping curve, then a banded fine pass around it) to keep the DP
tractable -- but proved actively harmful: 5-second-apart single-frame samples
are far noisier than 5fps-apart ones (more likely to straddle a shot change
or land on very different poses within the same still-matching scene), which
misled the coarse pass and produced a garbage band. The *full* fine-resolution
DP turns out to run in under a second (numba-JIT'd, ~44M cells for a 22-minute
episode) on real test data, so it is simply run directly -- no banding needed
for anything short of a feature-length film.

Pointer codes used throughout (uniform across the M/Ix/Iy matrices):
  0 = invalid / origin
  1 = predecessor was M   (a match/substitution step)
  2 = predecessor was Ix  (a gap in EN -- FR-only content)
  3 = predecessor was Iy  (a gap in FR -- EN-only content, dropped from the EDL)
"""
from __future__ import annotations

import numpy as np
from numba import njit

from . import config

NEG_INF = -1.0e9
_INVALID_THRESHOLD = -1.0e8


@njit(cache=True)
def _align_core(fr_hashes, en_hashes, band_lo, band_hi, gap_open, gap_extend):
    """Banded (or full, if band == [0, N] everywhere) affine-gap global alignment.

    Returns (ptr_M, ptr_Ix, ptr_Iy, final_M, final_Ix, final_Iy) where the ptr_*
    arrays have shape (Nf+1, W) and final_* are the last computed row's score
    vectors (length W), used by the caller to seed traceback at the terminus.
    """
    Nf = fr_hashes.shape[0]

    W = 0
    for i in range(Nf + 1):
        w = band_hi[i] - band_lo[i] + 1
        if w > W:
            W = w

    prev_M = np.full(W, NEG_INF)
    prev_Ix = np.full(W, NEG_INF)
    prev_Iy = np.full(W, NEG_INF)
    cur_M = np.full(W, NEG_INF)
    cur_Ix = np.full(W, NEG_INF)
    cur_Iy = np.full(W, NEG_INF)

    ptr_M = np.zeros((Nf + 1, W), dtype=np.int8)
    ptr_Ix = np.zeros((Nf + 1, W), dtype=np.int8)
    ptr_Iy = np.zeros((Nf + 1, W), dtype=np.int8)

    lo_im1 = 0
    hi_im1 = -1

    for i in range(Nf + 1):
        lo_i = band_lo[i]
        hi_i = band_hi[i]
        w_i = hi_i - lo_i + 1

        for k in range(w_i):
            j = lo_i + k

            # ---- M: match/substitution ending at (i, j), i.e. fr[i-1] <-> en[j-1] ----
            if i == 0 and j == 0:
                m_val = 0.0
                m_ptr = 0
            elif i == 0 or j == 0:
                m_val = NEG_INF
                m_ptr = 0
            else:
                jm1 = j - 1
                if jm1 >= lo_im1 and jm1 <= hi_im1:
                    kk = jm1 - lo_im1
                    cand_M = prev_M[kk]
                    cand_Ix = prev_Ix[kk]
                    cand_Iy = prev_Iy[kk]
                    best = cand_M
                    bptr = 1
                    if cand_Ix > best:
                        best = cand_Ix
                        bptr = 2
                    if cand_Iy > best:
                        best = cand_Iy
                        bptr = 3
                else:
                    best = NEG_INF
                    bptr = 0
                if best <= _INVALID_THRESHOLD:
                    m_val = NEG_INF
                    m_ptr = 0
                else:
                    xor = fr_hashes[i - 1] ^ en_hashes[j - 1]
                    bits = 0
                    x = xor
                    while x != 0:
                        x &= x - np.uint64(1)
                        bits += 1
                    cost = bits / 64.0
                    m_val = best - cost
                    m_ptr = bptr

            # ---- Ix: gap in EN -- consumes fr[i-1], no en counterpart (FR-only) ----
            if i == 0:
                ix_val = NEG_INF
                ix_ptr = 0
            else:
                if j >= lo_im1 and j <= hi_im1:
                    kk = j - lo_im1
                    open_cand = prev_M[kk] - gap_open
                    ext_cand = prev_Ix[kk] - gap_extend
                    if open_cand >= ext_cand:
                        ix_val = open_cand
                        ix_ptr = 1
                    else:
                        ix_val = ext_cand
                        ix_ptr = 2
                else:
                    ix_val = NEG_INF
                    ix_ptr = 0

            # ---- Iy: gap in FR -- consumes en[j-1], no fr counterpart (EN-only) ----
            if j == 0:
                iy_val = NEG_INF
                iy_ptr = 0
            else:
                if k - 1 >= 0:
                    open_cand = cur_M[k - 1] - gap_open
                    ext_cand = cur_Iy[k - 1] - gap_extend
                    if open_cand >= ext_cand:
                        iy_val = open_cand
                        iy_ptr = 1
                    else:
                        iy_val = ext_cand
                        iy_ptr = 3
                else:
                    iy_val = NEG_INF
                    iy_ptr = 0

            cur_M[k] = m_val
            cur_Ix[k] = ix_val
            cur_Iy[k] = iy_val
            ptr_M[i, k] = m_ptr
            ptr_Ix[i, k] = ix_ptr
            ptr_Iy[i, k] = iy_ptr

        for k in range(w_i):
            prev_M[k] = cur_M[k]
            prev_Ix[k] = cur_Ix[k]
            prev_Iy[k] = cur_Iy[k]
        lo_im1 = lo_i
        hi_im1 = hi_i

    return ptr_M, ptr_Ix, ptr_Iy, cur_M, cur_Ix, cur_Iy


def _traceback(ptr_M, ptr_Ix, ptr_Iy, band_lo, band_hi, Nf, Ne, final_M, final_Ix, final_Iy):
    k_end = Ne - band_lo[Nf]
    if k_end < 0 or k_end >= final_M.shape[0]:
        raise RuntimeError(
            "La bande d'alignement n'atteint pas la cellule terminale ; augmentez --band-seconds."
        )
    candidates = [(final_M[k_end], 1), (final_Ix[k_end], 2), (final_Iy[k_end], 3)]
    _, cur_matrix = max(candidates, key=lambda c: c[0])
    if candidates[cur_matrix - 1][0] <= _INVALID_THRESHOLD:
        raise RuntimeError(
            "Aucun chemin d'alignement valide n'atteint la cellule terminale ; augmentez --band-seconds."
        )

    i, j = Nf, Ne
    path: list[tuple[int | None, int | None]] = []
    while not (i == 0 and j == 0):
        k = j - band_lo[i]
        if cur_matrix == 1:
            ptr = int(ptr_M[i, k])
            path.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif cur_matrix == 2:
            ptr = int(ptr_Ix[i, k])
            path.append((i - 1, None))
            i = i - 1
        else:
            ptr = int(ptr_Iy[i, k])
            path.append((None, j - 1))
            j = j - 1
        cur_matrix = ptr
        if cur_matrix == 0 and not (i == 0 and j == 0):
            raise RuntimeError("Le traceback de l'alignement a atteint une cellule invalide.")

    path.reverse()
    return path


def _validate_path(path, Nf, Ne):
    fr_seen = -1
    en_seen = -1
    for fr_idx, en_idx in path:
        if fr_idx is not None:
            if fr_idx != fr_seen + 1:
                raise RuntimeError("Le chemin d'alignement n'est pas monotone/contigu côté FR.")
            fr_seen = fr_idx
        if en_idx is not None:
            if en_idx != en_seen + 1:
                raise RuntimeError("Le chemin d'alignement n'est pas monotone/contigu côté EN.")
            en_seen = en_idx
    if fr_seen != Nf - 1:
        raise RuntimeError(f"Le chemin d'alignement n'a pas consommé tous les échantillons FR ({fr_seen + 1}/{Nf}).")
    if en_seen != Ne - 1:
        raise RuntimeError(f"Le chemin d'alignement n'a pas consommé tous les échantillons EN ({en_seen + 1}/{Ne}).")


def compute_alignment(
    fr_hashes: np.ndarray,
    en_hashes: np.ndarray,
    gap_open: float = config.GAP_OPEN,
    gap_extend: float = config.GAP_EXTEND,
) -> list[tuple[int | None, int | None]]:
    """Return the fine-resolution alignment path between fr_hashes and en_hashes.

    Each path entry is (fr_idx, en_idx): both set for a match, fr_idx-only for
    FR content with no EN counterpart (a cut), en_idx-only for EN content with
    no FR counterpart (dropped from the output). Runs a single full (unbanded)
    DP pass -- see module docstring for why banding was dropped.
    """
    Nf = fr_hashes.shape[0]
    Ne = en_hashes.shape[0]

    band_lo = np.zeros(Nf + 1, dtype=np.int64)
    band_hi = np.full(Nf + 1, Ne, dtype=np.int64)

    ptr_M, ptr_Ix, ptr_Iy, final_M, final_Ix, final_Iy = _align_core(
        fr_hashes, en_hashes, band_lo, band_hi, gap_open, gap_extend
    )
    path = _traceback(ptr_M, ptr_Ix, ptr_Iy, band_lo, band_hi, Nf, Ne, final_M, final_Ix, final_Iy)

    _validate_path(path, Nf, Ne)
    return path
