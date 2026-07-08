"""Perceptual-hash fingerprinting of extracted frames."""
from __future__ import annotations

import imagehash
import numpy as np
from PIL import Image

from . import config

_POPCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash_sequence(frames: np.ndarray, hash_size: int = config.HASH_SIZE) -> np.ndarray:
    """frames: (N, H, W) uint8 grayscale -> (N,) uint64 perceptual hashes."""
    hashes = np.empty(frames.shape[0], dtype=np.uint64)
    for idx in range(frames.shape[0]):
        img = Image.fromarray(frames[idx], mode="L")
        h = imagehash.phash(img, hash_size=hash_size)
        bits = h.hash.flatten()
        value = 0
        for bit in bits:
            value = (value << 1) | (1 if bit else 0)
        hashes[idx] = np.uint64(value)
    return hashes


def hamming_distance(a: np.uint64, b: np.ndarray) -> np.ndarray:
    """Normalized Hamming distance (0..1) between scalar hash `a` and an array of hashes `b`."""
    xor = np.bitwise_xor(np.uint64(a), b)
    byte_view = xor.view(np.uint8).reshape(-1, 8)
    bits = _POPCOUNT_TABLE[byte_view].sum(axis=1)
    return bits.astype(np.float64) / 64.0
