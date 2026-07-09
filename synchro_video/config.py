"""Named, documented tunables for the alignment/render pipeline. All are CLI-overridable."""

# --- Fingerprinting ---
SAMPLE_FPS = 5.0          # uniform sampling rate (fps) used to extract frames for hashing
HASH_SIZE = 8              # imagehash.phash hash_size -> 64-bit hash (8*8 bits)
HASH_FRAME_SIZE = HASH_SIZE * 4  # pre-scale size fed into phash (32x32), avoids a second resize

# --- Alignment ---
# Calibrated empirically on real episode 1 data: matching frame pairs typically cost
# 0.09-0.19 (median ~0.09), unrelated pairs cost ~0.38-0.5 (median ~0.5). GAP_EXTEND is
# set so that 2*GAP_EXTEND clearly exceeds typical match cost (favoring long matched
# runs) while staying well under typical mismatch cost (still favoring a real gap over
# forcing a bad match through a genuine cut). GAP_OPEN is kept high enough to discourage
# fragmenting into many tiny one-off gaps from isolated noisy frames.
GAP_OPEN = 1.0             # cost of opening a gap (a cut / non-corresponding run)
GAP_EXTEND = 0.15          # additional cost per extra sample the gap continues

# --- EDL construction ---
MIN_SEGMENT_SEC = 1.0          # segments shorter than this are absorbed into their predecessor
SNAP_FACTOR_TOLERANCE = 0.03   # a match segment's speed factor within +/-3% of 1.0 is treated as 1.0

SOFT_STRETCH_CAP = 1.5   # slow-down applied directly; beyond this it's flagged for manual QC review
HARD_STRETCH_CAP = 2.0   # beyond this, split into a capped stretch + a freeze for the remainder
SPEEDUP_FLOOR = 0.5      # never speed up EN video by more than 2x (factor floor)

# --- Rendering ---
RENDER_CRF = 18
RENDER_PRESET = "medium"

# --- AI upscale (Real-ESRGAN ncnn-vulkan) ---
UPSCALE_MODEL = "realesr-animevideov3"  # anime-tuned model bundled in tools/realesrgan-ncnn-vulkan/models
UPSCALE_SCALE = 2                       # model's native upscale ratio (2/3/4); final delivery size is
                                         # reached by downscaling that output (supersampling, sharper
                                         # than a direct resize to the target size)
UPSCALE_CRF = 14                        # lower than RENDER_CRF: this master gets re-encoded again by
                                         # render's segment extraction, so start from higher quality
UPSCALE_CHUNK_FRAMES = 500              # frames processed per batch; bounds peak disk usage for the
                                         # upscaled (much larger) intermediate PNGs
