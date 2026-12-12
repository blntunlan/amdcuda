"""Compare the GPU/CPU split encoder (merged snapshot) against cached stock reference vectors.

The references come from seed_text_cache.py (Kimodo's stock CPU encoder). The split
encoder is called with the cache bypassed, so this measures the split path itself.

    python validate_split_encoder.py [--gpu-gib 5.5] [--abort-gib 12]
"""
import argparse
import os
import sys
import threading
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seed_text_cache import CACHE  # noqa: E402
from split_encoder import LazySplitEncoder  # noqa: E402

PROMPTS = [
    "A person runs forward and slides on the ground feet first.",
    "A person walks forward and waves with the right hand.",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-gib", type=float, default=5.5)
    parser.add_argument("--abort-gib", type=float, default=12.0)
    args = parser.parse_args()

    peak = [0.0]

    def watch():
        proc = psutil.Process()
        while True:
            peak[0] = max(peak[0], proc.memory_info().private / 2**30)
            if peak[0] > args.abort_gib:
                print(f"[validate] ABORT: private memory {peak[0]:.1f} GiB > {args.abort_gib}", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()
    enc = LazySplitEncoder(CACHE, gpu_gib=args.gpu_gib)
    refs = [np.load(enc._path(p)) for p in PROMPTS]
    started = time.time()
    vecs = enc.encode_uncached(PROMPTS)
    total = time.time() - started

    worst = 1.0
    for prompt, ref, vec in zip(PROMPTS, refs, vecs):
        cos = float(np.dot(ref, vec) / (np.linalg.norm(ref) * np.linalg.norm(vec)))
        rel = float(np.linalg.norm(ref - vec) / np.linalg.norm(ref))
        worst = min(worst, cos)
        print(f"[validate] {prompt[:40]!r}: cosine={cos:.6f} rel_l2={rel:.4f}", flush=True)
    cross = float(np.dot(refs[0], refs[1]) / (np.linalg.norm(refs[0]) * np.linalg.norm(refs[1])))
    print(f"[validate] (scale) cosine between the two different prompts: {cross:.4f}", flush=True)
    print(f"[validate] stats={enc.last_stats} total={total:.0f}s peak_private={peak[0]:.1f}GiB", flush=True)
    ok = worst >= 0.999
    print(f"[validate] {'PASS' if ok else 'FAIL'} (threshold cosine >= 0.999)", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
