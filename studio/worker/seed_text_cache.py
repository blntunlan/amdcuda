"""Encode prompts with Kimodo's stock LLM2Vec encoder (CPU) and store them in the split-encoder cache.

The vectors are the reference the split encoder must match, and once cached the
Studio worker never has to load the 8B LLM for these prompts.

    python seed_text_cache.py "prompt one" "prompt two"
"""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_encoder import BASE, PEFT, STOCK_MIN_RAM_GIB, LazySplitEncoder, free_ram_gib, normalize_prompt  # noqa: E402

CACHE = Path(__file__).resolve().parent.parent / "cache" / "text_emb"


def main() -> None:
    # Same normalisation as the worker (kimodo.sanitize), so the cache key matches its jobs.
    prompts = list(dict.fromkeys(normalize_prompt(p) for p in sys.argv[1:] if p.strip()))
    if not prompts:
        sys.exit("usage: seed_text_cache.py PROMPT [PROMPT ...]")
    ram = free_ram_gib()
    if ram < STOCK_MIN_RAM_GIB and os.environ.get("KIMODO_SEED_FORCE") != "1":
        sys.exit(f"[seed] refused: {ram:.1f} GiB RAM free, the stock CPU encoder needs ~{STOCK_MIN_RAM_GIB:.0f} GiB "
                 "and would swap. Use the worker's GPU split (KIMODO_ENCODER_GPU_GIB) or set KIMODO_SEED_FORCE=1.")
    peak = [0.0]

    def watch():
        proc = psutil.Process()
        while True:
            peak[0] = max(peak[0], proc.memory_info().private / 2**30)
            time.sleep(1)

    threading.Thread(target=watch, daemon=True).start()
    from kimodo.model import LLM2VecEncoder

    started = time.time()
    enc = LLM2VecEncoder(BASE, PEFT, "bfloat16", 4096, device="cpu")
    load = time.time() - started
    print(f"[seed] stock load {load:.0f} s, peak private {peak[0]:.1f} GiB, "
          f"_name_or_path={enc.model.model.config._name_or_path!r}", flush=True)
    print(f"[seed] prepared text: {enc.model.prepare_for_tokenization('X')!r}", flush=True)
    cache = LazySplitEncoder(CACHE, gpu_gib=0)
    for prompt in prompts:
        t = time.time()
        vec, _ = enc(prompt)
        path = cache.store(prompt, vec.reshape(-1).float().cpu().numpy())
        print(f"[seed] {prompt!r}: {time.time() - t:.1f} s -> {path.name}", flush=True)
    print(f"[seed] done, peak private {peak[0]:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
