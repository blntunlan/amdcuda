"""Brawla SFX test: generate with Stable Audio 3 on the RX 6650 XT (ROCm) and report GPU proof.

Usage: python brawla_gen.py <model> <out_dir> <seconds> <name>=<prompt> [<name>=<prompt> ...]
Saves with soundfile (torchaudio.save needs torchcodec on newer torchaudio).
"""
import json
import os
import sys
import time

import soundfile as sf
import torch

from stable_audio_3 import StableAudioModel

model_name, out_dir, seconds = sys.argv[1], sys.argv[2], float(sys.argv[3])
jobs = [a.split("=", 1) for a in sys.argv[4:]]
os.makedirs(out_dir, exist_ok=True)

assert torch.cuda.is_available(), "ROCm GPU not visible; refusing to report a CPU run as GPU"
dev = torch.cuda.get_device_name(0)
print("device:", dev, torch.__version__)

t0 = time.time()
model = StableAudioModel.from_pretrained(model_name, device="cuda", model_half=True)
load_s = time.time() - t0
param_dev = next(model.model.parameters()).device
print(f"loaded in {load_s:.1f}s, params on {param_dev}")
torch.cuda.reset_peak_memory_stats()

report = {"model": model_name, "device": dev, "torch": torch.__version__,
          "param_device": str(param_dev), "load_s": round(load_s, 1), "items": []}
for name, prompt in jobs:
    for seed in (1, 2):
        torch.cuda.synchronize()
        t = time.time()
        audio = model.generate(prompt=prompt, duration=seconds, steps=8, cfg_scale=1.0,
                               seed=seed, batch_size=1,
                               sample_size=model.model_config["sample_size"])
        torch.cuda.synchronize()
        gen_s = time.time() - t
        wav = audio[0].float().cpu().numpy().T  # (samples, channels)
        path = os.path.join(out_dir, f"{model_name}_{name}_s{seed}.wav")
        sf.write(path, wav, model.model.sample_rate)
        peak = float(abs(wav).max())
        item = {"file": path, "seed": seed, "gen_s": round(gen_s, 2),
                "peak": round(peak, 3), "nan": bool((wav != wav).any())}
        report["items"].append(item)
        print(item)

report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
print(json.dumps(report, indent=1))
with open(os.path.join(out_dir, f"report_{model_name}.json"), "w") as f:
    json.dump(report, f, indent=1)
