"""Lazy, disk-cached LLM2Vec text encoder split across the GPU and the CPU.

Kimodo's text encoder is LLM2Vec on Llama-3-8B: ~16 GB in bf16. The RX 6650 XT
has 8 GB of VRAM and the machine 16 GB of RAM, so the stock encoder runs from the
page file and takes many minutes to load. This replacement:

* encodes each prompt once and keeps the 4096-d vector in a disk cache, so a
  repeated prompt never loads the LLM;
* loads the LLM only on a cache miss, puts as many layers on the GPU as
  `gpu_gib` allows (accelerate moves activations between devices), and frees it
  right after encoding, so RAM is free again while the motion model runs.

It returns what kimodo's LLM2VecEncoder returns: (tensor [B, 1, 4096], lengths).
"""

from __future__ import annotations

import gc
import hashlib
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

BASE = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
PEFT = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
LLM_DIM = 4096
ENCODER_ID = "llm2vec-llama3-8b-mntp-supervised-bf16"


@contextmanager
def _keep_device_map_for_peft():
    """Make PEFT keep the base model's GPU/CPU split when it loads an adapter.

    On a model with layers on several devices, PeftModel re-dispatches it with a
    freshly computed "auto" map. That ignores our GPU budget and, with
    transformers 5, crashes in accelerate's get_balanced_memory. Reusing the
    base model's own hf_device_map keeps every layer where it already is.
    """
    import peft.peft_model as pm

    saved = pm.get_balanced_memory, pm.infer_auto_device_map

    def same_map(model, max_memory=None, **kwargs):
        base_map = model.get_base_model().hf_device_map
        return {f"base_model.model.{k}" if k else "base_model.model": v for k, v in base_map.items()}

    pm.get_balanced_memory = lambda model, max_memory=None, **kwargs: max_memory
    pm.infer_auto_device_map = same_map
    try:
        yield
    finally:
        pm.get_balanced_memory, pm.infer_auto_device_map = saved


class LazySplitEncoder:
    def __init__(self, cache_dir: str | Path, *, gpu_gib: float = 0.0, log=print) -> None:
        self.cache_dir = Path(cache_dir) / ENCODER_ID
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_gib = gpu_gib
        self.log = log
        self.llm_dim = LLM_DIM
        self.last_stats: dict = {}

    # kimodo calls .to()/.eval() on its text encoder; the LLM is not resident, so these do nothing.
    def to(self, device):
        return self

    def eval(self):
        return self

    def _path(self, text: str) -> Path:
        return self.cache_dir / (hashlib.sha256(text.encode("utf-8")).hexdigest()[:32] + ".npy")

    def encode_uncached(self, texts: list[str]) -> list[np.ndarray]:
        """Load the LLM, encode texts, free it. gpu_gib > 0 uses the (experimental) GPU/CPU split."""
        if self.gpu_gib > 0:
            return self._encode_split(texts)
        return self._encode_stock(texts)

    def _encode_stock(self, texts: list[str]) -> list[np.ndarray]:
        """Kimodo's own LLM2VecEncoder on the CPU, loaded only for a cache miss."""
        from kimodo.model import LLM2VecEncoder

        started = time.time()
        enc = LLM2VecEncoder(BASE, PEFT, "bfloat16", LLM_DIM, device="cpu")
        load_sec = time.time() - started
        enc_started = time.time()
        vectors = [enc(t)[0].reshape(-1).float().cpu().numpy() for t in texts]
        del enc
        gc.collect()
        self.last_stats = {
            "llm_load_sec": round(load_sec, 1),
            "encode_sec": round(time.time() - enc_started, 2),
            "mode": "stock-cpu",
        }
        self.log(f"[split_encoder] {self.last_stats}")
        return vectors

    def _encode_split(self, texts: list[str]) -> list[np.ndarray]:
        """Load the split LLM, encode texts one by one (batch size 1, like kimodo), then free it."""
        from kimodo.model.llm2vec.llm2vec import LLM2Vec, batch_to_device

        started = time.time()
        max_memory = {"cpu": "64GiB"}
        if torch.cuda.is_available() and self.gpu_gib > 0:
            max_memory[0] = f"{self.gpu_gib}GiB"
        with _keep_device_map_for_peft():
            model = LLM2Vec.from_pretrained(
                base_model_name_or_path=BASE,
                peft_model_name_or_path=PEFT,
                torch_dtype=torch.bfloat16,
                cache_dir=os.environ.get("HUGGINGFACE_CACHE_DIR"),
                device_map="auto",
                max_memory=max_memory,
                low_cpu_mem_usage=True,
            )
        model.eval()
        load_sec = time.time() - started
        device_map = getattr(model.model, "hf_device_map", None) or getattr(
            getattr(model.model, "base_model", None), "hf_device_map", {}
        )
        on_gpu = sum(1 for d in device_map.values() if d not in ("cpu", "disk"))
        input_device = model.model.get_input_embeddings().weight.device

        vectors = []
        enc_started = time.time()
        with torch.no_grad():
            for text in texts:
                # Same string preparation as LLM2Vec.encode() for a single sentence.
                sentence = model._convert_to_str("", text)
                features = model.tokenize([model.prepare_for_tokenization(sentence)])
                features = batch_to_device(features, input_device)
                emb = model.forward(features).detach().to("cpu", torch.float32)
                vectors.append(emb[0].numpy())
        encode_sec = time.time() - enc_started

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.last_stats = {
            "llm_load_sec": round(load_sec, 1),
            "encode_sec": round(encode_sec, 2),
            "modules_on_gpu": on_gpu,
            "modules_total": len(device_map),
        }
        self.log(f"[split_encoder] {self.last_stats}")
        return vectors

    def __call__(self, text: list[str] | str):
        is_string = isinstance(text, str)
        texts = [text] if is_string else list(text)

        found: dict[str, np.ndarray] = {}
        for t in set(texts):
            path = self._path(t)
            if path.exists():
                found[t] = np.load(path)
        missing = [t for t in dict.fromkeys(texts) if t not in found]
        if missing:
            for t, vec in zip(missing, self.encode_uncached(missing)):
                tmp = self._path(t).with_suffix(".tmp.npy")
                np.save(tmp, vec)
                tmp.replace(self._path(t))
                found[t] = vec
        else:
            self.last_stats = {"cache_hit": True}

        encoded = torch.from_numpy(np.stack([found[t] for t in texts]))[:, None]
        lengths = [1] * len(texts)
        if is_string:
            return encoded[0], lengths[0]
        return encoded, lengths
