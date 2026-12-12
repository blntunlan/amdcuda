"""Lazy, disk-cached LLM2Vec text encoder split across the GPU and the CPU.

Kimodo's text encoder is LLM2Vec on Llama-3-8B: ~16 GB in bf16. The RX 6650 XT
has 8 GB of VRAM and the machine 16 GB of RAM, so the stock encoder runs from the
page file and takes many minutes to load. This replacement:

* encodes each prompt once and keeps the 4096-d vector in a disk cache, so a
  repeated prompt never loads the LLM;
* loads the LLM only on a cache miss, puts as many layers on the GPU as
  `gpu_gib` allows (accelerate moves activations between devices), and frees it
  right after encoding, so RAM is free again while the motion model runs;
* checks free RAM and VRAM before loading and raises EncoderMemoryError instead
  of swapping when there is not enough.

The cache key is the prompt after kimodo.sanitize.sanitize_text, the same string
Kimodo hands its text encoder, so external pre-encoding and worker jobs agree.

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

# GPU budget when nothing is configured: embed_tokens + ~6 decoder layers. Leaves room for
# the resident Kimodo model (~1.4 GiB) on an 8 GB card. Always clamped to free VRAM - headroom.
DEFAULT_GPU_GIB = 4.0
VRAM_HEADROOM_GIB = 1.0  # kept free for activations, the HIP allocator and WDDM
MIN_GPU_GIB = 1.5  # embed_tokens (0.98 GiB) + one streamed layer (0.41 GiB) must fit
RAM_RESERVE_GIB = 2.5  # left for Windows, the server and the page cache
DEFAULT_CPU_GIB = 7.0
DEFAULT_MIN_FREE_RAM_GIB = 3.0
STOCK_MIN_RAM_GIB = 17.0  # the stock CPU encoder materialises the whole ~16 GB model


class EncoderMemoryError(RuntimeError):
    """Not enough free RAM/VRAM to load the 8B encoder without swapping. Nothing was loaded."""


def normalize_prompt(text: str) -> str:
    """The canonical prompt: what Kimodo itself passes to its text encoder.

    Kimodo runs kimodo.sanitize.sanitize_texts() before encoding. sanitize_text is
    idempotent, so an already sanitised prompt maps to itself.
    """
    try:
        from kimodo.sanitize import sanitize_text
    except ImportError:  # kimodo not on sys.path (stand-alone unit tests)
        text = " ".join(str(text).split())
        return text if not text or text[-1] in ".!?" else text + "."
    return sanitize_text(str(text))


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def default_gpu_gib() -> float:
    return _env_float("KIMODO_ENCODER_GPU_GIB", DEFAULT_GPU_GIB)


def free_ram_gib() -> float:
    import psutil

    return psutil.virtual_memory().available / 2**30


def free_vram_gib() -> tuple[float, float]:
    free, total = torch.cuda.mem_get_info(0)
    return free / 2**30, total / 2**30


def rss_gib() -> float | None:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 2**30, 2)
    except Exception:
        return None


def plan_memory(gpu_gib: float, cpu_gib: float | None = None) -> dict:
    """Clamp the encoder's GPU/CPU budgets to what is free now, or raise EncoderMemoryError.

    RAM is checked first (psutil only, no CUDA call), then VRAM. Layers that fit in
    neither budget are read from the merged safetensors shards on disk.
    """
    if cpu_gib is None:
        cpu_gib = _env_float("KIMODO_ENCODER_CPU_GIB", DEFAULT_CPU_GIB)
    min_free_ram = _env_float("KIMODO_ENCODER_MIN_FREE_RAM_GIB", DEFAULT_MIN_FREE_RAM_GIB)
    gc.collect()
    ram = free_ram_gib()
    if ram < min_free_ram:
        raise EncoderMemoryError(
            f"text encoder not loaded: only {ram:.1f} GiB RAM free, it needs >= {min_free_ram:.1f} GiB. "
            "Close other programs or wait for the other encoder/GPU process to finish."
        )
    plan = {"free_ram_gib": round(ram, 2), "cpu_gib": round(max(0.0, min(cpu_gib, ram - RAM_RESERVE_GIB)), 2)}
    if gpu_gib <= 0:
        return {**plan, "gpu_gib": 0.0}
    if not torch.cuda.is_available():
        raise EncoderMemoryError("text encoder not loaded: KIMODO_ENCODER_GPU_GIB > 0 but no GPU is available")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    vram, total = free_vram_gib()
    eff = min(gpu_gib, vram - VRAM_HEADROOM_GIB)
    if eff < MIN_GPU_GIB:
        raise EncoderMemoryError(
            f"text encoder not loaded: {vram:.1f} of {total:.1f} GiB VRAM free, it needs "
            f">= {MIN_GPU_GIB + VRAM_HEADROOM_GIB:.1f} GiB free. Another GPU process may be running."
        )
    return {**plan, "gpu_gib": round(eff, 2), "free_vram_gib": round(vram, 2), "total_vram_gib": round(total, 2)}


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


def _free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class LazySplitEncoder:
    def __init__(self, cache_dir: str | Path, *, gpu_gib: float | None = None, log=print, progress=None) -> None:
        self.cache_dir = Path(cache_dir) / ENCODER_ID
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # None -> KIMODO_ENCODER_GPU_GIB (default 4). 0 selects the stock CPU encoder, which
        # needs ~17 GiB free RAM and is refused otherwise.
        self.gpu_gib = default_gpu_gib() if gpu_gib is None else float(gpu_gib)
        self.log = log
        # progress(stage, **info) is called around the slow steps so a caller can report them.
        self.progress = progress or (lambda stage, **info: None)
        self.llm_dim = LLM_DIM
        self.last_stats: dict = {}
        self.llm_loads = 0

    # kimodo calls .to()/.eval() on its text encoder; the LLM is not resident, so these do nothing.
    def to(self, device):
        return self

    def eval(self):
        return self

    def _path(self, text: str) -> Path:
        """Cache file of a prompt. The key is the normalised prompt (normalize_prompt)."""
        key = normalize_prompt(text)
        return self.cache_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".npy")

    def _load_cached(self, text: str) -> np.ndarray | None:
        path = self._path(text)
        if not path.exists():
            return None
        try:
            vec = np.load(path)
        except (OSError, ValueError) as e:
            self.log(f"[split_encoder] unreadable cache file {path.name}: {e}; re-encoding")
            return None
        if vec.shape != (LLM_DIM,) or not np.isfinite(vec).all():
            self.log(f"[split_encoder] invalid cache file {path.name} (shape {vec.shape}); re-encoding")
            return None
        return vec

    def store(self, text: str, vec: np.ndarray) -> Path:
        """Atomically write a vector to the cache under the prompt's normalised key."""
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        if vec.shape != (LLM_DIM,) or not np.isfinite(vec).all():
            raise RuntimeError(f"encoder produced an invalid vector (shape {vec.shape}) for {text!r}")
        path = self._path(text)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vec)
        tmp.replace(path)
        return path

    def encode_uncached(self, texts: list[str]) -> list[np.ndarray]:
        """Load the LLM once, encode all texts, free it. gpu_gib > 0 uses the GPU/CPU split."""
        texts = [normalize_prompt(t) for t in texts]
        if self.gpu_gib > 0:
            return self._encode_split(texts)
        return self._encode_stock(texts)

    def _encode_stock(self, texts: list[str]) -> list[np.ndarray]:
        """Kimodo's own LLM2VecEncoder on the CPU. Refused unless ~17 GiB RAM is free."""
        ram = free_ram_gib()
        need = _env_float("KIMODO_STOCK_MIN_RAM_GIB", STOCK_MIN_RAM_GIB)
        if ram < need:
            raise EncoderMemoryError(
                f"stock CPU text encoder refused: {ram:.1f} GiB RAM free, it needs >= {need:.0f} GiB and "
                "would swap for many minutes. Set KIMODO_ENCODER_GPU_GIB > 0 (default 4) for the GPU split."
            )
        from kimodo.model import LLM2VecEncoder

        started = time.time()
        enc = None
        try:
            self.progress("encoder_loading", mode="stock-cpu", free_ram_gib=round(ram, 2))
            self.llm_loads += 1
            enc = LLM2VecEncoder(BASE, PEFT, "bfloat16", LLM_DIM, device="cpu")
            load_sec = time.time() - started
            enc_started = time.time()
            vectors = []
            for i, t in enumerate(texts):
                self.progress("encoding", prompt=i + 1, prompts=len(texts))
                vectors.append(enc(t)[0].reshape(-1).float().cpu().numpy())
        finally:
            del enc
            _free_cuda()
        self.last_stats = {
            "llm_load_sec": round(load_sec, 1),
            "encode_sec": round(time.time() - enc_started, 2),
            "mode": "stock-cpu",
        }
        self.log(f"[split_encoder] {self.last_stats}")
        return vectors

    def _load_split_model(self, max_memory: dict):
        from kimodo.model.llm2vec.llm2vec import LLM2Vec

        merged = Path(os.environ.get("KIMODO_ENCODER_MERGED", Path.home() / "kimodo-rx6650" / "llm2vec-merged"))
        offload = merged.parent / (merged.name + "-offload")
        # A merged snapshot (merge_encoder.py) has no adapters left, so transformers loads
        # each tensor straight to its device. RAM is capped; what does not fit is read from disk.
        if (merged / "merge_info.json").exists():
            return LLM2Vec.from_pretrained(
                base_model_name_or_path=str(merged),
                peft_model_name_or_path=None,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                max_memory=max_memory,
                offload_folder=str(offload),
                low_cpu_mem_usage=True,
            )
        with _keep_device_map_for_peft():
            return LLM2Vec.from_pretrained(
                base_model_name_or_path=BASE,
                peft_model_name_or_path=PEFT,
                torch_dtype=torch.bfloat16,
                cache_dir=os.environ.get("HUGGINGFACE_CACHE_DIR"),
                device_map="auto",
                max_memory=max_memory,
                offload_folder=str(offload),
                low_cpu_mem_usage=True,
            )

    def _encode_split(self, texts: list[str]) -> list[np.ndarray]:
        """Load the split LLM once, encode texts one by one (batch size 1, like kimodo), free it."""
        from kimodo.model.llm2vec.llm2vec import batch_to_device

        # Refuse (instead of swapping) when RAM/VRAM is short; clamp budgets to what is free.
        plan = plan_memory(self.gpu_gib)
        max_memory = {"cpu": f"{plan['cpu_gib']}GiB", 0: f"{plan['gpu_gib']}GiB"}
        self.log(f"[split_encoder] loading LLM for {len(texts)} prompt(s), budget {plan}")
        self.progress("encoder_loading", prompts=len(texts), **plan)
        started = time.time()
        model = None
        try:
            self.llm_loads += 1
            model = self._load_split_model(max_memory)
            model.eval()
            load_sec = time.time() - started
            device_map = getattr(model.model, "hf_device_map", None) or getattr(
                getattr(model.model, "base_model", None), "hf_device_map", {}
            )
            on_gpu = sum(1 for d in device_map.values() if d not in ("cpu", "disk"))
            on_disk = sum(1 for d in device_map.values() if d == "disk")
            input_device = model.model.get_input_embeddings().weight.device
            if input_device.type == "meta":
                raise RuntimeError("encoder embeddings were offloaded (meta device); raise KIMODO_ENCODER_GPU_GIB")
            self.progress("encoder_loaded", load_sec=round(load_sec, 1), modules_on_gpu=on_gpu, modules_on_disk=on_disk)

            vectors = []
            enc_started = time.time()
            with torch.no_grad():
                for i, text in enumerate(texts):
                    self.progress("encoding", prompt=i + 1, prompts=len(texts))
                    # Same string preparation as LLM2Vec.encode() for a single sentence.
                    sentence = model._convert_to_str("", text)
                    features = model.tokenize([model.prepare_for_tokenization(sentence)])
                    features = batch_to_device(features, input_device)
                    emb = model.forward(features).detach().to("cpu", torch.float32)
                    vectors.append(emb[0].numpy().copy())
                    del features, emb
            encode_sec = time.time() - enc_started
        finally:
            # Always free the LLM, also when loading or encoding raised.
            del model
            _free_cuda()
            self.progress("encoder_freed", rss_gib=rss_gib())
        self.last_stats = {
            "llm_load_sec": round(load_sec, 1),
            "encode_sec": round(encode_sec, 2),
            "modules_on_gpu": on_gpu,
            "modules_on_disk": on_disk,
            "modules_total": len(device_map),
            "gpu_gib": plan["gpu_gib"],
            "cpu_gib": plan["cpu_gib"],
        }
        self.log(f"[split_encoder] {self.last_stats}")
        return vectors

    def missing(self, texts: list[str]) -> list[str]:
        """Normalised prompts among texts that are not in the cache yet (unique, in order)."""
        keys = dict.fromkeys(normalize_prompt(t) for t in texts)
        return [k for k in keys if self._load_cached(k) is None]

    def __call__(self, text: list[str] | str):
        is_string = isinstance(text, str)
        texts = [normalize_prompt(t) for t in ([text] if is_string else list(text))]

        found: dict[str, np.ndarray] = {}
        for t in dict.fromkeys(texts):
            vec = self._load_cached(t)
            if vec is not None:
                found[t] = vec
        missing = [t for t in dict.fromkeys(texts) if t not in found]
        if missing:
            # One LLM load for every missing prompt of this call.
            for t, vec in zip(missing, self.encode_uncached(missing)):
                self.store(t, vec)
                found[t] = vec
        else:
            self.last_stats = {"cache_hit": True}

        encoded = torch.from_numpy(np.stack([found[t] for t in texts]))[:, None]
        lengths = [1] * len(texts)
        if is_string:
            return encoded[0], lengths[0]
        return encoded, lengths
