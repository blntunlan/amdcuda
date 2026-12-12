"""Offline shard-by-shard LoRA merge for Kimodo's LLM2Vec text encoder.

LLM2Vec stacks two LoRA adapters onto Meta-Llama-3-8B-Instruct (bfloat16):
1. ``mntp`` (McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp)
2. ``supervised`` (McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised)

Inspected adapter metadata (both ``mntp`` and ``supervised``):
- ``peft_type``: ``"LORA"``, ``bias``: ``"none"``, ``fan_in_fan_out``: ``false``
- ``r``: ``16``, ``lora_alpha``: ``32``, ``use_rslora``: ``false`` (``scaling = 32 / 16 = 2.0``)
- ``target_modules``: ``["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]``
- ``adapter_model.safetensors``: 448 ``float32`` (``F32``) tensors per adapter (32 layers * 7 modules * 2)

Inspected base checkpoint (``meta-llama/Meta-Llama-3-8B-Instruct``):
- ``model.safetensors.index.json``: 291 ``bfloat16`` (``BF16``) tensors across 4 shards:
  - ``model.embed_tokens.weight``
  - ``model.layers.{0..31}.input_layernorm.weight``
  - ``model.layers.{0..31}.post_attention_layernorm.weight``
  - ``model.layers.{0..31}.self_attn.{q,k,v,o}_proj.weight``
  - ``model.layers.{0..31}.mlp.{gate,up,down}_proj.weight``
  - ``model.norm.weight``
  - ``lm_head.weight`` (dropped in the merged encoder snapshot)

Key mapping (adapter key -> base key):
- Attention projections:
  ``base_model.model.layers.{i}.self_attn.{q,k,v,o}_proj.lora_{A|B}.weight``
  -> ``model.layers.{i}.self_attn.{q,k,v,o}_proj.weight``
- MLP projections:
  ``base_model.model.layers.{i}.mlp.{gate,up,down}_proj.lora_{A|B}.weight``
  -> ``model.layers.{i}.mlp.{gate,up,down}_proj.weight``
- General rule: strip the ``"base_model.model."`` prefix and ``".lora_A.weight"`` /
  ``".lora_B.weight"`` suffix, then wrap as ``"model.<module_path>.weight"``.

Merge math (matching ``peft.tuners.lora.layer.Linear.get_delta_weight`` for CPU bf16):
    delta = ((B.float() @ A.float()) * scaling).to(out_dtype)
    W_merged = W + delta
Applied sequentially per targeted projection weight: first ``mntp``, then ``supervised``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import struct
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch


BASE_REPO_DIR = "models--meta-llama--Meta-Llama-3-8B-Instruct"
MNTP_REPO_DIR = "models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
SUPERVISED_REPO_DIR = "models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"

DEFAULT_NAME_OR_PATH = "meta-llama/Meta-Llama-3-8B-Instruct"
DROPPED_KEYS = frozenset({"lm_head.weight"})
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")

_ADAPTER_PREFIX = "base_model.model."
_LORA_A_SUFFIX = ".lora_A.weight"
_LORA_B_SUFFIX = ".lora_B.weight"

# Expected shapes of LoRA factors relative to base weight [out_features, in_features]
_SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class AdapterSpec:
    """Validated metadata and key mapping for a single LoRA adapter."""

    name: str
    snapshot_dir: Path
    config: dict[str, Any]
    scaling: float
    fan_in_fan_out: bool
    target_modules: frozenset[str]
    base_to_adapter_keys: dict[str, tuple[str, str]]
    all_adapter_keys: frozenset[str]


@dataclass(frozen=True)
class ShardPlan:
    """Per-shard tensor counts and key lists."""

    shard_name: str
    kept_keys: tuple[str, ...]
    dropped_keys: tuple[str, ...]
    mntp_merged_keys: frozenset[str]
    sup_merged_keys: frozenset[str]

    @property
    def merged_count(self) -> int:
        return len(self.mntp_merged_keys | self.sup_merged_keys)


@dataclass(frozen=True)
class MergePlan:
    """Full validated plan for merging base + mntp + supervised shard by shard."""

    base_dir: Path
    mntp_dir: Path
    sup_dir: Path
    mntp: AdapterSpec
    supervised: AdapterSpec
    shards: tuple[ShardPlan, ...]
    weight_map: dict[str, str]
    total_size_bytes: int
    dropped_keys: tuple[str, ...]


def resolve_hf_cache(hf_cache: Path | None) -> Path:
    """Resolve the HuggingFace hub cache directory containing ``models--*`` folders."""
    if hf_cache is not None:
        candidate = hf_cache.expanduser()
        if (candidate / "hub" / BASE_REPO_DIR).is_dir():
            return candidate / "hub"
        return candidate

    for env_var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_var)
        if val:
            return Path(val).expanduser()

    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"

    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_snapshot_dir(hub_dir: Path, repo_dir_name: str) -> Path:
    """Resolve the active snapshot directory for a cached HuggingFace repo."""
    repo_dir = hub_dir / repo_dir_name
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Cached model repository not found: {repo_dir}")

    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        commit = ref_main.read_text(encoding="utf-8").strip()
        snap = repo_dir / "snapshots" / commit
        if snap.is_dir():
            return snap
        raise FileNotFoundError(f"Snapshot referenced by {ref_main} does not exist: {snap}")

    snapshots_root = repo_dir / "snapshots"
    if not snapshots_root.is_dir():
        raise FileNotFoundError(f"Snapshots directory not found: {snapshots_root}")

    candidates = sorted(p for p in snapshots_root.iterdir() if p.is_dir())
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly 1 snapshot in {snapshots_root} when refs/main is absent, found {len(candidates)}"
        )
    return candidates[0]


def read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    """Read only the JSON header of a safetensors file without loading tensor data."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    raw = json.loads(header_bytes.decode("utf-8"))
    return {k: v for k, v in raw.items() if k != "__metadata__"}


def adapter_key_to_base_key(adapter_key: str) -> tuple[str, str]:
    """Map an adapter safetensors key to ``(base_weight_key, lora_kind)``.

    ``lora_kind`` is ``"lora_A"`` or ``"lora_B"``.
    Raises ``ValueError`` if ``adapter_key`` does not match the expected PEFT pattern.
    """
    if not adapter_key.startswith(_ADAPTER_PREFIX):
        raise ValueError(f"Unexpected adapter key prefix (expected {_ADAPTER_PREFIX!r}): {adapter_key}")

    rest = adapter_key[len(_ADAPTER_PREFIX) :]
    if rest.endswith(_LORA_A_SUFFIX):
        module_path = rest[: -len(_LORA_A_SUFFIX)]
        kind = "lora_A"
    elif rest.endswith(_LORA_B_SUFFIX):
        module_path = rest[: -len(_LORA_B_SUFFIX)]
        kind = "lora_B"
    else:
        raise ValueError(f"Unexpected adapter key suffix (expected lora_A/lora_B.weight): {adapter_key}")

    if not module_path:
        raise ValueError(f"Empty module path in adapter key: {adapter_key}")

    return f"model.{module_path}.weight", kind


def compute_scaling(adapter_config: dict[str, Any]) -> float:
    """Compute LoRA scaling factor and reject unsupported PEFT config options."""
    peft_type = adapter_config.get("peft_type")
    if peft_type != "LORA":
        raise ValueError(f"Unsupported peft_type={peft_type!r}; expected 'LORA'")

    bias = adapter_config.get("bias", "none")
    if bias != "none":
        raise ValueError(f"Unsupported LoRA bias={bias!r}; only 'none' is supported")

    if adapter_config.get("rank_pattern") or adapter_config.get("alpha_pattern"):
        raise ValueError("Per-module rank_pattern/alpha_pattern overrides are not supported")

    if adapter_config.get("modules_to_save"):
        raise ValueError("modules_to_save is not supported by offline LoRA merge")

    r = adapter_config["r"]
    lora_alpha = adapter_config["lora_alpha"]
    if r <= 0:
        raise ValueError(f"LoRA rank r must be positive, got {r}")

    if adapter_config.get("use_rslora", False):
        return float(lora_alpha) / math.sqrt(r)
    return float(lora_alpha) / float(r)


def lora_delta(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    out_dtype: torch.dtype,
    *,
    fan_in_fan_out: bool = False,
) -> torch.Tensor:
    """Compute a LoRA weight delta matching PEFT's CPU bf16/fp16 ``get_delta_weight``.

    Multiplies ``B.float() @ A.float()`` in fp32, applies ``fan_in_fan_out`` transpose
    if requested, multiplies by ``scaling``, and casts the result to ``out_dtype``.
    """
    delta = lora_b.float() @ lora_a.float()
    if fan_in_fan_out:
        delta = delta.T
    delta = delta * scaling
    return delta.to(dtype=out_dtype)


def _module_leaf_name(base_weight_key: str) -> str:
    """Extract the module leaf name from a base weight key, e.g. ``q_proj``."""
    parts = base_weight_key.split(".")
    if len(parts) < 2 or parts[-1] != "weight":
        return ""
    return parts[-2]


def inspect_adapter(
    snapshot_dir: Path,
    name: str,
    base_meta: dict[str, dict[str, Any]],
) -> AdapterSpec:
    """Validate an adapter snapshot against the base checkpoint tensor shapes."""
    cfg_path = snapshot_dir / "adapter_config.json"
    weights_path = snapshot_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {snapshot_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {snapshot_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    scaling = compute_scaling(cfg)
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    r = int(cfg["r"])
    target_modules = frozenset(cfg.get("target_modules") or ())
    if not target_modules:
        raise ValueError(f"Adapter {name!r} has empty target_modules in {cfg_path}")

    header = read_safetensors_header(weights_path)
    if not header:
        raise ValueError(f"Adapter {name!r} has no tensors in {weights_path}")

    grouped: dict[str, dict[str, str]] = {}
    for adapter_key in header:
        base_key, kind = adapter_key_to_base_key(adapter_key)
        if base_key in DROPPED_KEYS:
            raise ValueError(f"Adapter {name!r} targets dropped base tensor {base_key!r} via {adapter_key!r}")
        if base_key not in base_meta:
            raise ValueError(f"Adapter {name!r} key {adapter_key!r} maps to missing base key {base_key!r}")
        grouped.setdefault(base_key, {})[kind] = adapter_key

    base_to_adapter_keys: dict[str, tuple[str, str]] = {}
    for base_key, kinds in grouped.items():
        if "lora_A" not in kinds or "lora_B" not in kinds:
            raise ValueError(f"Adapter {name!r} is missing lora_A or lora_B for {base_key!r}: {kinds}")
        a_key = kinds["lora_A"]
        b_key = kinds["lora_B"]

        base_shape = base_meta[base_key]["shape"]
        if len(base_shape) != 2:
            raise ValueError(f"Expected 2D weight for {base_key!r}, got shape {base_shape}")
        out_features, in_features = (base_shape[1], base_shape[0]) if fan_in_fan_out else (base_shape[0], base_shape[1])

        a_shape = header[a_key]["shape"]
        b_shape = header[b_key]["shape"]
        if a_shape != [r, in_features]:
            raise ValueError(f"Shape mismatch for {a_key}: expected {[r, in_features]}, got {a_shape}")
        if b_shape != [out_features, r]:
            raise ValueError(f"Shape mismatch for {b_key}: expected {[out_features, r]}, got {b_shape}")

        base_to_adapter_keys[base_key] = (a_key, b_key)

    # Ensure every targeted base module actually has adapter weights.
    for base_key in base_meta:
        if base_key in DROPPED_KEYS:
            continue
        if _module_leaf_name(base_key) in target_modules and base_key not in base_to_adapter_keys:
            raise ValueError(f"Targeted base module {base_key!r} has no weights in adapter {name!r}")

    return AdapterSpec(
        name=name,
        snapshot_dir=snapshot_dir,
        config=cfg,
        scaling=scaling,
        fan_in_fan_out=fan_in_fan_out,
        target_modules=target_modules,
        base_to_adapter_keys=base_to_adapter_keys,
        all_adapter_keys=frozenset(header.keys()),
    )


def build_merge_plan(base_dir: Path, mntp_dir: Path, sup_dir: Path) -> MergePlan:
    """Inspect base shards and both adapters (headers only) and construct a MergePlan."""
    index_path = base_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors.index.json in {base_dir}")

    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    raw_weight_map: dict[str, str] = index_data["weight_map"]
    shard_names = sorted(set(raw_weight_map.values()))

    base_meta: dict[str, dict[str, Any]] = {}
    shard_key_lists: dict[str, list[str]] = {}
    for shard_name in shard_names:
        shard_path = base_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing base shard: {shard_path}")
        hdr = read_safetensors_header(shard_path)
        shard_key_lists[shard_name] = list(hdr.keys())
        for k, info in hdr.items():
            if raw_weight_map.get(k) != shard_name:
                raise ValueError(
                    f"Index mismatch for {k!r}: index points to {raw_weight_map.get(k)!r}, found in {shard_name!r}"
                )
            base_meta[k] = info

    missing_from_shards = set(raw_weight_map) - set(base_meta)
    if missing_from_shards:
        raise ValueError(f"Keys listed in index but missing from shards: {sorted(missing_from_shards)}")

    mntp = inspect_adapter(mntp_dir, "mntp", base_meta)
    supervised = inspect_adapter(sup_dir, "supervised", base_meta)

    shards: list[ShardPlan] = []
    kept_weight_map: dict[str, str] = {}
    dropped_keys: list[str] = []
    total_size_bytes = 0

    for shard_name in shard_names:
        kept: list[str] = []
        dropped: list[str] = []
        for k in shard_key_lists[shard_name]:
            if k in DROPPED_KEYS:
                dropped.append(k)
                dropped_keys.append(k)
                continue
            kept.append(k)
            kept_weight_map[k] = shard_name
            offsets = base_meta[k]["data_offsets"]
            total_size_bytes += offsets[1] - offsets[0]

        kept_set = frozenset(kept)
        shards.append(
            ShardPlan(
                shard_name=shard_name,
                kept_keys=tuple(kept),
                dropped_keys=tuple(dropped),
                mntp_merged_keys=frozenset(k for k in mntp.base_to_adapter_keys if k in kept_set),
                sup_merged_keys=frozenset(k for k in supervised.base_to_adapter_keys if k in kept_set),
            )
        )

    return MergePlan(
        base_dir=base_dir,
        mntp_dir=mntp_dir,
        sup_dir=sup_dir,
        mntp=mntp,
        supervised=supervised,
        shards=tuple(shards),
        weight_map=kept_weight_map,
        total_size_bytes=total_size_bytes,
        dropped_keys=tuple(dropped_keys),
    )


def print_plan(plan: MergePlan, name_or_path: str, out_dir: Path, *, dry_run: bool) -> None:
    """Print the merge plan and adapter mapping verification."""
    mode = "DRY RUN" if dry_run else "MERGE"
    print(f"[{mode}] Output directory: {out_dir}")
    print(f"  Base snapshot:       {plan.base_dir}")
    print(f"  MNTP snapshot:       {plan.mntp_dir}")
    print(f"  Supervised snapshot: {plan.sup_dir}")
    print()

    for adapter in (plan.mntp, plan.supervised):
        print(
            f"Adapter '{adapter.name}': r={adapter.config['r']}, "
            f"lora_alpha={adapter.config['lora_alpha']}, "
            f"use_rslora={adapter.config.get('use_rslora', False)}, "
            f"fan_in_fan_out={adapter.fan_in_fan_out}, "
            f"scaling={adapter.scaling:g}"
        )
        print(
            f"  Key mapping check: {len(adapter.all_adapter_keys)} adapter tensors -> "
            f"{len(adapter.base_to_adapter_keys)} base weights (all mapped, 0 missing targets)"
        )
    print()

    total_kept = sum(len(s.kept_keys) for s in plan.shards)
    total_merged = sum(s.merged_count for s in plan.shards)
    print(f"Shards ({len(plan.shards)}):")
    for s in plan.shards:
        drop_note = f", dropped={list(s.dropped_keys)}" if s.dropped_keys else ""
        print(f"  {s.shard_name}: kept={len(s.kept_keys)}, merge={s.merged_count}{drop_note}")

    print(
        f"Total: kept={total_kept} tensors ({plan.total_size_bytes / (1024**3):.2f} GiB), "
        f"merged={total_merged} targeted projection tensors, dropped={list(plan.dropped_keys)}"
    )
    print(
        f"Config: _name_or_path={name_or_path!r}, architectures=['LlamaModel'], "
        f"auto_map=removed; tokenizer files={list(TOKENIZER_FILES)}"
    )


def _file_stat_entry(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"size": st.st_size, "mtime": st.st_mtime}


def _write_output_config(mntp_dir: Path, out_dir: Path, name_or_path: str) -> None:
    src_cfg = mntp_dir / "config.json"
    if not src_cfg.is_file():
        raise FileNotFoundError(f"Missing config.json in mntp snapshot: {src_cfg}")
    cfg = json.loads(src_cfg.read_text(encoding="utf-8"))
    cfg["_name_or_path"] = name_or_path
    cfg["architectures"] = ["LlamaModel"]
    cfg.pop("auto_map", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _copy_tokenizer_files(mntp_dir: Path, out_dir: Path) -> list[str]:
    copied: list[str] = []
    for fname in TOKENIZER_FILES:
        src = mntp_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing expected tokenizer file in mntp snapshot: {src}")
        shutil.copy2(src, out_dir / fname)
        copied.append(fname)
    return copied


def execute_merge(plan: MergePlan, out_dir: Path, name_or_path: str) -> dict[str, Any]:
    """Execute the shard-by-shard LoRA merge and write snapshot files to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)

    consumed_mntp: set[str] = set()
    consumed_sup: set[str] = set()
    per_shard_summary: dict[str, dict[str, int]] = {}

    mntp_weights_path = plan.mntp_dir / "adapter_model.safetensors"
    sup_weights_path = plan.sup_dir / "adapter_model.safetensors"

    with (
        safe_open(str(mntp_weights_path), framework="pt", device="cpu") as mntp_f,
        safe_open(str(sup_weights_path), framework="pt", device="cpu") as sup_f,
    ):
        for shard in plan.shards:
            in_shard_path = plan.base_dir / shard.shard_name
            out_shard_path = out_dir / shard.shard_name
            out_tensors: dict[str, torch.Tensor] = {}

            with safe_open(str(in_shard_path), framework="pt", device="cpu") as base_f:
                for key in shard.kept_keys:
                    tensor = base_f.get_tensor(key)

                    if key in plan.mntp.base_to_adapter_keys:
                        a_key, b_key = plan.mntp.base_to_adapter_keys[key]
                        lora_a = mntp_f.get_tensor(a_key)
                        lora_b = mntp_f.get_tensor(b_key)
                        delta = lora_delta(
                            lora_a,
                            lora_b,
                            plan.mntp.scaling,
                            tensor.dtype,
                            fan_in_fan_out=plan.mntp.fan_in_fan_out,
                        )
                        tensor.add_(delta)
                        consumed_mntp.update((a_key, b_key))
                        del lora_a, lora_b, delta

                    if key in plan.supervised.base_to_adapter_keys:
                        a_key, b_key = plan.supervised.base_to_adapter_keys[key]
                        lora_a = sup_f.get_tensor(a_key)
                        lora_b = sup_f.get_tensor(b_key)
                        delta = lora_delta(
                            lora_a,
                            lora_b,
                            plan.supervised.scaling,
                            tensor.dtype,
                            fan_in_fan_out=plan.supervised.fan_in_fan_out,
                        )
                        tensor.add_(delta)
                        consumed_sup.update((a_key, b_key))
                        del lora_a, lora_b, delta

                    out_tensors[key] = tensor

            save_file(out_tensors, str(out_shard_path), metadata={"format": "pt"})
            per_shard_summary[shard.shard_name] = {
                "kept": len(shard.kept_keys),
                "merged": shard.merged_count,
            }
            del out_tensors
            gc.collect()

    if consumed_mntp != plan.mntp.all_adapter_keys:
        unconsumed = sorted(plan.mntp.all_adapter_keys - consumed_mntp)
        raise RuntimeError(f"Unconsumed mntp adapter keys: {unconsumed}")
    if consumed_sup != plan.supervised.all_adapter_keys:
        unconsumed = sorted(plan.supervised.all_adapter_keys - consumed_sup)
        raise RuntimeError(f"Unconsumed supervised adapter keys: {unconsumed}")

    index_out = {
        "metadata": {"total_size": plan.total_size_bytes},
        "weight_map": plan.weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_out, indent=2) + "\n", encoding="utf-8")

    _write_output_config(plan.mntp_dir, out_dir, name_or_path)
    copied_tokenizer = _copy_tokenizer_files(plan.mntp_dir, out_dir)

    base_files = ["model.safetensors.index.json"] + [s.shard_name for s in plan.shards]
    mntp_files = ["adapter_config.json", "adapter_model.safetensors", "config.json"] + copied_tokenizer
    sup_files = ["adapter_config.json", "adapter_model.safetensors"]

    merge_info = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "name_or_path": name_or_path,
        "sources": {
            "base_snapshot": {
                "path": str(plan.base_dir),
                "files": {f: _file_stat_entry(plan.base_dir / f) for f in base_files},
            },
            "mntp_snapshot": {
                "path": str(plan.mntp_dir),
                "files": {f: _file_stat_entry(plan.mntp_dir / f) for f in mntp_files},
            },
            "supervised_snapshot": {
                "path": str(plan.sup_dir),
                "files": {f: _file_stat_entry(plan.sup_dir / f) for f in sup_files},
            },
        },
        "adapters": {
            "mntp": {
                "r": plan.mntp.config["r"],
                "lora_alpha": plan.mntp.config["lora_alpha"],
                "use_rslora": bool(plan.mntp.config.get("use_rslora", False)),
                "fan_in_fan_out": plan.mntp.fan_in_fan_out,
                "scaling": plan.mntp.scaling,
                "merged_tensors": len(plan.mntp.base_to_adapter_keys),
                "adapter_tensors": len(plan.mntp.all_adapter_keys),
            },
            "supervised": {
                "r": plan.supervised.config["r"],
                "lora_alpha": plan.supervised.config["lora_alpha"],
                "use_rslora": bool(plan.supervised.config.get("use_rslora", False)),
                "fan_in_fan_out": plan.supervised.fan_in_fan_out,
                "scaling": plan.supervised.scaling,
                "merged_tensors": len(plan.supervised.base_to_adapter_keys),
                "adapter_tensors": len(plan.supervised.all_adapter_keys),
            },
        },
        "dropped_tensors": list(plan.dropped_keys),
        "kept_tensors_total": len(plan.weight_map),
        "merged_tensors_total": sum(s.merged_count for s in plan.shards),
        "per_shard": per_shard_summary,
    }
    (out_dir / "merge_info.json").write_text(json.dumps(merge_info, indent=2) + "\n", encoding="utf-8")
    return merge_info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Meta-Llama-3-8B-Instruct + LLM2Vec mntp + supervised LoRAs shard-by-shard."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the merged bf16 snapshot.")
    parser.add_argument(
        "--name-or-path",
        default=DEFAULT_NAME_OR_PATH,
        help=f"Value for _name_or_path in output config.json (default: {DEFAULT_NAME_OR_PATH}).",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=None,
        help="Path to HuggingFace hub cache directory (default: auto-detect ~/.cache/huggingface/hub).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the merge plan and validate adapter mappings without writing output or loading tensor data.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hub_dir = resolve_hf_cache(args.hf_cache)
    base_dir = resolve_snapshot_dir(hub_dir, BASE_REPO_DIR)
    mntp_dir = resolve_snapshot_dir(hub_dir, MNTP_REPO_DIR)
    sup_dir = resolve_snapshot_dir(hub_dir, SUPERVISED_REPO_DIR)

    plan = build_merge_plan(base_dir, mntp_dir, sup_dir)
    print_plan(plan, args.name_or_path, args.out, dry_run=args.dry_run)
    if args.dry_run:
        return 0

    execute_merge(plan, args.out, args.name_or_path)
    print(f"Merge complete: wrote {len(plan.shards)} shards to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
