"""Unit tests for studio/worker/merge_encoder.py using synthetic tensors."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from peft import LoraConfig, get_peft_model
from peft.tuners.lora import Linear as PeftLoraLinear
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn

try:
    from studio.worker import merge_encoder
except ImportError:  # Allow running directly as `python studio/worker/test_merge_encoder.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import merge_encoder  # type: ignore[no-redef]


class _TinyLinearBlock(nn.Module):
    def __init__(self, in_features: int = 32, out_features: int = 64) -> None:
        super().__init__()
        self.q_proj = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)


def _init_random_linear(linear: nn.Linear) -> None:
    with torch.no_grad():
        linear.weight.normal_(mean=0.0, std=0.25)


def _set_nonzero_lora(lora_layer, adapter_name: str = "default") -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        a_weight = lora_layer.lora_A[adapter_name].weight
        b_weight = lora_layer.lora_B[adapter_name].weight
        a_weight.normal_(mean=0.0, std=0.2)
        b_weight.normal_(mean=0.0, std=0.2)
        # Ensure neither factor happens to be all zeros.
        a_weight[0, 0] = 0.5
        b_weight[0, 0] = -0.5
        return a_weight.detach().clone(), b_weight.detach().clone()


class MergeEncoderTests(unittest.TestCase):
    def test_single_adapter_matches_peft_merge(self) -> None:
        torch.manual_seed(1234)
        model = _TinyLinearBlock(in_features=32, out_features=64)
        _init_random_linear(model.q_proj)
        base_weight = model.q_proj.weight.detach().clone()

        cfg = LoraConfig(r=4, lora_alpha=12, target_modules=["q_proj"], bias="none")
        peft_model = get_peft_model(model, cfg, autocast_adapter_dtype=False)
        lora_a, lora_b = _set_nonzero_lora(peft_model.base_model.model.q_proj)

        merged = peft_model.merge_and_unload()
        peft_weight = merged.q_proj.weight.detach().clone()

        delta = merge_encoder.lora_delta(lora_a, lora_b, scaling=12 / 4, out_dtype=torch.bfloat16)
        manual_weight = base_weight + delta

        self.assertFalse(torch.equal(base_weight, peft_weight))
        self.assertEqual(manual_weight.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(manual_weight, peft_weight))

    def test_safe_merge_with_fp32_adapters_matches_peft_merge(self) -> None:
        torch.manual_seed(4321)
        model = _TinyLinearBlock(in_features=32, out_features=64)
        _init_random_linear(model.q_proj)
        base_weight = model.q_proj.weight.detach().clone()

        cfg = LoraConfig(r=4, lora_alpha=12, target_modules=["q_proj"], bias="none")
        peft_model = get_peft_model(model, cfg, autocast_adapter_dtype=True)
        lora_a, lora_b = _set_nonzero_lora(peft_model.base_model.model.q_proj)
        self.assertEqual(lora_a.dtype, torch.float32)

        merged = peft_model.merge_and_unload(safe_merge=True)
        peft_weight = merged.q_proj.weight.detach().clone()

        delta = merge_encoder.lora_delta(lora_a, lora_b, scaling=12 / 4, out_dtype=torch.bfloat16)
        self.assertTrue(torch.equal(base_weight + delta, peft_weight))

    def test_two_adapters_sequential_matches_peft_merge(self) -> None:
        torch.manual_seed(5678)
        model = _TinyLinearBlock(in_features=32, out_features=64)
        _init_random_linear(model.q_proj)
        base_weight = model.q_proj.weight.detach().clone()

        # Adapter 1 (standard scaling)
        cfg1 = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], bias="none")
        peft_1 = get_peft_model(model, cfg1, autocast_adapter_dtype=False)
        a1, b1 = _set_nonzero_lora(peft_1.base_model.model.q_proj)
        merged_1 = peft_1.merge_and_unload()

        # Adapter 2 (rsLoRA scaling) stacked on the merged result of Adapter 1
        cfg2 = LoraConfig(r=8, lora_alpha=12, use_rslora=True, target_modules=["q_proj"], bias="none")
        peft_2 = get_peft_model(merged_1, cfg2, autocast_adapter_dtype=False)
        a2, b2 = _set_nonzero_lora(peft_2.base_model.model.q_proj)
        merged_2 = peft_2.merge_and_unload()
        peft_weight = merged_2.q_proj.weight.detach().clone()

        manual = base_weight.clone()
        manual.add_(merge_encoder.lora_delta(a1, b1, scaling=8 / 4, out_dtype=torch.bfloat16))
        manual.add_(merge_encoder.lora_delta(a2, b2, scaling=12 / math.sqrt(8), out_dtype=torch.bfloat16))

        self.assertTrue(torch.equal(manual, peft_weight))

    def test_peft_lora_linear_fan_in_fan_out(self) -> None:
        torch.manual_seed(99)
        base = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
        _init_random_linear(base)
        # Transpose base weight so fan_in_fan_out=True is valid for shape (32, 64)
        base.weight = nn.Parameter(base.weight.detach().T.contiguous())
        base_weight = base.weight.detach().clone()

        lora_mod = PeftLoraLinear(base, "default", r=4, lora_alpha=16, fan_in_fan_out=True)
        a, b = _set_nonzero_lora(lora_mod)
        lora_mod.merge()
        peft_weight = lora_mod.get_base_layer().weight.detach().clone()

        delta = merge_encoder.lora_delta(a, b, scaling=16 / 4, out_dtype=torch.bfloat16, fan_in_fan_out=True)
        self.assertTrue(torch.equal(base_weight + delta, peft_weight))

    def test_adapter_key_mapping(self) -> None:
        cases = [
            (
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight",
                ("model.layers.0.self_attn.q_proj.weight", "lora_A"),
            ),
            (
                "base_model.model.layers.31.self_attn.v_proj.lora_B.weight",
                ("model.layers.31.self_attn.v_proj.weight", "lora_B"),
            ),
            (
                "base_model.model.layers.12.mlp.gate_proj.lora_A.weight",
                ("model.layers.12.mlp.gate_proj.weight", "lora_A"),
            ),
            (
                "base_model.model.layers.7.mlp.down_proj.lora_B.weight",
                ("model.layers.7.mlp.down_proj.weight", "lora_B"),
            ),
        ]
        for adapter_key, expected in cases:
            self.assertEqual(merge_encoder.adapter_key_to_base_key(adapter_key), expected)

        for bad_key in (
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.layers.0.self_attn.q_proj.weight",
            "base_model.model..lora_A.weight",
            "base_model.model.lora_A.weight",
        ):
            with self.assertRaises(ValueError):
                merge_encoder.adapter_key_to_base_key(bad_key)

    def test_compute_scaling_and_validation(self) -> None:
        self.assertEqual(
            merge_encoder.compute_scaling({"peft_type": "LORA", "bias": "none", "r": 16, "lora_alpha": 32}),
            2.0,
        )
        self.assertAlmostEqual(
            merge_encoder.compute_scaling(
                {"peft_type": "LORA", "bias": "none", "r": 16, "lora_alpha": 32, "use_rslora": True}
            ),
            32.0 / math.sqrt(16),
        )
        for bad_cfg in (
            {"peft_type": "IA3", "bias": "none", "r": 16, "lora_alpha": 32},
            {"peft_type": "LORA", "bias": "all", "r": 16, "lora_alpha": 32},
            {"peft_type": "LORA", "bias": "none", "r": 16, "lora_alpha": 32, "rank_pattern": {"q_proj": 8}},
            {"peft_type": "LORA", "bias": "none", "r": 16, "lora_alpha": 32, "modules_to_save": ["norm"]},
            {"peft_type": "LORA", "bias": "none", "r": 0, "lora_alpha": 32},
        ):
            with self.assertRaises(ValueError):
                merge_encoder.compute_scaling(bad_cfg)

    def test_synthetic_sharded_merge_and_fail_loud(self) -> None:
        torch.manual_seed(2026)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            mntp_dir = root / "mntp"
            sup_dir = root / "sup"
            out_dir = root / "out"
            base_dir.mkdir()
            mntp_dir.mkdir()
            sup_dir.mkdir()

            shard1_tensors = {
                "model.embed_tokens.weight": torch.randn(40, 16, dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": torch.randn(24, 16, dtype=torch.bfloat16),
            }
            shard2_tensors = {
                "model.layers.1.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
                "model.layers.1.mlp.gate_proj.weight": torch.randn(24, 16, dtype=torch.bfloat16),
                "model.norm.weight": torch.randn(16, dtype=torch.bfloat16),
                "lm_head.weight": torch.randn(40, 16, dtype=torch.bfloat16),
            }
            save_file(shard1_tensors, str(base_dir / "model-00001-of-00002.safetensors"), metadata={"format": "pt"})
            save_file(shard2_tensors, str(base_dir / "model-00002-of-00002.safetensors"), metadata={"format": "pt"})

            weight_map = {k: "model-00001-of-00002.safetensors" for k in shard1_tensors}
            weight_map.update({k: "model-00002-of-00002.safetensors" for k in shard2_tensors})
            total_size = sum(t.numel() * t.element_size() for t in (*shard1_tensors.values(), *shard2_tensors.values()))
            (base_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}),
                encoding="utf-8",
            )

            def write_adapter(dest: Path, r: int, alpha: int) -> dict[str, torch.Tensor]:
                cfg = {
                    "peft_type": "LORA",
                    "bias": "none",
                    "fan_in_fan_out": False,
                    "r": r,
                    "lora_alpha": alpha,
                    "use_rslora": False,
                    "target_modules": ["q_proj", "gate_proj"],
                    "rank_pattern": {},
                    "alpha_pattern": {},
                    "modules_to_save": None,
                }
                (dest / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
                tensors = {}
                for layer_idx in (0, 1):
                    for sub, out_dim in (("self_attn.q_proj", 16), ("mlp.gate_proj", 24)):
                        tensors[f"base_model.model.layers.{layer_idx}.{sub}.lora_A.weight"] = torch.randn(
                            r, 16, dtype=torch.float32
                        )
                        tensors[f"base_model.model.layers.{layer_idx}.{sub}.lora_B.weight"] = torch.randn(
                            out_dim, r, dtype=torch.float32
                        )
                save_file(tensors, str(dest / "adapter_model.safetensors"))
                return tensors

            mntp_tensors = write_adapter(mntp_dir, r=4, alpha=8)
            sup_tensors = write_adapter(sup_dir, r=4, alpha=12)

            (mntp_dir / "config.json").write_text(
                json.dumps(
                    {
                        "_name_or_path": "old/path",
                        "architectures": ["LlamaEncoderModel"],
                        "auto_map": {"AutoModel": "some/auto_map"},
                        "hidden_size": 16,
                    }
                ),
                encoding="utf-8",
            )
            for fname in merge_encoder.TOKENIZER_FILES:
                (mntp_dir / fname).write_text(json.dumps({"file": fname}), encoding="utf-8")

            plan = merge_encoder.build_merge_plan(base_dir, mntp_dir, sup_dir)
            merge_info = merge_encoder.execute_merge(plan, out_dir, name_or_path="custom/llama3")

            out_index = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertNotIn("lm_head.weight", out_index["weight_map"])
            expected_kept_bytes = total_size - shard2_tensors["lm_head.weight"].numel() * 2
            self.assertEqual(out_index["metadata"]["total_size"], expected_kept_bytes)

            out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(out_cfg["_name_or_path"], "custom/llama3")
            self.assertEqual(out_cfg["architectures"], ["LlamaModel"])
            self.assertNotIn("auto_map", out_cfg)

            for fname in merge_encoder.TOKENIZER_FILES:
                self.assertEqual((out_dir / fname).read_text(encoding="utf-8"), (mntp_dir / fname).read_text("utf-8"))

            self.assertEqual(merge_info["merged_tensors_total"], 4)
            self.assertEqual(merge_info["kept_tensors_total"], 6)

            with (
                safe_open(str(out_dir / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f1,
                safe_open(str(out_dir / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f2,
            ):
                self.assertNotIn("lm_head.weight", f2.keys())
                self.assertTrue(torch.equal(f1.get_tensor("model.embed_tokens.weight"), shard1_tensors["model.embed_tokens.weight"]))
                self.assertTrue(torch.equal(f2.get_tensor("model.norm.weight"), shard2_tensors["model.norm.weight"]))

                for shard_f, orig_dict, layer_idx in ((f1, shard1_tensors, 0), (f2, shard2_tensors, 1)):
                    for sub in ("self_attn.q_proj", "mlp.gate_proj"):
                        base_key = f"model.layers.{layer_idx}.{sub}.weight"
                        a_key = f"base_model.model.layers.{layer_idx}.{sub}.lora_A.weight"
                        b_key = f"base_model.model.layers.{layer_idx}.{sub}.lora_B.weight"
                        expected = orig_dict[base_key].clone()
                        expected.add_(
                            merge_encoder.lora_delta(mntp_tensors[a_key], mntp_tensors[b_key], 2.0, torch.bfloat16)
                        )
                        expected.add_(
                            merge_encoder.lora_delta(sup_tensors[a_key], sup_tensors[b_key], 3.0, torch.bfloat16)
                        )
                        self.assertTrue(torch.equal(shard_f.get_tensor(base_key), expected))

            # Fail loudly if a targeted module is missing adapter weights
            incomplete = dict(sup_tensors)
            del incomplete["base_model.model.layers.1.mlp.gate_proj.lora_A.weight"]
            del incomplete["base_model.model.layers.1.mlp.gate_proj.lora_B.weight"]
            save_file(incomplete, str(sup_dir / "adapter_model.safetensors"))
            with self.assertRaises(ValueError):
                merge_encoder.build_merge_plan(base_dir, mntp_dir, sup_dir)

            # Fail loudly if an adapter key maps to a nonexistent base key
            extra = dict(mntp_tensors)
            extra["base_model.model.layers.99.self_attn.q_proj.lora_A.weight"] = torch.randn(4, 16)
            extra["base_model.model.layers.99.self_attn.q_proj.lora_B.weight"] = torch.randn(16, 4)
            save_file(extra, str(mntp_dir / "adapter_model.safetensors"))
            with self.assertRaises(ValueError):
                merge_encoder.build_merge_plan(base_dir, mntp_dir, mntp_dir)


if __name__ == "__main__":
    unittest.main()
