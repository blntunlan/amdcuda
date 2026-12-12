"""Unit tests for split_encoder.py: memory guard, teardown, single LLM load, cache key normalisation.

No model is loaded; LLM loading and memory probes are mocked. Run from the kimodo repo so
kimodo.sanitize is importable (like the worker):

    cd %USERPROFILE%\\kimodo-rx6650\\kimodo
    ..\\.venv\\Scripts\\python.exe -m unittest E:\\Projeler\\amdcuda\\studio\\worker\\test_split_encoder.py -v
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_encoder as se  # noqa: E402


def fake_vec(seed=0):
    return np.random.default_rng(seed).standard_normal(se.LLM_DIM).astype(np.float32)


class CudaOff(unittest.TestCase):
    """Pretend a GPU exists without touching the real one (it may be in use by another process)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name, value in [("is_available", lambda: True), ("synchronize", lambda *a: None), ("empty_cache", lambda: None)]:
            p = mock.patch.object(se.torch.cuda, name, value)
            p.start()
            self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for k in ("KIMODO_ENCODER_GPU_GIB", "KIMODO_ENCODER_CPU_GIB", "KIMODO_ENCODER_MIN_FREE_RAM_GIB"):
            os.environ.pop(k, None)


class TestDefaults(CudaOff):
    def test_default_gpu_budget_is_4_gib(self):
        self.assertEqual(se.LazySplitEncoder(self.tmp.name).gpu_gib, 4.0)

    def test_env_overrides_default(self):
        os.environ["KIMODO_ENCODER_GPU_GIB"] = "3.5"
        self.assertEqual(se.LazySplitEncoder(self.tmp.name).gpu_gib, 3.5)


class TestMemoryGuard(CudaOff):
    def test_low_ram_refuses_before_any_cuda_call(self):
        with mock.patch.object(se, "free_ram_gib", return_value=2.0), mock.patch.object(se, "free_vram_gib") as vram:
            with self.assertRaises(se.EncoderMemoryError) as cm:
                se.plan_memory(4.0)
        self.assertIn("RAM", str(cm.exception))
        vram.assert_not_called()

    def test_low_vram_refuses(self):
        with mock.patch.object(se, "free_ram_gib", return_value=10.0), mock.patch.object(se, "free_vram_gib", return_value=(2.0, 8.0)):
            with self.assertRaises(se.EncoderMemoryError) as cm:
                se.plan_memory(4.0)
        self.assertIn("VRAM", str(cm.exception))

    def test_gpu_budget_clamped_to_free_vram_minus_headroom(self):
        with mock.patch.object(se, "free_ram_gib", return_value=10.0), mock.patch.object(se, "free_vram_gib", return_value=(4.2, 8.0)):
            plan = se.plan_memory(5.5)
        self.assertAlmostEqual(plan["gpu_gib"], 3.2)
        self.assertAlmostEqual(plan["cpu_gib"], 7.0)

    def test_cpu_budget_clamped_to_free_ram(self):
        with mock.patch.object(se, "free_ram_gib", return_value=5.0), mock.patch.object(se, "free_vram_gib", return_value=(7.0, 8.0)):
            plan = se.plan_memory(4.0)
        self.assertEqual(plan["gpu_gib"], 4.0)
        self.assertAlmostEqual(plan["cpu_gib"], 2.5)

    def test_stock_cpu_encoder_refused_on_16gb_machine(self):
        enc = se.LazySplitEncoder(self.tmp.name, gpu_gib=0)
        with mock.patch.object(se, "free_ram_gib", return_value=9.0):
            with self.assertRaises(se.EncoderMemoryError) as cm:
                enc.encode_uncached(["A person walks."])
        self.assertIn("stock CPU", str(cm.exception))
        self.assertEqual(enc.llm_loads, 0)

    def test_guard_trip_reaches_caller_and_nothing_is_cached(self):
        enc = se.LazySplitEncoder(self.tmp.name)
        with mock.patch.object(se, "free_ram_gib", return_value=1.0), mock.patch.object(enc, "_load_split_model") as load:
            with self.assertRaises(se.EncoderMemoryError):
                enc(["A person walks."])
        load.assert_not_called()
        self.assertEqual(list(enc.cache_dir.iterdir()), [])


class TestTeardown(CudaOff):
    def test_load_error_still_frees_and_reports(self):
        stages = []
        enc = se.LazySplitEncoder(self.tmp.name, progress=lambda stage, **i: stages.append(stage))
        freed = mock.Mock()
        with mock.patch.object(se, "free_ram_gib", return_value=10.0), \
                mock.patch.object(se, "free_vram_gib", return_value=(7.0, 8.0)), \
                mock.patch.object(se, "_free_cuda", freed), \
                mock.patch.object(enc, "_load_split_model", side_effect=RuntimeError("HIP out of memory")):
            with self.assertRaises(RuntimeError):
                enc.encode_uncached(["A person walks."])
        freed.assert_called()
        self.assertEqual(stages, ["encoder_loading", "encoder_freed"])


class TestSingleLoadAndCache(CudaOff):
    def test_one_llm_load_for_all_missing_segments(self):
        enc = se.LazySplitEncoder(self.tmp.name)
        calls = []

        def fake_split(texts):
            calls.append(list(texts))
            return [fake_vec(i) for i, _ in enumerate(texts)]

        with mock.patch.object(enc, "_encode_split", side_effect=fake_split):
            segs = ["A person stands still.", "A person waves.", "A person stands still."]
            self.assertEqual(len(enc.missing(segs)), 2)
            enc(segs)  # the worker's pre-warm call
            for s in segs:  # what Kimodo then does, once per segment
                enc([s])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], ["A person stands still.", "A person waves."])
        self.assertEqual(enc.missing(segs), [])

    def test_cache_key_uses_kimodo_sanitize(self):
        enc = se.LazySplitEncoder(self.tmp.name)
        self.assertEqual(enc._path("a person   does a T-pose"), enc._path("A person does a t-pose."))
        self.assertEqual(enc._path("A person jumps!"), enc._path("A person jumps!"))
        self.assertNotEqual(enc._path("A person jumps!"), enc._path("A person jumps."))

    def test_normalisation_is_idempotent(self):
        for raw in ["a person does a T-pose", "A person jumps!.", "  walk (slowly) ", "A person stands. A person sits."]:
            once = se.normalize_prompt(raw)
            self.assertEqual(se.normalize_prompt(once), once)

    def test_external_preencode_and_worker_agree(self):
        """preencode.py-style raw prompt + worker's parse_segments output -> same cache file."""
        enc = se.LazySplitEncoder(self.tmp.name)
        raw = "A person stands in a shooting stance holding a rifle with both hands"
        external = raw.strip() + "."  # the external script's own normalisation
        worker = se.normalize_prompt(raw)  # studio_constraints.parse_segments
        self.assertEqual(enc._path(external), enc._path(worker))

    def test_corrupt_cache_file_is_re_encoded(self):
        enc = se.LazySplitEncoder(self.tmp.name)
        np.save(enc._path("A person walks."), np.zeros(10, dtype=np.float32))
        self.assertEqual(enc.missing(["A person walks."]), ["A person walks."])
        with self.assertRaises(RuntimeError):
            enc.store("A person walks.", np.full(se.LLM_DIM, np.nan, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
