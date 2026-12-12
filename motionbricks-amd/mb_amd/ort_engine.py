"""Run MotionBricks on an AMD GPU: ONNX Runtime (DirectML) instead of TensorRT.

MotionBricks puts all of its TensorRT work in `InferenceEngine`. This module swaps
that class's methods for an ONNX Runtime session and leaves the rest of the
runtime as is:

* The network (root module, pose transformer, VQ-VAE decoder) runs in ONNX
  Runtime on the DirectML provider, which is the RX 6650 XT.
* Warp has only CUDA and CPU backends, so the small Warp kernels (pose encoding,
  decoding, endpoint correction, playback) run on the CPU device. Warp accepts
  `stream=None` on CPU, so the engine exposes `stream = None`.
* CUDA events and graphs do not exist on CPU. The stage timer uses
  `perf_counter`, and `bake_cuda_graph` does nothing.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import onnxruntime as ort
import warp as wp

log = logging.getLogger("mb_amd")

GPU_PROVIDER = "DmlExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"

_ORT_DTYPES = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(float16)": np.dtype(np.float16),
}


def select_providers(requested: str) -> list[str]:
    """Return the ONNX Runtime providers to try, best first.

    Args:
        requested: Value of MB_PROVIDER: "dml" (AMD GPU), "cpu", or "auto".
    """
    if requested.lower() == "cpu":
        return [CPU_PROVIDER]
    if GPU_PROVIDER in ort.get_available_providers():
        return [GPU_PROVIDER, CPU_PROVIDER]
    return [CPU_PROVIDER]


def check_provider(requested: str, active: list[str]) -> None:
    """Decide whether the session that ONNX Runtime actually created is acceptable.

    Called once per engine, right after the session is created.

    Args:
        requested: Value of MB_PROVIDER: "dml", "cpu", or "auto".
        active: session.get_providers(), best first. active[0] is the provider
            that runs the network; "CPUExecutionProvider" there means no GPU.
    """
    on_gpu = active[0] == GPU_PROVIDER
    # TODO(human): decide the policy when the network did not land on the GPU.
    pass


MODEL_CACHE = Path(os.environ.get("MB_MODEL_CACHE", Path.home() / "motionbricks-amd" / "models"))


def _dml_model(onnx_path: Path) -> Path:
    """Return the DirectML-compatible copy of onnx_path, building it on first use."""
    cached = MODEL_CACHE / f"{onnx_path.stem}_dml.onnx"
    if not cached.exists() or cached.stat().st_mtime < onnx_path.stat().st_mtime:
        from .dml_fix import rewrite

        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        log.info("Preparing %s for DirectML (one time) -> %s", onnx_path.name, cached)
        partial = cached.with_suffix(".partial")
        count = rewrite(onnx_path, partial)
        partial.replace(cached)
        log.info("Rewrote %d MatMul nodes for DirectML", count)
    return cached


def _manifest_specs(onnx_path: Path) -> dict[str, list[int]]:
    """Read tensor shapes from the *_n1.json manifest that lists onnx_path."""
    import json

    for manifest in onnx_path.parent.glob("*.json"):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        names = {data.get("onnx_filename")} | {
            v.get("onnx_filename") for v in data.get("precision_variants", {}).values()
        }
        if onnx_path.name in names:
            return {spec["name"]: spec["shape"] for spec in data["tensor_specs"]}
    log.warning("No manifest lists %s; using shapes from the ONNX graph", onnx_path.name)
    return {}


def _static_shape(shape: list[Any]) -> tuple[int, ...]:
    # The models take a symbolic batch dimension; the runtime always uses one request.
    return tuple(int(d) if isinstance(d, int) and d > 0 else 1 for d in shape)


class _OrtState:
    """Per-engine ONNX Runtime state, kept off the TensorRT attribute names."""

    def __init__(self, onnx_path: Path, providers: list[str]) -> None:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if GPU_PROVIDER in providers:
            # DirectML requires these two settings.
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        started = time.perf_counter()
        self.session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=providers)
        self.load_seconds = time.perf_counter() - started
        self.providers = self.session.get_providers()
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.last_run_ms = 0.0


def _engine_init(
    self,
    onnx_path: str | Path,
    *,
    build_options: Any = None,
    stream: Any = None,
    cache_dir: str | Path = ".trt-cache",
    force_rebuild: bool = False,
    logger_severity: str = "INFO",
    build_progress_monitor: Any = None,
) -> None:
    from motionbricks.inference.types import TensorMode, TensorSpec

    wp.init()
    self._closed = False
    self._stream = None
    self._cuda_graph = None
    self._onnx_path = Path(onnx_path)

    requested = os.environ.get("MB_PROVIDER", "auto")
    providers = select_providers(requested)
    model_path = self._onnx_path
    if GPU_PROVIDER in providers:
        model_path = _dml_model(self._onnx_path)
    state = _OrtState(model_path, providers)
    self._ort = state
    # Apps reconfigure logging, so this line is printed, not logged: it must always be visible.
    print(
        f"[mb_amd] {self._onnx_path.name} loaded in {state.load_seconds:.1f} s, "
        f"network runs on {state.providers[0]} (requested: {requested})",
        flush=True,
    )
    check_provider(requested, state.providers)

    # Output shapes are symbolic in the ONNX graph; the manifest next to the model has
    # the static batch-of-one shapes the runtime expects.
    manifest = _manifest_specs(self._onnx_path)
    specs: dict[str, TensorSpec] = {}
    for mode, items in ((TensorMode.INPUT, state.session.get_inputs()),
                        (TensorMode.OUTPUT, state.session.get_outputs())):
        for item in items:
            shape = manifest.get(item.name) or _static_shape(item.shape)
            specs[item.name] = TensorSpec(item.name, mode, tuple(shape), _ORT_DTYPES[item.type])
    self._tensor_specs = MappingProxyType(specs)

    device = wp.get_device()
    self._buffers = {
        spec.name: wp.zeros(spec.shape, dtype=wp.dtype_from_numpy(spec.dtype), device=device)
        for spec in specs.values()
    }


def _engine_enqueue(self) -> None:
    self._ensure_open()
    state: _OrtState = self._ort
    # Warp CPU arrays share memory with numpy, so no copies are needed on the way in.
    feeds = {name: self._buffers[name].numpy() for name in state.input_names}
    started = time.perf_counter()
    results = state.session.run(state.output_names, feeds)
    state.last_run_ms = (time.perf_counter() - started) * 1000.0
    if os.environ.get("MB_TRACE"):
        print(f"[mb_amd] inference {state.last_run_ms:.1f} ms on {state.providers[0]}", flush=True)
    for name, value in zip(state.output_names, results):
        np.copyto(self._buffers[name].numpy(), value.reshape(self._buffers[name].shape))


def _engine_close(self) -> None:
    if self._closed:
        return
    self._buffers.clear()
    self._ort = None
    self._closed = True


class PerfCounterTimer:
    """Drop-in GenerationTimer: all work is synchronous on CPU, so wall time is exact."""

    def __init__(self, stream: Any = None) -> None:
        from motionbricks.model.generation import GENERATION_STAGES

        self._stages = GENERATION_STAGES
        self._pending: dict[str, float] = {}
        self.milliseconds = dict.fromkeys(GENERATION_STAGES, 0.0)

    @contextmanager
    def stage(self, name: str):
        started = time.perf_counter()
        yield
        self._pending[name] = (time.perf_counter() - started) * 1000.0

    def read(self) -> None:
        for name in self._stages:
            self.milliseconds[name] = self._pending.get(name, 0.0)
        self._pending.clear()


def install() -> None:
    """Patch MotionBricks in place. Call before importing any `app.*` module."""
    import sys

    stub = str(Path(__file__).resolve().parent.parent / "trt_stub")
    if stub not in sys.path:
        sys.path.insert(0, stub)

    from motionbricks.inference import engine as inference_engine
    from motionbricks.model import generation

    cls = inference_engine.InferenceEngine
    cls.__init__ = _engine_init
    cls.enqueue_async = _engine_enqueue
    cls.synchronize = lambda self: self._ensure_open()
    cls.bake_cuda_graph = lambda self: None
    cls.close = _engine_close
    cls._discard_resources = lambda self, *, synchronize: None
    cls.device = property(lambda self: wp.get_device())
    cls.stream = property(lambda self: None)
    cls.cuda_graph_baked = property(lambda self: True)
    cls.ort_providers = property(lambda self: self._ort.providers)
    cls.ort_last_run_ms = property(lambda self: self._ort.last_run_ms)

    # Scripts and apps ask for "cuda:0"; with no CUDA driver, Warp work goes to the CPU.
    if not wp.is_cuda_available():
        set_device = wp.set_device
        wp.set_device = lambda ident=None: set_device(
            "cpu" if ident is None or str(ident).startswith("cuda") else ident
        )
        wp.set_device("cpu")

    generation.GenerationTimer = PerfCounterTimer
    from motionbricks.model import engine as model_engine

    model_engine.GenerationTimer = PerfCounterTimer

    try:
        from app.utils import model_loading
    except ImportError:
        return
    model_loading.require_tensorrt = lambda: None
