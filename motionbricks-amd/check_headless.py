"""Headless check: the same real request on CPU (reference) and on the AMD GPU (DirectML).

Runs the two chained generations of docs/examples/generate_once.py for SOMA, once per
provider, then compares the generated poses and reports per-stage timings.

    python check_headless.py [--precision fp16|fp32] [--repeats 20]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("MB_SRC", Path.home() / "motionbricks-src" / "motionbricks"))
sys.path[:0] = [str(HERE), str(SRC), str(SRC / "docs" / "examples")]

from mb_amd.ort_engine import install  # noqa: E402

install()

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from motionbricks.model.contract import MODEL_POSES_PER_TOKEN, MODEL_SAMPLE_RATE  # noqa: E402
from motionbricks.model.soma.contract import SOMA_N1_FP16_ONNX_PATH, SOMA_N1_FP32_ONNX_PATH  # noqa: E402
from motionbricks.model.soma.engine import MotionBricksSOMAEngine  # noqa: E402

import _rig  # noqa: E402

CONTEXT_END = 1.0
TARGET_TIMES = (1.8, 3.4)


def run(provider: str, onnx_path: Path, repeats: int) -> dict:
    os.environ["MB_PROVIDER"] = provider
    skeleton = _rig.load_skeleton_from_usd(
        _rig.get_asset_file("human", "soma_base_skel_minimal_no_root.usd"), _rig.SOMA_SKELETON_PRIM_PATH,
    )
    clip = _rig.load_bvh(str(_rig.ASSETS / "soma" / f"{_rig.WALK}.bvh"), skeleton)
    to_runtime = _rig.SpaceConverter(_rig.FacingDirectionType.MUJOCO).convert_transform(wp.transform_identity())
    engine = MotionBricksSOMAEngine(onnx_path, model_to_runtime=to_runtime)
    rig = _rig.Rig(engine, clip, skeleton, skeleton.reference_local_transforms, to_runtime)

    motions, stage_ms, wall_ms = [], [], []
    with engine:
        context = engine.create_input(skeleton)
        target = engine.create_input(skeleton)
        output = engine.create_output(skeleton)
        start_context = wp.empty_like(context.poses)
        target_poses = wp.empty_like(context.poses)
        _rig.sample_window(rig, CONTEXT_END - (MODEL_POSES_PER_TOKEN - 1) / MODEL_SAMPLE_RATE, start_context)

        for repeat in range(repeats):
            context_poses = wp.clone(start_context)
            for target_time in TARGET_TIMES:
                _rig.sample_window(rig, target_time, target_poses)
                context.update_from_poses(context_poses, stream=None)
                target.update_from_poses(target_poses, stream=None)
                started = time.perf_counter()
                engine.generate_animation(context, target, output)
                wall_ms.append((time.perf_counter() - started) * 1000.0)
                stage_ms.append(dict(engine.timer.milliseconds))
                frames = output.num_frames
                if repeat == 0:
                    motions.append(output.poses[:frames].numpy().copy())
                context_poses = wp.clone(output.poses[frames - MODEL_POSES_PER_TOKEN:frames])
        providers = engine.ort_providers

    warm = stage_ms[2:] or stage_ms  # the first generations include warm-up
    return {
        "providers": providers,
        "frames": [m.shape[0] for m in motions],
        "motions": motions,
        "wall_ms_median": float(np.median(wall_ms[2:] or wall_ms)),
        "stage_ms_median": {k: float(np.median([s[k] for s in warm])) for k in warm[0]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp32")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    onnx_path = SOMA_N1_FP16_ONNX_PATH if args.precision == "fp16" else SOMA_N1_FP32_ONNX_PATH

    cpu = run("cpu", onnx_path, args.repeats)
    gpu = run("auto", onnx_path, args.repeats)

    report = {"precision": args.precision}
    for name, result in (("cpu", cpu), ("gpu", gpu)):
        report[name] = {k: v for k, v in result.items() if k != "motions"}
    same_frames = cpu["frames"] == gpu["frames"]
    report["same_frame_counts"] = same_frames
    if same_frames:
        # Each pose is joints x transform (position xyz + quaternion xyzw).
        diffs = []
        for a, b in zip(cpu["motions"], gpu["motions"]):
            a, b = a.reshape(a.shape[0], -1, 7), b.reshape(b.shape[0], -1, 7)
            pos = np.abs(a[..., :3] - b[..., :3]).max()
            dots = np.abs(np.sum(a[..., 3:] * b[..., 3:], axis=-1)).clip(0, 1)
            angle = np.degrees(2 * np.arccos(dots)).max()
            diffs.append({"max_position_m": float(pos), "max_rotation_deg": float(angle)})
        report["cpu_vs_gpu"] = diffs
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
