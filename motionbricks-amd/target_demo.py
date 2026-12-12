"""Loop a MotionBricks transition from a running pose to a BVH target pose."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Match run.py, while keeping relative command-line paths relative to the caller.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("MB_SRC", Path.home() / "motionbricks-src" / "motionbricks"))
CALLER_DIR = Path.cwd()
DEFAULT_START = SRC / "assets/motions/soma/locomotion/bs_1d_linear/run_loop_180_R_003__A326.bvh"


def caller_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (CALLER_DIR / path).resolve()


def main() -> int:
    if not (SRC / "motionbricks").is_dir():
        raise SystemExit(f"MotionBricks clone not found: {SRC} (set MB_SRC)")
    sys.path[:0] = [str(HERE), str(SRC)]
    os.chdir(SRC)

    from mb_amd.ort_engine import install

    install()
    import newton.examples
    import numpy as np
    import warp as wp
    from motionbricks.model.contract import ModelRig
    from app import inbetweener_demo as upstream
    from app.utils.cli import add_model_precision_argument, configure_logging, create_gl_parser

    parser = create_gl_parser()
    parser.add_argument("--target", required=True, help="Target SOMA BVH file.")
    parser.add_argument("--target-time", type=float, default=None, help="Target time in seconds; defaults to clip midpoint.")
    parser.add_argument("--start-clip", default=str(DEFAULT_START), help="Start SOMA BVH file.")
    parser.add_argument("--start-time", type=float, default=1.0, help="Start time in seconds.")
    parser.add_argument("--distance", type=float, default=4.0, help="Target distance along the demo's negative Y axis, in meters.")
    parser.add_argument("--poses-to-use", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum viewer frames; default is unlimited.")
    add_model_precision_argument(parser)
    viewer, args = newton.examples.init(parser)
    configure_logging(args)
    demo = None
    try:
        if args.max_frames is not None and args.max_frames < 1:
            raise ValueError("--max-frames must be positive")
        demo = upstream.InbetweenerDemo(viewer, ModelRig.SOMA, fp16=args.model_precision == "fp16")
        with wp.ScopedStream(demo.engine.stream):
            # Supply the chosen path to the same handler used by the file chooser.
            original_choose_clip = upstream.choose_clip
            try:
                for entry, path, requested_time in (
                    (demo.pose_entries[0], caller_path(args.start_clip), args.start_time),
                    (demo.pose_entries[1], caller_path(args.target), args.target_time),
                ):
                    upstream.choose_clip = lambda registry, current, chosen=path: chosen
                    demo._pending_clip = entry
                    demo._choose_pending_clip()
                    if demo.error:
                        raise RuntimeError(demo.error)
                    duration = (entry.clip.num_frames - 1) / entry.clip.sample_rate
                    sample_time = duration / 2 if requested_time is None else requested_time
                    if not 0 <= sample_time <= duration:
                        raise ValueError(f"Sample time {sample_time} is outside {path} (0 to {duration:.3f} seconds)")
                    entry.sample_time = float(np.float32(sample_time))
            finally:
                upstream.choose_clip = original_choose_clip
            target = demo.pose_entries[1]
            target.placement = wp.transform(wp.vec3(0.0, -args.distance, 0.0), target.placement.q)
            target.num_poses_to_use = args.poses_to_use
            demo.refresh_poses()
            demo.play()
            demo._last_frame_time = time.perf_counter()

        frame = passes = generated_frames = 0
        inference_ms = 0.0
        while viewer.is_running() and (args.max_frames is None or frame < args.max_frames):
            frame_started = time.perf_counter()
            demo._switch_pending_rig()
            with wp.ScopedStream(demo.engine.stream):
                demo._choose_pending_clip()
                if demo.error:
                    print(f"[target_demo] {demo.error}", flush=True)
                    return 1
                now = time.perf_counter()
                delta = min(max(now - demo._last_frame_time, 0.0), upstream._MAX_FRAME_SECONDS)
                demo._last_frame_time = now
                was_playing = demo.playing
                was_segment = demo.has_segment
                try:
                    demo.step(delta)
                except Exception as exc:
                    demo.playing = False
                    demo.error = f"Generation failed: {exc}"
                if demo.error:
                    print(f"[target_demo] {demo.error}", flush=True)
                    return 1
                if was_playing and not was_segment and demo.has_segment:
                    generated_frames += demo.output.num_frames
                    inference_ms += demo.engine.timer.milliseconds["inference"]
                if was_playing and not demo.playing:
                    passes += 1
                    print(f"[target_demo] pass {passes}: frames={generated_frames} inference_ms={inference_ms:.1f}", flush=True)
                    generated_frames = 0
                    inference_ms = 0.0
                    demo.play()
                demo.render()
            frame += 1
            time.sleep(max(0.0, 1.0 / 30.0 - (time.perf_counter() - frame_started)))
        return 0
    finally:
        if demo is not None and demo.engine is not None:
            demo.engine.close()
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
