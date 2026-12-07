#!/usr/bin/env python3
"""Step 4b & Step 7 Dual-Order Real-Data Replay Test.

Replays real recorded observations (wrist, left_shoulder, right_shoulder, q, grip, task)
from 10 distinct MolmoSpaces episodes into the zero-arg candidate server in BOTH
shoulder-camera orders:
  - Session A: canonical ('left', 'right')
  - Session B: swapped   ('right', 'left')
Verifies that the automatic once-per-session camera detector yields BITWISE IDENTICAL
(32, 8) action chunks (max_abs_diff == 0.0) across both orders on 10/10 episodes!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import av
import numpy as np
import pyarrow.parquet as pq
from positronic.offboard.client import InferenceClient
from positronic_model_server.serialization import encode_jpeg
from positronic_wire import registry
from positronic_wire.wire import SESSION_PATH, HostPortAddress


def read_frame0(p: Path) -> np.ndarray:
    with av.open(str(p)) as c:
        for f in c.decode(video=0):
            return f.to_ndarray(format="rgb24")
    raise RuntimeError(p)


def resize_pad_640x360(img: np.ndarray) -> np.ndarray:
    if img.shape == (360, 640, 3):
        return img
    # Center-pad / resize via PIL if needed
    from PIL import Image
    im = Image.fromarray(img)
    im.thumbnail((640, 360))
    canvas = Image.new("RGB", (640, 360), (0, 0, 0))
    ox = (640 - im.width) // 2
    oy = (360 - im.height) // 2
    canvas.paste(im, (ox, oy))
    return np.asarray(canvas, dtype=np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--episodes-root", default="/mnt/c/dev/PhAIL/phail-competition/evals/flux3_sd_fp8r_3cam_both/episodes")
    ap.add_argument("--num-episodes", type=int, default=10)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    ep_dirs = sorted(p.parent for p in Path(args.episodes_root).glob("*/*/static.json"))[: args.num_episodes]
    wire = registry.client_wire("websocket")
    client = InferenceClient(
        wire,
        HostPortAddress(args.host, args.port, SESSION_PATH, ""),
        open_timeout=30.0,
        connect_deadline=60.0,
        infer_timeout=30.0,
    )

    results = []
    exact_count = 0
    for ep_dir in ep_dirs:
        st = json.loads((ep_dir / "static.json").read_text())
        sides = tuple(st.get("molmo.exterior_sides", ["left", "right"]))
        task = st.get("eval.task", st.get("task", "Pick up the object"))
        q0 = np.asarray(pq.read_table(ep_dir / "robot_state.q.parquet")["value"].to_pylist()[0], dtype=np.float32)
        g0 = np.asarray([pq.read_table(ep_dir / "grip.parquet")["value"].to_pylist()[0]], dtype=np.float32)
        wrist = resize_pad_640x360(read_frame0(ep_dir / "image.wrist.mp4"))
        ext1 = resize_pad_640x360(read_frame0(ep_dir / "image.exterior.mp4"))
        ext2 = resize_pad_640x360(read_frame0(ep_dir / "image.exterior_2.mp4"))

        left_img, right_img = (ext1, ext2) if sides == ("left", "right") else (ext2, ext1)

        obs_lr = {
            "observation/wrist_image_left": encode_jpeg(wrist, quality=90),
            "observation/exterior_image_1_left": encode_jpeg(left_img, quality=90),
            "observation/exterior_image_2_left": encode_jpeg(right_img, quality=90),
            "observation/joint_position": q0,
            "observation/gripper_position": g0,
            "prompt": task,
        }
        obs_rl = {
            "observation/wrist_image_left": encode_jpeg(wrist, quality=90),
            "observation/exterior_image_1_left": encode_jpeg(right_img, quality=90),
            "observation/exterior_image_2_left": encode_jpeg(left_img, quality=90),
            "observation/joint_position": q0,
            "observation/gripper_position": g0,
            "prompt": task,
        }

        s_lr = client.new_session()
        try:
            a_lr = np.asarray(s_lr.infer(obs_lr)["action"], dtype=np.float32)
        finally:
            s_lr.close()

        s_rl = client.new_session()
        try:
            a_rl = np.asarray(s_rl.infer(obs_rl)["action"], dtype=np.float32)
        finally:
            s_rl.close()

        max_diff = float(np.max(np.abs(a_lr - a_rl)))
        exact = bool(np.array_equal(a_lr, a_rl))
        if exact:
            exact_count += 1
        results.append({
            "episode": ep_dir.name,
            "task": task,
            "exact_equal": exact,
            "max_abs_diff": max_diff,
            "action_finite": bool(np.isfinite(a_lr).all() and np.isfinite(a_rl).all()),
        })

    payload = {
        "episodes_tested": len(results),
        "exact_dual_order_matches": exact_count,
        "all_exact": exact_count == len(results) and len(results) > 0,
        "per_episode": results,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n")
    return 0 if payload["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
