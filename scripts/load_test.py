#!/usr/bin/env python3
"""Realistic load-test & cross-session determinism harness for FLUX 3 Action ModelServer.

Uses Positronic's real InferenceClient / InferenceSession over WebSocket so every call
exercises real JPEG compression, msgpack wire serialization, server queue wait, and
compiled FP8r DiT execution, while capturing exact server-reported `timing.queued` and
`timing.infer` milliseconds.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from positronic.offboard.client import InferenceClient
from positronic_model_server.serialization import encode_jpeg
from positronic_wire import registry
from positronic_wire.wire import SESSION_PATH, HostPortAddress

DISTINCT_PROMPTS: tuple[str, ...] = (
    "Pick up the spoon",
    "Pick up the red mug",
    "Put the banana on the plate on the left",
    "Pick up the shiny silver kettle from the counter",
    "Open the top drawer of the kitchen cabinet carefully",
    "Pick up the slim black remote control and hold it steady",
    "Put the large marker into the upright ceramic mug on the table",
    "Pick up the rectangular green tissue box with tissues next to the sink",
    "Pick all the wooden spoons one by one from the transparent tote and place them into the large grey tote",
    "Close the microwave door completely without knocking over any nearby containers or cups on the kitchen counter",
    "Pick up the glossy brown rounded ceramic cup by its handle or rim, lift it cleanly above the table surface, and keep holding it steadily in the air",
    (
        "Carefully reach over the clutter on the kitchen counter, locate the shiny silver metallic kettle with the "
        "black plastic handle sitting next to the ceramic mug and wooden cutting board, align the parallel jaw "
        "gripper cleanly around the upper handle without colliding with the neighboring objects, close the fingers "
        "firmly, and lift the kettle straight up and hold it steadily above the counter surface"
    ),
)


def query_vram_mib(gpu_index: int = 0) -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return int(out.splitlines()[0].strip()) if out else None
    except Exception:
        return None


class VramMonitor:
    def __init__(self, gpu_index: int = 0, interval_s: float = 0.1) -> None:
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.peak_mib = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        v = query_vram_mib(self.gpu_index)
        if v is not None:
            self.peak_mib = v
        self._thread.start()

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            v = query_vram_mib(self.gpu_index)
            if v is not None and v > self.peak_mib:
                self.peak_mib = v
            self.stop_event.wait(self.interval_s)

    def stop(self) -> int:
        self.stop_event.set()
        self._thread.join(timeout=2.0)
        return self.peak_mib


def make_flux_obs(session_idx: int, step_idx: int = 0, *, width: int = 640, height: int = 360) -> dict[str, Any]:
    """Build a realistic JPEG-encoded FLUX native observation matching Flux3Model's client_stack."""
    rng = np.random.default_rng(10_000 * session_idx + step_idx + 7)
    x = np.linspace(0, 255, width, dtype=np.uint16)[None, :]
    y = np.linspace(0, 255, height, dtype=np.uint16)[:, None]

    def synth_jpeg(offset: int) -> Any:
        arr = np.empty((height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = ((x + offset + step_idx * 3) % 256).astype(np.uint8)
        arr[:, :, 1] = ((y + offset * 3 + step_idx * 5) % 256).astype(np.uint8)
        arr[:, :, 2] = (((x + y) // 2 + offset) % 256).astype(np.uint8)
        noise = rng.integers(0, 16, size=(height, width, 3), dtype=np.uint8)
        return encode_jpeg(np.bitwise_xor(arr, noise), quality=90)

    q = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8], dtype=np.float32) + np.float32(0.01 * (session_idx % 5))
    return {
        "observation/wrist_image_left": synth_jpeg(51),
        "observation/exterior_image_1_left": synth_jpeg(17),
        "observation/exterior_image_2_left": synth_jpeg(93),
        "observation/joint_position": q,
        "observation/gripper_position": np.array([0.0], dtype=np.float32),
        "prompt": DISTINCT_PROMPTS[session_idx % len(DISTINCT_PROMPTS)],
    }


def open_session(host: str, port: int, infer_timeout: float = 30.0):
    wire = registry.client_wire("websocket")
    client = InferenceClient(
        wire,
        HostPortAddress(host, port, SESSION_PATH, ""),
        open_timeout=30.0,
        connect_deadline=60.0,
        infer_timeout=infer_timeout,
    )
    return client, client.new_session()


def summarize_records(records: list[dict[str, float]], elapsed_s: float) -> dict[str, Any]:
    if not records:
        return {"calls": 0, "elapsed_s": round(elapsed_s, 3), "throughput_calls_per_s": 0.0}
    wall = np.array([r["wall_ms"] for r in records], dtype=np.float64)
    queued = np.array([r["queued_ms"] for r in records], dtype=np.float64)
    infer = np.array([r["infer_ms"] for r in records], dtype=np.float64)
    decode = np.array([r["decode_ms"] for r in records], dtype=np.float64)
    return {
        "calls": len(records),
        "elapsed_s": round(elapsed_s, 3),
        "throughput_calls_per_s": round(len(records) / max(elapsed_s, 1e-6), 3),
        "wall_ms": {
            "min": round(float(np.min(wall)), 1),
            "p50": round(float(np.percentile(wall, 50)), 1),
            "p95": round(float(np.percentile(wall, 95)), 1),
            "max": round(float(np.max(wall)), 1),
            "mean": round(float(np.mean(wall)), 1),
        },
        "queued_ms": {
            "p50": round(float(np.percentile(queued, 50)), 1),
            "p95": round(float(np.percentile(queued, 95)), 1),
            "max": round(float(np.max(queued)), 1),
            "mean": round(float(np.mean(queued)), 1),
        },
        "infer_ms": {
            "p50": round(float(np.percentile(infer, 50)), 1),
            "p95": round(float(np.percentile(infer, 95)), 1),
            "max": round(float(np.max(infer)), 1),
            "mean": round(float(np.mean(infer)), 1),
        },
        "decode_ms": {
            "p50": round(float(np.percentile(decode, 50)), 1),
            "max": round(float(np.max(decode)), 1),
        },
    }


def run_cadence_phase(
    host: str,
    port: int,
    *,
    num_sessions: int,
    cadence_s: float,
    duration_s: float,
    burst_start: bool = False,
    stagger_cap_s: float | None = None,
    stop_file: str | None = None,
) -> dict[str, Any]:
    """Run N concurrent sessions sending requests at `cadence_s` wall-seconds per call."""
    records: list[dict[str, float]] = []
    wave1_records: list[dict[str, float]] = []
    errors: list[str] = []
    lock = threading.Lock()
    stop_event = threading.Event()
    barrier = threading.Barrier(num_sessions) if burst_start else None

    vram = VramMonitor()
    vram.start()
    t_phase_start = time.monotonic()

    def worker(idx: int) -> None:
        client = None
        session = None
        try:
            client, session = open_session(host, port)
            if barrier is not None:
                barrier.wait(timeout=60.0)
            else:
                # Stagger initial start evenly across full cadence window (or capped window for burst worst-case)
                win = min(cadence_s, stagger_cap_s) if stagger_cap_s is not None else cadence_s
                stagger = (idx / max(num_sessions, 1)) * win
                if stop_event.wait(stagger):
                    return

            step = 0
            while not stop_event.is_set():
                if time.monotonic() - t_phase_start >= duration_s:
                    break
                if stop_file and os.path.exists(stop_file):
                    break
                obs = make_flux_obs(idx, step)
                t0 = time.perf_counter()
                out = session.infer(obs)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                if not isinstance(out, dict) or "action" not in out:
                    raise RuntimeError(f"Unexpected server reply: {type(out)}")
                st = session.served_timing or {}
                rec = {
                    "session": idx,
                    "step": step,
                    "wall_ms": wall_ms,
                    "queued_ms": float(st.get("queued", 0.0)),
                    "infer_ms": float(st.get("infer", st.get("model", 0.0))),
                    "decode_ms": float(st.get("decode", 0.0)),
                }
                with lock:
                    records.append(rec)
                    if step == 0:
                        wave1_records.append(rec)
                step += 1
                # Wait remaining cadence interval (if call took longer than cadence, fire immediately)
                sleep_s = cadence_s - (wall_ms / 1000.0)
                if sleep_s > 0.0:
                    end_sleep = time.monotonic() + sleep_s
                    while time.monotonic() < end_sleep and not stop_event.is_set():
                        if stop_file and os.path.exists(stop_file):
                            return
                        if time.monotonic() - t_phase_start >= duration_s:
                            return
                        time.sleep(min(0.1, max(0.0, end_sleep - time.monotonic())))
        except Exception as exc:
            with lock:
                errors.append(f"session {idx}: {type(exc).__name__}: {exc}")
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass

    with ThreadPoolExecutor(max_workers=num_sessions) as pool:
        futs = [pool.submit(worker, i) for i in range(num_sessions)]
        for f in futs:
            f.result()

    elapsed_s = time.monotonic() - t_phase_start
    peak_vram = vram.stop()
    res = {
        "num_sessions": num_sessions,
        "cadence_s": cadence_s,
        "burst_start": burst_start,
        "peak_vram_mib": peak_vram,
        "errors": errors,
        "overall": summarize_records(records, elapsed_s),
    }
    if burst_start:
        res["wave1_burst"] = summarize_records(wave1_records, max((r["wall_ms"] for r in wave1_records), default=0.0) / 1000.0)
    return res


def run_determinism_check(host: str, port: int, *, bg_sessions: int = 11, probes: int = 3) -> dict[str, Any]:
    """Verify identical inputs give identical outputs for 1 session while 11 others run concurrently."""
    probe_obs = [make_flux_obs(0, step_idx=s) for s in range(probes)]

    # 1. Solo baseline
    c0, s0 = open_session(host, port)
    solo_outputs = []
    try:
        for obs in probe_obs:
            out = s0.infer(obs)
            solo_outputs.append(np.asarray(out["action"], dtype=np.float32).copy())
    finally:
        s0.close()

    # 2. Under 11 concurrent noisy sessions
    stop_bg = threading.Event()
    bg_calls = [0]
    bg_lock = threading.Lock()
    bg_errors: list[str] = []
    bg_ready = threading.Barrier(bg_sessions + 1)

    def bg_worker(idx: int) -> None:
        client = None
        sess = None
        try:
            client, sess = open_session(host, port)
            bg_ready.wait(timeout=60.0)
            step = 0
            while not stop_bg.is_set():
                obs = make_flux_obs(idx + 1, step_idx=step)
                sess.infer(obs)
                with bg_lock:
                    bg_calls[0] += 1
                step += 1
        except Exception as exc:
            with bg_lock:
                bg_errors.append(f"bg {idx}: {type(exc).__name__}: {exc}")
        finally:
            if sess is not None:
                try:
                    sess.close()
                except Exception:
                    pass

    loaded_outputs = []
    with ThreadPoolExecutor(max_workers=bg_sessions) as pool:
        futs = [pool.submit(bg_worker, i) for i in range(bg_sessions)]
        bg_ready.wait(timeout=60.0)
        # Let background sessions queue up a few calls first
        time.sleep(0.5)
        c1, s1 = open_session(host, port)
        try:
            for obs in probe_obs:
                out = s1.infer(obs)
                loaded_outputs.append(np.asarray(out["action"], dtype=np.float32).copy())
        finally:
            s1.close()
            stop_bg.set()
        for f in futs:
            f.result()

    diffs = []
    exact_matches = 0
    for i, (a, b) in enumerate(zip(solo_outputs, loaded_outputs, strict=True)):
        max_diff = float(np.max(np.abs(a - b)))
        exact = bool(np.array_equal(a, b))
        if exact:
            exact_matches += 1
        diffs.append({"probe": i, "exact_equal": exact, "max_abs_diff": max_diff})

    return {
        "probes": probes,
        "bg_sessions": bg_sessions,
        "bg_calls_completed": bg_calls[0],
        "bg_errors": bg_errors,
        "exact_matches": exact_matches,
        "all_exact": exact_matches == probes and not bg_errors,
        "per_probe": diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--mode", choices=["stepped", "burst", "determinism", "bg"], required=True)
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--cadence-s", type=float, default=6.3)
    ap.add_argument("--duration-s", type=float, default=25.0)
    ap.add_argument("--stagger-cap-s", type=float, default=None)
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    if args.mode == "stepped":
        # Step up gradually: 1 -> 4 -> 8 -> 12
        results = {}
        for n in (1, 4, 8, 12):
            if n > args.sessions:
                break
            dur = min(args.duration_s, 15.0) if n < 12 else args.duration_s
            results[f"n{n}"] = run_cadence_phase(
                args.host, args.port, num_sessions=n, cadence_s=args.cadence_s, duration_s=dur, burst_start=False
            )
            time.sleep(1.0)
        payload = {"mode": "stepped", "cadence_s": args.cadence_s, "levels": results}
    elif args.mode == "burst":
        payload = {
            "mode": "burst",
            "result": run_cadence_phase(
                args.host,
                args.port,
                num_sessions=args.sessions,
                cadence_s=args.cadence_s,
                duration_s=args.duration_s,
                burst_start=True,
            ),
        }
    elif args.mode == "determinism":
        payload = {
            "mode": "determinism",
            "result": run_determinism_check(args.host, args.port, bg_sessions=max(1, args.sessions - 1), probes=3),
        }
    else:  # bg
        payload = {
            "mode": "bg",
            "result": run_cadence_phase(
                args.host,
                args.port,
                num_sessions=args.sessions,
                cadence_s=args.cadence_s,
                duration_s=args.duration_s,
                burst_start=False,
                stagger_cap_s=args.stagger_cap_s,
                stop_file=args.stop_file,
            ),
        }

    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
