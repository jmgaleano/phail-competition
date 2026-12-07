#!/usr/bin/env python3
"""12x concurrent inference benchmark against a Positronic policy server.

Uses Positronic's real RemotePolicy + declared client local_stack so it works
transparently for Protocol v1, v2 (PolicyServer), and v3 (ModelServer / RTC).

Enforces competition ceilings with immediate fail-fast:
  - Peak GPU VRAM <= 24,192 MiB (1g.24gb MIG slice ceiling)
  - Max per-call wall latency <= 15.0 s (1 late call aborts competition run)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import Executor as WorkerExecutor
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, ParamSpec, TypeVar

import numpy as np
from positronic import keys
from positronic.eval import InferenceCharge
from positronic.policy.base import Answer, QueueFull
from positronic.policy.executor import Executor, WaitStatus
from positronic.policy.harness import next_wake_ns, policy_frames
from positronic.policy.remote import RemotePolicy
from positronic_wire.wire import SESSION_PATH, HostPortAddress

P = ParamSpec("P")
T = TypeVar("T")


def query_vram_mib(gpu_index: int = 0) -> int | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if not out:
            return None
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


class VramMonitor:
    """Samples GPU VRAM at high frequency and triggers fail-fast if ceiling exceeded."""

    def __init__(self, max_vram_mib: int, gpu_index: int = 0, interval_s: float = 0.05) -> None:
        self.max_vram_mib = max_vram_mib
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.exceeded_event = threading.Event()
        self.peak_mib: int = 0
        self.samples: int = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="vram-monitor", daemon=True)

    def start(self) -> None:
        v = query_vram_mib(self.gpu_index)
        if v is not None:
            self.peak_mib = v
            self.samples = 1
            if v > self.max_vram_mib:
                self.exceeded_event.set()
        self._thread.start()

    def _loop(self) -> None:
        while not self.stop_event.is_set():
            v = query_vram_mib(self.gpu_index)
            if v is not None:
                with self._lock:
                    self.samples += 1
                    if v > self.peak_mib:
                        self.peak_mib = v
                if v > self.max_vram_mib:
                    self.exceeded_event.set()
            self.stop_event.wait(self.interval_s)

    def stop(self) -> int:
        self.stop_event.set()
        self._thread.join(timeout=2.0)
        with self._lock:
            return self.peak_mib


class _BarrierTimedExecutor(Executor):
    """Executor that synchronizes across concurrent workers right before each remote call
    and measures exact wall-clock round-trip latency per call."""

    def __init__(
        self,
        clock: Callable[[], int],
        *,
        max_calls: int,
        barriers: list[threading.Barrier],
        abort_event: threading.Event,
        max_latency_s: float,
    ) -> None:
        super().__init__(clock, simulated=True, charge=InferenceCharge.NONE)
        self._max_calls = max_calls
        self._barriers = barriers
        self._abort_event = abort_event
        self._max_latency_s = max_latency_s
        self.call_count = 0
        self.call_latencies_s: list[float] = []
        self.refused = False

    def _submit_on(
        self, workers: WorkerExecutor, limit: int, function: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> Answer[T]:
        if self._abort_event.is_set():
            self.refused = True
            raise QueueFull("Aborted due to fail-fast threshold violation")
        if self.call_count >= self._max_calls:
            self.refused = True
            raise QueueFull("Reached benchmark call target")

        wave_idx = self.call_count
        self.call_count += 1

        # Synchronize all concurrent sessions so wave_idx fires simultaneously
        if wave_idx < len(self._barriers):
            try:
                self._barriers[wave_idx].wait(timeout=max(30.0, self._max_latency_s * 3))
            except threading.BrokenBarrierError as exc:
                self._abort_event.set()
                raise RuntimeError(f"Barrier broken on wave {wave_idx}") from exc

        if self._abort_event.is_set():
            self.refused = True
            raise QueueFull("Aborted before submit")

        def timed_fn(*a: P.args, **kw: P.kwargs) -> T:
            t0 = time.monotonic()
            try:
                return function(*a, **kw)
            finally:
                dt = time.monotonic() - t0
                self.call_latencies_s.append(dt)
                if dt > self._max_latency_s:
                    self._abort_event.set()

        return super()._submit_on(workers, limit, timed_fn, *args, **kwargs)


# 12 distinct, realistic robot instructions spanning short (4 words) to long (>65 words)
# so Wave 1 exercises 12 simultaneous prompt cache misses, text-encoder memory/latency,
# and prompt length bucketing (including crossing an 80-token chat-template boundary).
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


def prompt_for_session(session_idx: int) -> str:
    base = DISTINCT_PROMPTS[session_idx % len(DISTINCT_PROMPTS)]
    if session_idx < len(DISTINCT_PROMPTS):
        return base
    return f"{base} (trial {session_idx + 1})"


def make_mock_obs(session_idx: int, *, include_ee_pose: bool, width: int = 640, height: int = 360) -> dict[str, Any]:
    """Build a realistic DROID/MolmoSpaces/RoboLab observation.

    Uses non-trivial RGB gradients/patterns so JPEG compression produces realistic
    payload sizes (~30-60 KB per frame) rather than trivial flat-zero frames.
    Swaps exterior cameras on odd session indices to exercise shoulder-cam invariance,
    and assigns a distinct varied-length prompt per session to stress prompt caching
    and torch.compile shape stability.
    """
    rng = np.random.default_rng(1000 + session_idx)
    x = np.linspace(0, 255, width, dtype=np.uint16)[None, :]
    y = np.linspace(0, 255, height, dtype=np.uint16)[:, None]

    def synth_frame(seed_offset: int) -> np.ndarray:
        base = np.empty((height, width, 3), dtype=np.uint8)
        base[:, :, 0] = ((x + seed_offset) % 256).astype(np.uint8)
        base[:, :, 1] = ((y + seed_offset * 3) % 256).astype(np.uint8)
        base[:, :, 2] = (((x + y) // 2 + seed_offset) % 256).astype(np.uint8)
        noise = rng.integers(0, 16, size=(height, width, 3), dtype=np.uint8)
        return np.bitwise_xor(base, noise)

    cam_a = synth_frame(17)
    cam_b = synth_frame(93)
    ext1, ext2 = (cam_a, cam_b) if session_idx % 2 == 0 else (cam_b, cam_a)

    obs: dict[str, Any] = {
        "image.wrist": synth_frame(51),
        "image.exterior": ext1,
        "image.exterior_2": ext2,
        "robot_state.q": np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.8], dtype=np.float32),
        "robot_state.dq": np.zeros(7, dtype=np.float32),
        "robot_state.status": 0,
        "grip": np.float32(0.0),
        keys.TASK: prompt_for_session(session_idx),
        keys.DESCRIPTOR: "",
    }
    if include_ee_pose:
        obs["robot_state.ee_pose"] = np.array([0.5, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return obs


@dataclass
class WorkerResult:
    session_idx: int
    session_id: str | None = None
    handshake_s: float = 0.0
    latencies_s: list[float] = field(default_factory=list)
    commands_received: int = 0
    error: str | None = None


def run_worker(
    session_idx: int,
    *,
    host: str,
    port: int,
    token: str | None,
    query: str,
    rounds: int,
    max_latency_s: float,
    open_barrier: threading.Barrier,
    wave_barriers: list[threading.Barrier],
    abort_event: threading.Event,
) -> WorkerResult:
    res = WorkerResult(session_idx=session_idx)
    headers = {"Authorization": f"Bearer {token}"} if token else None
    policy = RemotePolicy(
        "websocket",
        HostPortAddress(host, port, SESSION_PATH, query),
        headers=headers,
        open_timeout=30.0,
        connect_deadline=60.0,
        infer_timeout=max_latency_s + 2.0,
    )
    now = [0]
    runtime = _BarrierTimedExecutor(
        lambda: now[0],
        max_calls=rounds,
        barriers=wave_barriers,
        abort_event=abort_event,
        max_latency_s=max_latency_s,
    )
    run = None
    try:
        t_open = time.monotonic()
        run = runtime.start(policy)
        res.handshake_s = time.monotonic() - t_open
        snap = runtime.metadata_snapshot()
        res.session_id = snap.get("session_id")
        declared_frames = policy_frames(policy, runtime)
        include_ee_pose = "robot_state.ee_pose" in declared_frames

        # Wait until all 12 sessions are open before firing Wave 1
        open_barrier.wait(timeout=60.0)

        obs = make_mock_obs(session_idx, include_ee_pose=include_ee_pose)
        max_steps = 2000
        step_count = 0
        while step_count < max_steps and not abort_event.is_set():
            step_count += 1
            runtime.start_tick(now[0])
            try:
                step = run.send(obs)
            except QueueFull:
                if runtime.refused:
                    break
                raise
            except StopIteration:
                break

            if step is None:
                break
            if step.commands:
                res.commands_received += 1

            # Wait for any in-flight remote call to finish before advancing virtual time
            if runtime.call_count > len(runtime.call_latencies_s):
                wait_start = time.monotonic()
                while True:
                    if abort_event.is_set():
                        break
                    if time.monotonic() - wait_start > max_latency_s:
                        abort_event.set()
                        res.error = f"Inference call timed out (> {max_latency_s:.1f}s)"
                        break
                    wait_res = runtime.wait(0.05)
                    if wait_res.status is not WaitStatus.TIMED_OUT:
                        break
                if res.error:
                    break
                # Re-step at same timestamp so the completed chunk is consumed and commands validated
                continue

            if len(runtime.call_latencies_s) >= rounds and res.commands_received >= rounds:
                break

            if step.resume_at_ns is None:
                now[0] += 100_000_000  # +100ms fallback
            else:
                now[0] = next_wake_ns(now[0], step.resume_at_ns)

        res.latencies_s = list(runtime.call_latencies_s)
        if not res.error and len(res.latencies_s) < rounds and not abort_event.is_set():
            res.error = f"Completed only {len(res.latencies_s)}/{rounds} inference calls"
        if not res.error and res.commands_received == 0:
            res.error = "Received zero valid robot commands"
    except Exception as exc:
        abort_event.set()
        for b in [open_barrier, *wave_barriers]:
            try:
                b.abort()
            except Exception:
                pass
        res.error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            runtime.close()
        except Exception:
            pass
        if run is not None:
            try:
                run.close()
            except Exception:
                pass
    return res


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    arr = np.sort(np.asarray(values, dtype=np.float64))
    idx = (len(arr) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(arr[lo])
    return float(arr[lo] + (arr[hi] - arr[lo]) * (idx - lo))


def main() -> int:
    parser = argparse.ArgumentParser(description="12x concurrent Positronic policy server benchmark")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--token", default="test")
    parser.add_argument("--query", default="")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--max-vram-mib", type=int, default=24192)
    parser.add_argument("--max-latency-s", type=float, default=15.0)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    vram_mon = VramMonitor(args.max_vram_mib, gpu_index=args.gpu_index)
    vram_mon.start()

    abort_event = threading.Event()
    open_barrier = threading.Barrier(args.concurrency)
    wave_barriers = [threading.Barrier(args.concurrency) for _ in range(args.rounds)]

    # Fail-fast bridge from VRAM monitor to abort_event
    def vram_watchdog() -> None:
        while not vram_mon.stop_event.is_set():
            if vram_mon.exceeded_event.is_set():
                abort_event.set()
                for b in [open_barrier, *wave_barriers]:
                    try:
                        b.abort()
                    except Exception:
                        pass
                return
            time.sleep(0.05)

    wd = threading.Thread(target=vram_watchdog, daemon=True)
    wd.start()

    t_total = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [
            pool.submit(
                run_worker,
                i,
                host=args.host,
                port=args.port,
                token=args.token,
                query=args.query,
                rounds=args.rounds,
                max_latency_s=args.max_latency_s,
                open_barrier=open_barrier,
                wave_barriers=wave_barriers,
                abort_event=abort_event,
            )
            for i in range(args.concurrency)
        ]
        results = [f.result() for f in futs]

    wall_s = time.monotonic() - t_total
    peak_vram_mib = vram_mon.stop()

    all_latencies = [lat for r in results for lat in r.latencies_s]
    errors = [f"session {r.session_idx}: {r.error}" for r in results if r.error]
    wave_stats: list[dict[str, float | int]] = []
    for w in range(args.rounds):
        wl = [r.latencies_s[w] for r in results if len(r.latencies_s) > w]
        if wl:
            wave_stats.append(
                {
                    "wave": w + 1,
                    "count": len(wl),
                    "p50_s": round(percentile(wl, 50), 4),
                    "p95_s": round(percentile(wl, 95), 4),
                    "p99_s": round(percentile(wl, 99), 4),
                    "max_s": round(max(wl), 4),
                }
            )

    max_lat_s = max(all_latencies) if all_latencies else float("inf")
    vram_ok = peak_vram_mib <= args.max_vram_mib
    latency_ok = bool(all_latencies) and max_lat_s <= args.max_latency_s
    passed = (not errors) and vram_ok and latency_ok

    summary = {
        "passed": passed,
        "concurrency": args.concurrency,
        "rounds": args.rounds,
        "distinct_prompts": len({prompt_for_session(i) for i in range(args.concurrency)}),
        "prompt_word_counts": [len(prompt_for_session(i).split()) for i in range(args.concurrency)],
        "total_calls": len(all_latencies),
        "expected_calls": args.concurrency * args.rounds,
        "wall_time_s": round(wall_s, 3),
        "peak_vram_mib": peak_vram_mib,
        "max_vram_mib_limit": args.max_vram_mib,
        "vram_ok": vram_ok,
        "latency_s": {
            "min": round(min(all_latencies), 4) if all_latencies else None,
            "p50": round(percentile(all_latencies, 50), 4) if all_latencies else None,
            "p95": round(percentile(all_latencies, 95), 4) if all_latencies else None,
            "p99": round(percentile(all_latencies, 99), 4) if all_latencies else None,
            "max": round(max_lat_s, 4) if all_latencies else None,
        },
        "max_latency_s_limit": args.max_latency_s,
        "latency_ok": latency_ok,
        "waves": wave_stats,
        "errors": errors,
    }

    print("=== 12x Concurrency Benchmark Summary ===")
    print(f"Sessions:     {args.concurrency} concurrent x {args.rounds} wave(s) = {len(all_latencies)}/{args.concurrency * args.rounds} calls in {wall_s:.2f}s")
    print(f"Peak VRAM:    {peak_vram_mib} MiB / {args.max_vram_mib} MiB ({'PASS' if vram_ok else 'FAIL'})")
    if all_latencies:
        print(
            f"Latency (s):  min={summary['latency_s']['min']:.3f}  "
            f"p50={summary['latency_s']['p50']:.3f}  "
            f"p95={summary['latency_s']['p95']:.3f}  "
            f"p99={summary['latency_s']['p99']:.3f}  "
            f"max={summary['latency_s']['max']:.3f} / {args.max_latency_s:.1f}s ({'PASS' if latency_ok else 'FAIL'})"
        )
    for ws in wave_stats:
        print(
            f"  Wave {ws['wave']} (n={ws['count']}): "
            f"p50={ws['p50_s']:.3f}s  p95={ws['p95_s']:.3f}s  p99={ws['p99_s']:.3f}s  max={ws['max_s']:.3f}s"
        )
    if errors:
        print("Errors:")
        for e in errors:
            print(f"  - {e}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
