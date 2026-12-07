"""Measure how often the robot arm waits for the policy server across MolmoSpaces episodes.

Uses recorded `robot_state.q` (every sim step, ~66 ms) and `robot_command.joints` timestamps
on `harness.world` and `harness.step` to separate:
  - Initial startup wait before first command
  - Mid-episode wait/stall events (gaps where sim advances > 1 step without a new command)
  - Total waiting steps and % of episode time spent waiting for the model
"""

from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
from positronic.dataset.local_dataset import LocalDataset


def analyze_dir(ep_dir: pathlib.Path) -> dict:
    ds = LocalDataset(ep_dir)
    total_sim_steps = 0
    total_cmd_steps = 0
    startup_wait_steps_list = []
    mid_wait_steps_list = []
    mid_stall_events_list = []
    max_stall_gap_ms_list = []
    wait_frac_list = []
    mid_wait_frac_list = []

    for ep in ds:
        q_sig = ep.signals["robot_state.q"]
        cmd_sig = ep.signals["robot_command.joints"]
        n_sim = len(q_sig)
        n_cmd = len(cmd_sig)
        total_sim_steps += n_sim
        total_cmd_steps += n_cmd
        if n_sim == 0:
            continue

        # Read harness.step and harness.world timestamps
        sim_times = [q_sig[i][1] for i in range(n_sim)]
        cmd_times = [cmd_sig[i][1] for i in range(n_cmd)]
        sim_steps = [int(t["harness.step"]) for t in sim_times]
        sim_world_ns = [int(t["harness.world"]) for t in sim_times]
        cmd_steps = [int(t["harness.step"]) for t in cmd_times]
        cmd_world_ns = [int(t["harness.world"]) for t in cmd_times]

        if not cmd_steps:
            startup_wait_steps_list.append(n_sim)
            mid_wait_steps_list.append(0)
            mid_stall_events_list.append(0)
            max_stall_gap_ms_list.append(0.0)
            wait_frac_list.append(1.0)
            mid_wait_frac_list.append(0.0)
            continue

        # Steps before first command arrived
        first_cmd_step = cmd_steps[0]
        startup_waits = sum(1 for s in sim_steps if s < first_cmd_step)

        # Mid-episode: sim steps between first_cmd_step and last sim step where no command was emitted
        cmd_step_set = set(cmd_steps)
        mid_waits = sum(1 for s in sim_steps if s >= first_cmd_step and s not in cmd_step_set)

        # Count discrete stall gaps (d_world > 1.5 * nominal 66ms = 99ms, or d_step > 1)
        stall_events = 0
        max_gap_ms = 0.0
        for i in range(1, len(cmd_world_ns)):
            dt_ms = (cmd_world_ns[i] - cmd_world_ns[i - 1]) / 1e6
            if dt_ms > max_gap_ms:
                max_gap_ms = dt_ms
            if dt_ms > 100.0:  # > 1.5x 66ms sim step => missed >=1 step waiting
                stall_events += 1

        # Also check trailing stall after last command if episode kept running
        if sim_world_ns[-1] - cmd_world_ns[-1] > 100_000_000:
            stall_events += 1
            tail_ms = (sim_world_ns[-1] - cmd_world_ns[-1]) / 1e6
            max_gap_ms = max(max_gap_ms, tail_ms)

        startup_wait_steps_list.append(startup_waits)
        mid_wait_steps_list.append(mid_waits)
        mid_stall_events_list.append(stall_events)
        max_stall_gap_ms_list.append(max_gap_ms)
        wait_frac_list.append((startup_waits + mid_waits) / n_sim)
        mid_wait_frac_list.append(mid_waits / n_sim)

    return {
        "episodes": len(ds),
        "total_sim_steps": total_sim_steps,
        "total_cmd_steps": total_cmd_steps,
        "mean_startup_wait_steps": round(float(np.mean(startup_wait_steps_list)), 2),
        "mean_startup_wait_ms": round(float(np.mean(startup_wait_steps_list)) * 66.0, 1),
        "mean_mid_wait_steps": round(float(np.mean(mid_wait_steps_list)), 2),
        "mean_mid_stall_events_per_ep": round(float(np.mean(mid_stall_events_list)), 2),
        "max_stall_gap_ms_p50": round(float(np.median(max_stall_gap_ms_list)), 1),
        "max_stall_gap_ms_max": round(float(np.max(max_stall_gap_ms_list)), 1),
        "total_wait_pct": round(100.0 * float(np.mean(wait_frac_list)), 2),
        "mid_episode_wait_pct": round(100.0 * float(np.mean(mid_wait_frac_list)), 2),
    }


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1])
    print(json.dumps(analyze_dir(target), indent=2))
