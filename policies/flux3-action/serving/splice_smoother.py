"""Per-session chunk-splice smoother, conservative Franka FR3 joint limiter, and gripper splice guard.

rc4 design (merge='observation', zero after_previous delay):
  Uses the client's exact executing trajectory prefix (`remaining_actions` starting at `t_obs`,
  provided by Positronic `trajectory_player(plan_key=keys.PLAN)`) and client-measured
  `call_timings` (`skip_ticks`) so there is ZERO `argmin` impedance-lag error:
  1. Across ticks `0 .. skip_ticks` (the exact window executed while inference is in flight),
     tracks the exact remaining client waypoints `rem_q[i]` (with linear velocity continuation
     if `rem_q` ends early).
  2. Starting at `skip_ticks`, cosine-blends smoothly into the newly predicted chunk over
     `blend_steps` (default 5) ticks.
  3. Enforces conservative Franka Research 3 (FR3) per-tick joint velocity and acceleration
     limits across all 32 ticks using `dt_safe = 0.066 s`:
       Official FR3 FCI limits:
         - Velocity (rad/s):       [2.618, 2.618, 2.618, 2.618, 5.250, 4.169, 5.250]
         - Acceleration (rad/s^2): [15.0,  7.5,  10.0,  12.5,  15.0,  20.0,  20.0]
       Conservative serving limits (~65-70% of FR3 FCI ceiling):
         - Velocity (rad/s):       [1.80,  1.80,  1.80,  1.80,  3.00,  2.80,  3.00]
         - Acceleration (rad/s^2): [10.0,  5.5,   7.5,   9.0,  11.0,  14.0,  14.0]
  4. Gripper channel stays unclamped, guarded against <2-step spurious open dips at splices.
"""

from __future__ import annotations

import math
import numpy as np

FR3_MAX_VEL = np.array([1.80, 1.80, 1.80, 1.80, 3.00, 2.80, 3.00], dtype=np.float64)
FR3_MAX_ACC = np.array([10.0, 5.5, 7.5, 9.0, 11.0, 14.0, 14.0], dtype=np.float64)


class SpliceSmoother:
    """Stateful per-session trajectory smoother & FR3 rate limiter (zero cross-session state)."""

    def __init__(
        self,
        *,
        fps: float = 15.0,
        blend_steps: int = 5,
        gripper_open_confirm_steps: int = 2,
        gripper_threshold: float = 0.5,
        max_vel: np.ndarray = FR3_MAX_VEL,
        max_acc: np.ndarray = FR3_MAX_ACC,
    ) -> None:
        self.fps = float(fps)
        self.dt = min(1.0 / self.fps, 0.066)
        self.blend_steps = max(0, int(blend_steps))
        self.gripper_open_confirm_steps = max(1, int(gripper_open_confirm_steps))
        self.gripper_threshold = float(gripper_threshold)
        self.max_vel = np.asarray(max_vel, dtype=np.float64)
        self.max_acc = np.asarray(max_acc, dtype=np.float64)
        self._prev_chunk: np.ndarray | None = None

    def process(
        self,
        raw_chunk: np.ndarray,
        q_obs: np.ndarray,
        grip_obs: float,
        *,
        skip_ticks: int = 0,
        remaining_actions: np.ndarray | None = None,
    ) -> np.ndarray:
        """Blend a newly predicted (N, 8) chunk seamlessly at `skip_ticks` and enforce FR3 limits."""
        chunk = np.asarray(raw_chunk, dtype=np.float64).copy()
        n_steps, dim = chunk.shape
        if n_steps == 0 or dim != 8:
            return raw_chunk

        q_obs64 = np.asarray(q_obs, dtype=np.float64).reshape(7)
        q_target = chunk[:, :7].copy()
        skip = max(0, min(int(skip_ticks), max(0, n_steps - self.blend_steps - 2)))

        # Prefer exact client-provided executing prefix (`remaining_actions` starting at t_obs)
        rem = None
        if remaining_actions is not None and len(remaining_actions) >= 1:
            rem = np.asarray(remaining_actions, dtype=np.float64)
            if rem.ndim != 2 or rem.shape[1] != 8:
                rem = None

        if rem is not None:
            # rem[0] is the exact command at/around t_obs; rem[i] is the exact executing command at t_obs + i*dt!
            rem_q = rem[:, :7]
            q_anchor = rem_q[0].copy()
            v_anchor = (rem_q[1] - rem_q[0]) / self.dt if len(rem_q) >= 2 else np.zeros(7, dtype=np.float64)
            v_anchor = np.clip(v_anchor, -self.max_vel, self.max_vel)

            def _rem_at(idx: int) -> np.ndarray:
                if idx < len(rem_q):
                    return rem_q[idx]
                return rem_q[-1]

            # Hold exact executing trajectory across ticks 0..skip.
            # If skip >= len(rem_q), the old chunk already ran out while inference was in flight,
            # so the robot is sitting at rem_q[-1] (v=0) during the starvation gap; hold rem_q[-1]
            # up to `skip` and ramp from v=0 starting AT `skip` so merge='observation' never skips
            # ramp ticks and observed finite-difference accel stays <= FR3_MAX_ACC on actual client dt.
            splice_start = skip
            for i in range(splice_start):
                q_target[i] = _rem_at(i + 1)

            k_blend = min(self.blend_steps, n_steps - splice_start)
            for j in range(k_blend):
                i = splice_start + j
                alpha = 0.5 * (1.0 - math.cos(math.pi * (j + 1) / (k_blend + 1)))
                q_target[i] = (1.0 - alpha) * _rem_at(i + 1) + alpha * q_target[i]

            prev_grip_at_splice = float(rem[min(splice_start, len(rem) - 1), 7])
        elif self._prev_chunk is not None:
            # Fallback when direct WebSocket client does not send plan prefix (e.g. load_test / replay)
            prev_q = self._prev_chunk[:, :7]
            dists = np.linalg.norm(prev_q - q_obs64[None, :], axis=1)
            idx_obs = int(np.argmin(dists))
            q_anchor = prev_q[idx_obs].copy()
            v_anchor = (prev_q[idx_obs] - prev_q[idx_obs - 1]) / self.dt if idx_obs > 0 else np.zeros(7, dtype=np.float64)
            v_anchor = np.clip(v_anchor, -self.max_vel, self.max_vel)
            splice_start = min(skip, max(0, len(prev_q) - 1 - idx_obs))
            for i in range(splice_start):
                q_target[i] = prev_q[min(idx_obs + i + 1, len(prev_q) - 1)]
            k_blend = min(self.blend_steps, n_steps - splice_start)
            for j in range(k_blend):
                i = splice_start + j
                alpha = 0.5 * (1.0 - math.cos(math.pi * (j + 1) / (k_blend + 1)))
                prev_ref = prev_q[min(idx_obs + i + 1, len(prev_q) - 1)]
                q_target[i] = (1.0 - alpha) * prev_ref + alpha * q_target[i]
            prev_grip_at_splice = float(self._prev_chunk[min(idx_obs + splice_start, len(prev_q) - 1), 7])
        else:
            q_anchor = q_obs64.copy()
            v_anchor = np.zeros(7, dtype=np.float64)
            prev_grip_at_splice = float(grip_obs)
            splice_start = 0

        # Enforce conservative FR3 per-tick joint velocity and acceleration limits across all ticks
        dt = self.dt
        max_dv = self.max_acc * dt
        q_out = np.empty_like(q_target)
        q_curr = q_anchor.copy()
        v_curr = v_anchor.copy()
        for i in range(n_steps):
            v_des = (q_target[i] - q_curr) / dt
            v_cmd = np.clip(v_des, v_curr - max_dv, v_curr + max_dv)
            v_cmd = np.clip(v_cmd, -self.max_vel, self.max_vel)
            q_curr = q_curr + v_cmd * dt
            v_curr = v_cmd
            q_out[i] = q_curr

        # Gripper channel stays unclamped, but guard against <2-step open dips around the splice
        g_out = chunk[:, 7].copy()
        thr = self.gripper_threshold
        confirm = self.gripper_open_confirm_steps
        was_closed = (float(grip_obs) >= thr) or (prev_grip_at_splice >= thr)
        if was_closed:
            hold_val = max(float(grip_obs), prev_grip_at_splice, thr + 0.05)
            guard_end = min(n_steps, splice_start + max(self.blend_steps + 2, confirm + 2))
            for i in range(splice_start, guard_end):
                if g_out[i] < thr:
                    end_j = min(n_steps, i + confirm)
                    clearly_open = (end_j - i >= confirm) and bool(np.all(g_out[i:end_j] < thr))
                    if clearly_open:
                        break
                    g_out[i] = hold_val

        out = np.empty((n_steps, 8), dtype=np.float32)
        out[:, :7] = q_out.astype(np.float32)
        out[:, 7] = g_out.astype(np.float32)
        self._prev_chunk = out.astype(np.float64).copy()
        return out
