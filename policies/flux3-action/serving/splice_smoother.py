"""Per-session chunk-splice smoother, conservative Franka FR3 joint limiter, and gripper splice guard.

With Positronic `request_timing={'reference': 'before_end'}` + `merge={'start': 'after_previous'}`,
every new chunk `k` is appended directly 1 tick after `prev_chunk[-1]`. Anchoring `(q_anchor, v_anchor)`
to `prev_chunk[-1]` and `prev_chunk[-1] - prev_chunk[-2]` guarantees C1 continuity at every chunk
boundary and strictly enforces conservative Franka Research 3 (FR3) velocity and acceleration limits
on every single tick of the entire episode:

Official FR3 FCI limits:
  - Velocity (rad/s):       [2.618, 2.618, 2.618, 2.618, 5.250, 4.169, 5.250]
  - Acceleration (rad/s^2): [15.0,  7.5,  10.0,  12.5,  15.0,  20.0,  20.0]

Conservative serving limits (~65-70% of FR3 FCI ceiling, using dt_min=0.066s for safety):
  - Velocity (rad/s):       [1.80,  1.80,  1.80,  1.80,  3.00,  2.80,  3.00]
  - Acceleration (rad/s^2): [10.0,  5.5,   7.5,   9.0,  11.0,  14.0,  14.0]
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
        # Use slightly tighter dt_safe (0.066 s vs 0.06667 s) so 66.0 ms sim ticks never overshoot limits.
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
    ) -> np.ndarray:
        """Blend a newly predicted (N, 8) chunk seamlessly from prev_chunk[-1] and enforce FR3 limits."""
        del skip_ticks  # Unused under exact after_previous chaining
        chunk = np.asarray(raw_chunk, dtype=np.float64).copy()
        n_steps, dim = chunk.shape
        if n_steps == 0 or dim != 8:
            return raw_chunk

        q_obs64 = np.asarray(q_obs, dtype=np.float64).reshape(7)
        q_target = chunk[:, :7].copy()

        if self._prev_chunk is None:
            q_anchor = q_obs64.copy()
            v_anchor = np.zeros(7, dtype=np.float64)
            prev_grip_at_splice = float(grip_obs)
        else:
            prev_q = self._prev_chunk[:, :7]
            q_anchor = prev_q[-1].copy()
            v_anchor = (prev_q[-1] - prev_q[-2]) / self.dt if len(prev_q) >= 2 else np.zeros(7, dtype=np.float64)
            v_anchor = np.clip(v_anchor, -self.max_vel, self.max_vel)
            prev_grip_at_splice = float(self._prev_chunk[-1, 7])

            # Cosine blend over `blend_steps` from prev_chunk[-1] into the new chunk
            k_blend = min(self.blend_steps, n_steps)
            for i in range(k_blend):
                alpha = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / (k_blend + 1)))
                q_target[i] = (1.0 - alpha) * q_anchor + alpha * q_target[i]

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

        # Gripper channel stays unclamped, but guard against <2-step open dips at the splice
        g_out = chunk[:, 7].copy()
        thr = self.gripper_threshold
        confirm = self.gripper_open_confirm_steps
        was_closed = (float(grip_obs) >= thr) or (prev_grip_at_splice >= thr)
        if was_closed:
            hold_val = max(float(grip_obs), prev_grip_at_splice, thr + 0.05)
            guard_end = min(n_steps, max(self.blend_steps + 2, confirm + 2))
            for i in range(guard_end):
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
