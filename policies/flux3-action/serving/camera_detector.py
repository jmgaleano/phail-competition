"""Hardened multi-frame visual detector for left vs. right shoulder camera order.

Cloud and MolmoSpaces evaluations randomize `exterior_sides` (50/50 coin flip
between ['left', 'right'] and ['right', 'left']), whereas FLUX 3 Action DROID
expects canonical [wrist, left_shoulder, right_shoulder] order.

Core geometric cue (`_robot_column_stats`):
  Applies per-frame Gray-World white-balance normalization (invariant to warm
  tungsten / cool fluorescent lighting) and measures low-saturation (neutral)
  edge density in the RIGHT outer third vs LEFT outer third. In canonical
  DROID / Franka FR3 / PhAIL geometry (even on bright white tables, dark desks,
  or cluttered backgrounds), the Franka arm column, black base, and cable chain
  sit on the RIGHT outer third of the left-shoulder view (+score) and LEFT
  outer third of the right-shoulder view (-score).

Bounded multi-frame voting & safe fallback (`ShoulderCameraVoter`):
  - Samples at most `max_votes = 4` initial calls (~6-8 s), weighted by outer
    edge mass so frames with the arm clearly visible dominate.
  - Hard-locks after `max_votes` calls (NEVER flips camera order mid-episode).
  - If confidence stays below `min_margin = 0.15` at lock, falls back safely to
    canonical stream-name order (`swapped = False`) since stream names are
    guaranteed unchanged in finals, and flags `fallback_triggered = True`.
  - Immediate no-op when ext1 and ext2 are identical (2-cam `droid` mode).
"""

from __future__ import annotations

import numpy as np

DEFAULT_MAX_VOTES = 4
DEFAULT_MIN_MARGIN = 0.15


def _robot_column_stats(img: np.ndarray) -> tuple[float, float]:
    """Return (column_score in [-1, 1], outer_edge_mass) for a (H, W, 3) uint8 RGB frame."""
    sub = img[::2, ::2, :].astype(np.float32) * (1.0 / 255.0)
    cmax = sub.max(axis=2)
    cmin = sub.min(axis=2)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    gray = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = gx + gy
    edge = grad * (sat < 0.22) * (grad > 0.03)
    q = max(1, edge.shape[1] // 3)
    r_score = float(edge[:, -q:].mean())
    l_score = float(edge[:, :q].mean())
    mass = r_score + l_score
    if mass < 1e-6:
        return 0.0, 0.0
    return (r_score - l_score) / mass, mass


def _is_identical_pair(ext1: np.ndarray, ext2: np.ndarray) -> bool:
    if ext1.shape != ext2.shape or ext1.ndim != 3 or ext1.shape[2] != 3:
        return True
    if np.array_equal(ext1, ext2):
        return True
    mad = float(np.abs(ext1[::8, ::8, :].astype(np.int16) - ext2[::8, ::8, :].astype(np.int16)).mean())
    return mad < 2.0


def detect_shoulders_swapped(ext1: np.ndarray, ext2: np.ndarray) -> tuple[bool, float]:
    """Single-frame helper returning (should_swap, margin)."""
    if _is_identical_pair(ext1, ext2):
        return False, 0.0
    s1, _ = _robot_column_stats(ext1)
    s2, _ = _robot_column_stats(ext2)
    margin = s1 - s2
    return (margin < 0.0), margin


class ShoulderCameraVoter:
    """Bounded per-session multi-frame voter with safe canonical fallback (zero cross-session state)."""

    def __init__(
        self,
        *,
        max_votes: int = DEFAULT_MAX_VOTES,
        min_margin: float = DEFAULT_MIN_MARGIN,
        visibility_recheck_ratio: float = 1.5,
        bounded_fallback: bool = False,
    ) -> None:
        self.max_votes = max(1, int(max_votes))
        self.min_margin = float(min_margin)
        self.visibility_recheck_ratio = float(visibility_recheck_ratio)
        self.bounded_fallback = bool(bounded_fallback)
        self._locked: bool = False
        self._is_duplicate_2cam: bool = False
        self._swapped: bool = False
        self._votes: int = 0
        self._weighted_margin_sum: float = 0.0
        self._weight_sum: float = 0.0
        self._max_mass: float = 0.0
        self.low_confidence_flagged: bool = False
        self.fallback_triggered: bool = False

    @property
    def locked(self) -> bool:
        return self._locked

    @property
    def swapped(self) -> bool:
        return self._swapped

    @property
    def avg_margin(self) -> float:
        return self._weighted_margin_sum / self._weight_sum if self._weight_sum > 1e-9 else 0.0

    def observe(self, ext1: np.ndarray, ext2: np.ndarray) -> tuple[bool, float, bool]:
        """Update bounded vote window; return (should_swap, avg_margin, is_low_conf).

        Hard-locks at `max_votes` calls so camera order can NEVER flip mid-episode.
        If |avg_margin| < `min_margin`, falls back to canonical stream-name order (swapped=False).
        """
        if self._is_duplicate_2cam:
            return False, 0.0, False

        if self._votes == 0 and _is_identical_pair(ext1, ext2):
            self._is_duplicate_2cam = True
            self._locked = True
            self._swapped = False
            return False, 0.0, False

        if self._locked:
            return self._swapped, self.avg_margin, self.low_confidence_flagged

        s1, m1 = _robot_column_stats(ext1)
        s2, m2 = _robot_column_stats(ext2)
        margin = s1 - s2
        mass = max(m1 + m2, 1e-5)

        if self._max_mass > 0.0 and mass > self._max_mass * self.visibility_recheck_ratio:
            self._weighted_margin_sum *= 0.5
            self._weight_sum *= 0.5
        if mass > self._max_mass:
            self._max_mass = mass

        self._votes += 1
        self._weighted_margin_sum += margin * mass
        self._weight_sum += mass
        avg_m = self.avg_margin

        is_low_conf = abs(avg_m) < self.min_margin
        if self.bounded_fallback:
            if is_low_conf:
                self._swapped = False
                self.low_confidence_flagged = True
            else:
                self._swapped = avg_m < 0.0
            if self._votes >= self.max_votes:
                self._locked = True
                if is_low_conf:
                    self._swapped = False
                    self.fallback_triggered = True
        else:
            # rc3a behavior: keep sampling if low confidence, lock once confident after max_votes
            self._swapped = avg_m < 0.0
            if self._votes >= self.max_votes:
                if not is_low_conf:
                    self._locked = True
                else:
                    self.low_confidence_flagged = True
        return self._swapped, avg_m, is_low_conf
