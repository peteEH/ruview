"""Multi-target pure-RF hotspot separation and persistent nearest-neighbor track IDs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

from .room_layout import zone_name_for_point


@dataclass
class TrackedTarget:
    track_id: int
    x: float
    y: float
    energy: float
    last_ts: float

    def to_dict(self) -> dict:
        return {
            "id": f"T{self.track_id}",
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "energy": round(self.energy, 3),
            "zone": zone_name_for_point(self.x, self.y),
        }


def find_heatmap_peaks(
    heatmap: List[List[float]],
    min_energy: float = 0.28,
    max_peaks: int = 3,
) -> List[tuple[float, float, float]]:
    """Detect distinct local maxima in a 2D RF Fresnel zone heatmap using 8-neighbor NMS."""
    if not heatmap or not heatmap[0]:
        return []
    rows = len(heatmap)
    cols = len(heatmap[0])
    candidates: List[tuple[float, float, float]] = []

    for r in range(rows):
        for c in range(cols):
            val = float(heatmap[r][c])
            if val < min_energy:
                continue
            is_peak = True
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if float(heatmap[nr][nc]) > val:
                            is_peak = False
                            break
                if not is_peak:
                    break
            if is_peak:
                x = (c + 0.5) / cols
                y = (r + 0.5) / rows
                candidates.append((x, y, val))

    # Suppress peaks that are too close together (< 0.22 normalized distance)
    candidates.sort(key=lambda p: -p[2])
    kept: List[tuple[float, float, float]] = []
    for px, py, pe in candidates:
        if all(math.hypot(px - kx, py - ky) >= 0.22 for kx, ky, _ in kept):
            kept.append((px, py, pe))
        if len(kept) >= max_peaks:
            break
    return kept


class MultiTargetTracker:
    """Associates RF heatmap peaks across frames into persistent track IDs (T1, T2, ...)."""

    def __init__(self, match_radius: float = 0.26, ttl_s: float = 2.0) -> None:
        self.match_radius = match_radius
        self.ttl_s = ttl_s
        self._next_id = 1
        self._tracks: List[TrackedTarget] = []

    def update(
        self,
        heatmap: Optional[List[List[float]]],
        present: bool,
        ts: float,
        primary_pos: Optional[tuple[float, float]] = None,
    ) -> List[dict]:
        # Prune expired tracks
        self._tracks = [t for t in self._tracks if (ts - t.last_ts) <= self.ttl_s]
        if not present or not heatmap:
            self._tracks.clear()
            return []

        peaks = find_heatmap_peaks(heatmap)
        if not peaks and primary_pos is not None:
            peaks = [(primary_pos[0], primary_pos[1], 0.65)]

        used_tracks = set()
        for px, py, pe in peaks:
            best_idx = -1
            best_dist = self.match_radius
            for i, tr in enumerate(self._tracks):
                if i in used_tracks:
                    continue
                d = math.hypot(px - tr.x, py - tr.y)
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            if best_idx >= 0:
                tr = self._tracks[best_idx]
                tr.x = 0.65 * tr.x + 0.35 * px
                tr.y = 0.65 * tr.y + 0.35 * py
                tr.energy = 0.7 * tr.energy + 0.3 * pe
                tr.last_ts = ts
                used_tracks.add(best_idx)
            else:
                self._tracks.append(
                    TrackedTarget(
                        track_id=self._next_id,
                        x=px,
                        y=py,
                        energy=pe,
                        last_ts=ts,
                    )
                )
                self._next_id += 1
                used_tracks.add(len(self._tracks) - 1)

        return [t.to_dict() for t in sorted(self._tracks, key=lambda x: x.track_id)]
