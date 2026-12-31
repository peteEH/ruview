"""Multi-node room layout persistence and weighted link-disturbance localization."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_LAYOUT: dict = {
    "room_name": "Living Room Lab",
    "wall_enabled": True,
    "wall_x": 0.24,
    "tx": {"id": 0, "label": "TX · ESP32-C3", "x": 0.10, "y": 0.50},
    "rx_nodes": [
        {"id": 1, "label": "RX1 · ESP32-S3", "x": 0.88, "y": 0.50},
        {"id": 2, "label": "RX2 · ESP32-S3", "x": 0.78, "y": 0.18},
        {"id": 3, "label": "RX3 · ESP32-C3", "x": 0.78, "y": 0.82},
    ],
}


def clamp01(val: float) -> float:
    return max(0.05, min(0.95, float(val)))


def load_layout(path: Path) -> dict:
    if not path.exists():
        return json.loads(json.dumps(DEFAULT_LAYOUT))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "tx" not in data or "rx_nodes" not in data:
            return json.loads(json.dumps(DEFAULT_LAYOUT))
        return data
    except Exception:
        return json.loads(json.dumps(DEFAULT_LAYOUT))


def save_layout(path: Path, layout: dict) -> dict:
    clean = {
        "room_name": str(layout.get("room_name", "Lab Room"))[:48],
        "wall_enabled": bool(layout.get("wall_enabled", True)),
        "wall_x": round(clamp01(layout.get("wall_x", 0.24)), 3),
        "tx": {
            "id": 0,
            "label": str(layout["tx"].get("label", "TX · ESP32-C3"))[:24],
            "x": round(clamp01(layout["tx"].get("x", 0.10)), 3),
            "y": round(clamp01(layout["tx"].get("y", 0.50)), 3),
        },
        "rx_nodes": [],
    }
    for idx, n in enumerate(layout.get("rx_nodes", [])[:6], start=1):
        clean["rx_nodes"].append(
            {
                "id": int(n.get("id", idx)),
                "label": str(n.get("label", f"RX{idx}"))[:24],
                "x": round(clamp01(n.get("x", 0.85)), 3),
                "y": round(clamp01(n.get("y", 0.50)), 3),
            }
        )
    if not clean["rx_nodes"]:
        clean["rx_nodes"] = json.loads(json.dumps(DEFAULT_LAYOUT["rx_nodes"]))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return clean


def estimate_position_from_links(
    layout: dict, link_energies: Dict[int, float]
) -> Optional[Tuple[float, float]]:
    """Estimate a rough subject (x, y) position using weighted TX->RX link midpoints.

    Higher disturbance energy pulls the estimate toward that TX->RX Fresnel midpoint.
    """
    tx = layout.get("tx", {"x": 0.10, "y": 0.50})
    rx_nodes: List[dict] = layout.get("rx_nodes", [])
    if not rx_nodes or not link_energies:
        return None

    total_w = 0.0
    wx = 0.0
    wy = 0.0
    for node in rx_nodes:
        nid = int(node["id"])
        energy = float(link_energies.get(nid, 0.0))
        if energy <= 0.05:
            continue
        # Weight slightly sharper than linear so the strongest disturbed link dominates
        weight = math.pow(energy, 1.4)
        mx = 0.35 * float(tx["x"]) + 0.65 * float(node["x"])
        my = 0.35 * float(tx["y"]) + 0.65 * float(node["y"])
        wx += mx * weight
        wy += my * weight
        total_w += weight

    if total_w <= 1e-6:
        return None
    return (round(clamp01(wx / total_w), 4), round(clamp01(wy / total_w), 4))


def _dist_point_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def zone_name_for_point(x: float, y: float) -> str:
    col = "West" if x < 0.36 else ("East" if x > 0.64 else "Center")
    row = "North" if y < 0.36 else ("South" if y > 0.64 else "Mid")
    if row == "Mid" and col == "Center":
        return "Center"
    if row == "Mid":
        return col
    if col == "Center":
        return row
    return f"{row}-{col}"


def compute_zone_heatmap(
    layout: dict,
    link_energies: Dict[int, float],
    subject_pos: Optional[Tuple[float, float]] = None,
    cols: int = 10,
    rows: int = 7,
) -> tuple[List[List[float]], str]:
    """Project TX->RX Fresnel link disturbance energies onto a 2D room grid [0..1]."""
    tx = layout.get("tx", {"x": 0.10, "y": 0.50})
    ax, ay = float(tx["x"]), float(tx["y"])
    rx_nodes: List[dict] = layout.get("rx_nodes", [])

    grid: List[List[float]] = []
    peak_val = 0.0
    peak_xy = (0.5, 0.5)

    for r in range(rows):
        cy = (r + 0.5) / rows
        row_vals: List[float] = []
        for c in range(cols):
            cx = (c + 0.5) / cols
            val = 0.0
            for node in rx_nodes:
                nid = int(node["id"])
                e = float(link_energies.get(nid, 0.0))
                if e <= 0.02:
                    continue
                bx, by = float(node["x"]), float(node["y"])
                d = _dist_point_to_segment(cx, cy, ax, ay, bx, by)
                # Gaussian Fresnel kernel around the TX->RX line of sight
                val += e * math.exp(-(d * d) / (2.0 * 0.13 * 0.13))

            if subject_pos is not None:
                sd = math.hypot(cx - subject_pos[0], cy - subject_pos[1])
                val += 0.55 * math.exp(-(sd * sd) / (2.0 * 0.15 * 0.15))

            val = max(0.0, min(1.0, val / max(1.0, len(rx_nodes) * 0.65)))
            if val > peak_val:
                peak_val = val
                peak_xy = (cx, cy)
            row_vals.append(round(val, 3))
        grid.append(row_vals)

    if peak_val < 0.12:
        return grid, "Clear"
    return grid, zone_name_for_point(peak_xy[0], peak_xy[1])

