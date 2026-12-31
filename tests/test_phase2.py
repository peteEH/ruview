"""Unit tests for Phase 2: multi-node localization, event timeline/fall alerts, and layout persistence."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from ruview.room_layout import (
    DEFAULT_LAYOUT,
    estimate_position_from_links,
    load_layout,
    save_layout,
)
from ruview.signal_processing import CSIPipeline
from ruview.simulator import CSISimulator


def test_weighted_link_localization_pulls_toward_strongest_node():
    # Node 2 is at y=0.18 (top); Node 3 is at y=0.82 (bottom)
    pos_top = estimate_position_from_links(DEFAULT_LAYOUT, {1: 0.1, 2: 0.95, 3: 0.05})
    pos_bot = estimate_position_from_links(DEFAULT_LAYOUT, {1: 0.1, 2: 0.05, 3: 0.95})
    assert pos_top is not None and pos_bot is not None
    assert pos_top[1] < pos_bot[1]
    assert pos_top[1] < 0.45
    assert pos_bot[1] > 0.55


def test_layout_save_and_load_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "room_layout.json"
        custom = {
            "room_name": "Office",
            "wall_enabled": False,
            "wall_x": 0.30,
            "tx": {"id": 0, "label": "TX", "x": 0.12, "y": 0.50},
            "rx_nodes": [
                {"id": 1, "label": "RX1", "x": 0.85, "y": 0.40},
                {"id": 2, "label": "RX2", "x": 0.80, "y": 0.80},
            ],
        }
        saved = save_layout(path, custom)
        loaded = load_layout(path)
        assert loaded["room_name"] == "Office"
        assert loaded["wall_enabled"] is False
        assert len(loaded["rx_nodes"]) == 2
        assert saved == loaded


def test_event_timeline_and_fall_alert():
    sim = CSISimulator(num_subcarriers=56, seed=99)
    pipe = CSIPipeline(presence_threshold=0.30)

    t = 50.0
    sim.set_scenario("empty")
    pipe.start_calibration(30)
    for _ in range(35):
        t += 0.05
        pipe.process_frame(sim.next_frame(node_id=1, ts_override=t), hint_pose="empty", layout=DEFAULT_LAYOUT)

    # Walk with 3 nodes so fused_pos activates
    sim.set_scenario("walking")
    walk_out = None
    for _ in range(24):
        t += 0.05
        for nid, g in ((1, 0.8), (2, 1.1), (3, 0.4)):
            walk_out = pipe.process_frame(
                sim.next_frame(node_id=nid, ts_override=t, node_gain=g),
                hint_pose="walking",
                layout=DEFAULT_LAYOUT,
            )
    assert walk_out is not None
    assert walk_out["present"] is True
    assert walk_out["fused_pos"] is not None
    assert walk_out["alert"] is None

    # Transition to lying down -> triggers possible fall alert + event
    sim.set_scenario("lying")
    lying_out = None
    for _ in range(10):
        t += 0.05
        lying_out = pipe.process_frame(
            sim.next_frame(node_id=1, ts_override=t, node_gain=1.0),
            hint_pose="lying",
            layout=DEFAULT_LAYOUT,
        )
    assert lying_out is not None
    assert lying_out["pose"] == "lying"
    assert lying_out["alert"] is not None
    assert lying_out["alert"]["kind"] == "possible_fall"
    assert any(ev["kind"] == "fall" for ev in lying_out["events"])
