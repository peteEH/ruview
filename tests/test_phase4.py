"""Unit tests for Phase 4: SQLite history store, multi-target tracking, UDP allowlist, and HA MQTT discovery."""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from ruview.history_store import HistoryStore
from ruview.integrations import build_home_assistant_discovery
from ruview.multi_target import MultiTargetTracker, find_heatmap_peaks
from ruview.security import TXMacFilter, UDPAllowlist, normalize_mac


def test_history_store_telemetry_and_summary():
    with tempfile.TemporaryDirectory() as tmp:
        store = HistoryStore(Path(tmp) / "test.db", sample_interval_s=0.0)
        now = time.time()
        store.maybe_record_telemetry(
            {
                "ts": now,
                "present": True,
                "presence_score": 0.9,
                "motion_index": 0.65,
                "breathing_bpm": 16.0,
                "pose": "walking",
                "active_zone": "Center",
                "targets": [{"id": "T1"}],
            },
            force=True,
        )
        store.maybe_record_telemetry(
            {
                "ts": now + 1,
                "present": False,
                "presence_score": 0.05,
                "motion_index": 0.02,
                "breathing_bpm": None,
                "pose": "empty",
                "active_zone": "Clear",
                "targets": [],
            },
            force=True,
        )
        store.record_event({"ts": now + 2, "kind": "fall", "severity": "alert", "message": "Fall test"})

        summary = store.summary(minutes=60)
        assert summary["samples"] == 2
        assert summary["occupancy_pct"] == 50.0
        assert summary["avg_bpm"] == 16.0
        assert summary["peak_motion"] == 0.65
        assert summary["fall_alerts"] == 1
        assert len(store.get_events()) == 1
        store.close()


def test_multi_target_peak_separation_and_tracking():
    # Two clear hotspots far apart in a 7x10 grid
    hm = [[0.0 for _ in range(10)] for _ in range(7)]
    hm[1][2] = 0.85
    hm[5][7] = 0.78
    peaks = find_heatmap_peaks(hm)
    assert len(peaks) == 2

    tracker = MultiTargetTracker()
    t1 = tracker.update(hm, present=True, ts=100.0)
    assert len(t1) == 2
    ids_first = {x["id"] for x in t1}
    assert ids_first == {"T1", "T2"}

    # Slightly shifted peaks keep the same track IDs
    hm2 = [[0.0 for _ in range(10)] for _ in range(7)]
    hm2[1][3] = 0.82
    hm2[5][8] = 0.76
    t2 = tracker.update(hm2, present=True, ts=100.2)
    assert {x["id"] for x in t2} == {"T1", "T2"}


def test_udp_allowlist_filters_ips():
    allow = UDPAllowlist(["127.0.0.0/8", "192.168.1.0/24"])
    assert allow.is_allowed("127.0.0.1") is True
    assert allow.is_allowed("192.168.1.42") is True
    assert allow.is_allowed("203.0.113.9") is False
    st = allow.status()
    assert st["accepted"] == 2
    assert st["dropped"] == 1


def test_tx_mac_filter_normalizes_and_filters():
    assert normalize_mac("DC-DA-0C-53-00-01") == "dc:da:0c:53:00:01"
    assert normalize_mac("not-a-mac") is None

    f = TXMacFilter()
    assert f.check("AA:BB:CC:DD:EE:01") is True  # empty filter accepts all
    f.set_macs(["DC-DA-0C-53-00-01"])
    assert f.check("dc:da:0c:53:00:01") is True
    assert f.check("aa:bb:cc:dd:ee:02") is False
    st = f.status()
    assert st["allowed_macs"] == ["dc:da:0c:53:00:01"]
    assert st["accepted"] == 2
    assert st["dropped"] == 1
    assert len(st["seen_macs"]) == 3


def test_home_assistant_discovery_schema():
    doc = build_home_assistant_discovery("ruview/bedroom")
    assert doc["state_topic"] == "ruview/bedroom/state"
    assert len(doc["entities"]) == 4
    topics = [e["topic"] for e in doc["entities"]]
    assert any("binary_sensor" in t and "presence" in t for t in topics)
    assert any("binary_sensor" in t and "fall" in t for t in topics)
