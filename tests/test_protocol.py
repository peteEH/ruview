"""Unit tests for RVCSI1 binary protocol and Espressif CSI_DATA CSV parsing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))

from ruview.protocol import (
    CSIFrame,
    decode_rvcsi_packet,
    encode_rvcsi_packet,
    parse_csi_csv_line,
)


def test_rvcsi_roundtrip():
    iq = [i if i % 2 == 0 else -i for i in range(112)]  # 56 subcarriers
    frame = CSIFrame(
        node_id=3,
        channel=6,
        seq=42,
        ts_us=123456789,
        rssi=-57,
        noise_floor=-92,
        sig_mode=1,
        bw=0,
        mac="dc:da:0c:53:00:03",
        iq=iq,
    )
    raw = encode_rvcsi_packet(frame)
    decoded = decode_rvcsi_packet(raw)
    assert decoded is not None
    assert decoded.node_id == 3
    assert decoded.channel == 6
    assert decoded.seq == 42
    assert decoded.ts_us == 123456789
    assert decoded.rssi == -57
    assert decoded.noise_floor == -92
    assert decoded.mac == "dc:da:0c:53:00:03"
    assert decoded.num_subcarriers == 56
    assert decoded.iq == iq


def test_rvcsi_rejects_bad_magic():
    assert decode_rvcsi_packet(b"BADHDR" + b"\x00" * 40) is None
    assert decode_rvcsi_packet(b"short") is None


def test_parse_espressif_csv_line():
    line = 'CSI_DATA,7,aa:bb:cc:dd:ee:ff,-61,1,0,11,-94,555000,8,"[10,-5,12,4,-8,9,6,-3]"'
    frame = parse_csi_csv_line(line, node_id=2)
    assert frame is not None
    assert frame.node_id == 2
    assert frame.seq == 7
    assert frame.mac == "aa:bb:cc:dd:ee:ff"
    assert frame.rssi == -61
    assert frame.channel == 11
    assert frame.num_subcarriers == 4
    assert frame.iq == [10, -5, 12, 4, -8, 9, 6, -3]
