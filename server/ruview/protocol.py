"""Parsers and encoders for RuView RVCSI1 UDP frames and Espressif CSI_DATA CSV lines."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct
import time
from typing import List, Optional, Tuple

RVCSI_MAGIC = b"RVCSI1"
RVCSI_HEADER_FMT = "<6sBBIQbbBB6sH"
RVCSI_HEADER_SIZE = struct.calcsize(RVCSI_HEADER_FMT)  # 32 bytes


@dataclass
class CSIFrame:
    """Normalized representation of a single Wi-Fi CSI packet from an ESP32-S3/C3 node."""

    node_id: int
    channel: int
    seq: int
    ts_us: int
    rssi: int
    noise_floor: int
    sig_mode: int
    bw: int
    mac: str
    iq: List[int]  # interleaved signed int8: [I0, Q0, I1, Q1, ...]
    received_at: float = field(default_factory=time.time)

    @property
    def num_subcarriers(self) -> int:
        return len(self.iq) // 2

    def amplitudes_and_phases(self) -> Tuple[List[float], List[float]]:
        """Extract per-subcarrier amplitude and wrapped phase (radians)."""
        amps: List[float] = []
        phases: List[float] = []
        n = len(self.iq) - (len(self.iq) % 2)
        for i in range(0, n, 2):
            re = float(self.iq[i])
            im = float(self.iq[i + 1])
            amps.append(math.hypot(re, im))
            phases.append(math.atan2(im, re))
        return amps, phases

    def to_raw_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "channel": self.channel,
            "seq": self.seq,
            "ts_us": self.ts_us,
            "rssi": self.rssi,
            "noise_floor": self.noise_floor,
            "sig_mode": self.sig_mode,
            "bw": self.bw,
            "mac": self.mac,
            "iq": self.iq,
            "received_at": self.received_at,
        }


def encode_rvcsi_packet(frame: CSIFrame) -> bytes:
    """Encode a CSIFrame into the compact 32-byte RVCSI1 binary UDP format."""
    mac_parts = frame.mac.split(":")
    if len(mac_parts) == 6:
        mac_bytes = bytes(int(p, 16) & 0xFF for p in mac_parts)
    else:
        mac_bytes = b"\x00" * 6

    clamped_iq = [max(-128, min(127, int(v))) for v in frame.iq]
    iq_bytes = struct.pack(f"<{len(clamped_iq)}b", *clamped_iq)
    header = struct.pack(
        RVCSI_HEADER_FMT,
        RVCSI_MAGIC,
        frame.node_id & 0xFF,
        frame.channel & 0xFF,
        frame.seq & 0xFFFFFFFF,
        frame.ts_us & 0xFFFFFFFFFFFFFFFF,
        max(-128, min(127, frame.rssi)),
        max(-128, min(127, frame.noise_floor)),
        frame.sig_mode & 0xFF,
        frame.bw & 0xFF,
        mac_bytes,
        len(iq_bytes),
    )
    return header + iq_bytes


def decode_rvcsi_packet(data: bytes) -> Optional[CSIFrame]:
    """Decode a binary RVCSI1 UDP packet into a CSIFrame, or return None if invalid."""
    if len(data) < RVCSI_HEADER_SIZE:
        return None
    magic, node_id, channel, seq, ts_us, rssi, noise_floor, sig_mode, bw, mac_b, iq_len = (
        struct.unpack_from(RVCSI_HEADER_FMT, data, 0)
    )
    if magic != RVCSI_MAGIC:
        return None
    if len(data) < RVCSI_HEADER_SIZE + iq_len or iq_len < 2 or (iq_len % 2) != 0:
        return None

    iq_tuple = struct.unpack_from(f"<{iq_len}b", data, RVCSI_HEADER_SIZE)
    mac = ":".join(f"{b:02x}" for b in mac_b)
    return CSIFrame(
        node_id=node_id,
        channel=channel,
        seq=seq,
        ts_us=ts_us,
        rssi=rssi,
        noise_floor=noise_floor,
        sig_mode=sig_mode,
        bw=bw,
        mac=mac,
        iq=list(iq_tuple),
    )


def parse_csi_csv_line(line: str, node_id: int = 1) -> Optional[CSIFrame]:
    """Parse an Espressif CSI_DATA CSV line emitted over UART/serial.

    Supports both the RuView firmware CSV format and standard ESP-CSI examples:
      CSI_DATA,seq,mac,rssi,sig_mode,bw,channel,noise_floor,ts_us,len,"[i0,q0,...]"
    """
    text = line.strip()
    if not text.startswith("CSI_DATA,"):
        return None

    bracket_start = text.find("[")
    bracket_end = text.rfind("]")
    if bracket_start == -1 or bracket_end == -1 or bracket_end <= bracket_start:
        return None

    prefix = text[:bracket_start].rstrip('," ')
    parts = prefix.split(",")
    if len(parts) < 8:
        return None

    array_str = text[bracket_start + 1 : bracket_end].strip()
    if not array_str:
        return None

    try:
        seq = int(parts[1])
        mac = parts[2].strip()
        rssi = int(parts[3])
        sig_mode = int(parts[4])
        bw = int(parts[5])
        channel = int(parts[6])
        noise_floor = int(parts[7])
        ts_us = int(parts[8]) if len(parts) > 8 and parts[8].isdigit() else int(time.time() * 1e6)
        iq = [int(v.strip()) for v in array_str.split(",") if v.strip()]
    except ValueError:
        return None

    if len(iq) < 2:
        return None
    if len(iq) % 2 != 0:
        iq = iq[:-1]

    return CSIFrame(
        node_id=node_id,
        channel=channel,
        seq=seq,
        ts_us=ts_us,
        rssi=rssi,
        noise_floor=noise_floor,
        sig_mode=sig_mode,
        bw=bw,
        mac=mac,
        iq=iq,
    )
