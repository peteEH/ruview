"""CIDR subnet allowlisting for incoming ESP32 UDP :5005 RVCSI1 packets."""

from __future__ import annotations

import ipaddress
import re
from typing import Dict, List, Optional


DEFAULT_ALLOWLIST = [
    "127.0.0.0/8",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
]

_MAC_RE = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$")


def normalize_mac(raw: str) -> Optional[str]:
    """Normalize a colon/dash-separated MAC address to lowercase xx:xx:xx:xx:xx:xx."""
    text = raw.strip().lower().replace("-", ":")
    if not _MAC_RE.match(text):
        return None
    return text


class TXMacFilter:
    """Optional transmitter MAC allowlist so CSI stays locked to known TX beacon(s)."""

    def __init__(self, allowed_macs: List[str] | None = None) -> None:
        self.allowed_macs: List[str] = []
        self._allowed_set: set[str] = set()
        self.seen_counts: Dict[str, int] = {}
        self.accepted = 0
        self.dropped = 0
        if allowed_macs:
            self.set_macs(allowed_macs)

    def set_macs(self, macs: List[str]) -> List[str]:
        clean: List[str] = []
        for raw in macs:
            text = raw.strip()
            if not text:
                continue
            norm = normalize_mac(text)
            if norm is None:
                raise ValueError(f"Invalid MAC address: {raw}")
            if norm not in clean:
                clean.append(norm)
        self.allowed_macs = clean
        self._allowed_set = set(clean)
        return list(self.allowed_macs)

    def check(self, mac: str) -> bool:
        norm = normalize_mac(mac) or mac.strip().lower()
        if norm:
            self.seen_counts[norm] = self.seen_counts.get(norm, 0) + 1
        if not self._allowed_set or norm in self._allowed_set:
            self.accepted += 1
            return True
        self.dropped += 1
        return False

    def status(self) -> dict:
        top_seen = [
            {"mac": m, "packets": c}
            for m, c in sorted(self.seen_counts.items(), key=lambda x: -x[1])[:8]
        ]
        return {
            "allowed_macs": list(self.allowed_macs),
            "accepted": self.accepted,
            "dropped": self.dropped,
            "seen_macs": top_seen,
        }


class UDPAllowlist:
    """Validates UDP sender IPv4/IPv6 addresses against configured CIDR subnets."""

    def __init__(self, cidrs: List[str] | None = None) -> None:
        self.accepted = 0
        self.dropped = 0
        self.cidrs: List[str] = []
        self._networks = []
        self.set_cidrs(cidrs if cidrs is not None else DEFAULT_ALLOWLIST)

    def set_cidrs(self, cidrs: List[str]) -> List[str]:
        nets = []
        clean = []
        for raw in cidrs:
            text = raw.strip()
            if not text:
                continue
            net = ipaddress.ip_network(text, strict=False)
            nets.append(net)
            clean.append(str(net))
        self.cidrs = clean
        self._networks = nets
        return list(self.cidrs)

    def is_allowed(self, ip_str: str) -> bool:
        try:
            addr = ipaddress.ip_address(ip_str)
        except ValueError:
            self.dropped += 1
            return False
        if not self._networks or any(addr in net for net in self._networks):
            self.accepted += 1
            return True
        self.dropped += 1
        return False

    def status(self) -> dict:
        return {
            "cidrs": list(self.cidrs),
            "accepted": self.accepted,
            "dropped": self.dropped,
        }
