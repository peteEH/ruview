"""CIDR subnet allowlisting for incoming ESP32 UDP :5005 RVCSI1 packets."""

from __future__ import annotations

import ipaddress
from typing import List


DEFAULT_ALLOWLIST = [
    "127.0.0.0/8",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
]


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
