"""Local-first webhook dispatcher and Home Assistant MQTT autodiscovery config generator."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional
import urllib.request

DEFAULT_INTEGRATIONS: dict = {
    "webhook_url": "",
    "webhook_enabled": False,
    "webhook_events": ["fall", "presence"],
    "mqtt_host": "",
    "mqtt_port": 1883,
    "mqtt_topic_prefix": "ruview/living_room",
    "mqtt_enabled": False,
}


def build_home_assistant_discovery(topic_prefix: str = "ruview/living_room") -> dict:
    """Generate Home Assistant MQTT discovery payloads for RuView sensors."""
    prefix = topic_prefix.strip("/") or "ruview/living_room"
    device = {
        "identifiers": [f"ruview_{prefix.replace('/', '_')}"],
        "name": "RuView Wi-Fi CSI Sensor",
        "manufacturer": "RuView (ESP32-S3/C3)",
        "model": "Camera-Free RF Spatial Sensor",
    }
    return {
        "state_topic": f"{prefix}/state",
        "entities": [
            {
                "component": "binary_sensor",
                "topic": f"homeassistant/binary_sensor/{prefix.replace('/', '_')}_presence/config",
                "payload": {
                    "name": "RuView Occupancy",
                    "state_topic": f"{prefix}/state",
                    "value_template": "{{ 'ON' if value_json.present else 'OFF' }}",
                    "device_class": "occupancy",
                    "unique_id": f"{prefix.replace('/', '_')}_presence",
                    "device": device,
                },
            },
            {
                "component": "binary_sensor",
                "topic": f"homeassistant/binary_sensor/{prefix.replace('/', '_')}_fall/config",
                "payload": {
                    "name": "RuView Fall Alert",
                    "state_topic": f"{prefix}/state",
                    "value_template": "{{ 'ON' if value_json.pose == 'lying' else 'OFF' }}",
                    "device_class": "safety",
                    "unique_id": f"{prefix.replace('/', '_')}_fall",
                    "device": device,
                },
            },
            {
                "component": "sensor",
                "topic": f"homeassistant/sensor/{prefix.replace('/', '_')}_breathing/config",
                "payload": {
                    "name": "RuView Breathing Rate",
                    "state_topic": f"{prefix}/state",
                    "value_template": "{{ value_json.breathing_bpm | default('') }}",
                    "unit_of_measurement": "BPM",
                    "unique_id": f"{prefix.replace('/', '_')}_breathing",
                    "device": device,
                },
            },
            {
                "component": "sensor",
                "topic": f"homeassistant/sensor/{prefix.replace('/', '_')}_pose/config",
                "payload": {
                    "name": "RuView Activity",
                    "state_topic": f"{prefix}/state",
                    "value_template": "{{ value_json.pose }}",
                    "unique_id": f"{prefix.replace('/', '_')}_pose",
                    "device": device,
                },
            },
        ],
    }


class IntegrationManager:
    """Rate-limited async webhook dispatcher and optional MQTT publisher."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.config: dict = dict(DEFAULT_INTEGRATIONS)
        self._last_sent: Dict[str, float] = {}
        self.webhooks_sent: int = 0
        self.last_status: str = "idle"
        self._mqtt_client = None
        self.mqtt_connected: bool = False
        self.mqtt_published: int = 0
        self.mqtt_last_error: Optional[str] = None
        self._last_mqtt_ts: float = 0.0
        self.load()

    def load(self) -> dict:
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.config.update(data)
            except Exception:
                pass
        return dict(self.config)

    def save(self, updates: dict) -> dict:
        allowed_keys = set(DEFAULT_INTEGRATIONS.keys())
        for k, v in updates.items():
            if k in allowed_keys:
                self.config[k] = v
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        if self.config.get("mqtt_enabled") and self.config.get("mqtt_host"):
            self.start_mqtt()
        else:
            self.stop_mqtt()
        return dict(self.config)

    def start_mqtt(self) -> bool:
        self.stop_mqtt()
        if not _has_paho_mqtt():
            self.mqtt_last_error = "paho-mqtt not installed (pip install paho-mqtt)"
            return False
        host = str(self.config.get("mqtt_host", "")).strip()
        if not host:
            return False
        port = int(self.config.get("mqtt_port", 1883))
        prefix = str(self.config.get("mqtt_topic_prefix", "ruview/living_room")).strip("/")
        try:
            import paho.mqtt.client as mqtt  # type: ignore

            client = mqtt.Client()

            def _on_connect(cl, _ud, _flags, rc):
                self.mqtt_connected = rc == 0
                if rc == 0:
                    self.mqtt_last_error = None
                    disc = build_home_assistant_discovery(prefix)
                    for ent in disc["entities"]:
                        cl.publish(ent["topic"], json.dumps(ent["payload"]), retain=True)
                else:
                    self.mqtt_last_error = f"MQTT connect rc={rc}"

            def _on_disconnect(_cl, _ud, _rc):
                self.mqtt_connected = False

            client.on_connect = _on_connect
            client.on_disconnect = _on_disconnect
            client.connect_async(host, port=port, keepalive=60)
            client.loop_start()
            self._mqtt_client = client
            return True
        except Exception as exc:
            self.mqtt_last_error = str(exc)
            return False

    def stop_mqtt(self) -> None:
        if self._mqtt_client is not None:
            try:
                self._mqtt_client.loop_stop()
                self._mqtt_client.disconnect()
            except Exception:
                pass
            self._mqtt_client = None
        self.mqtt_connected = False

    def publish_state(self, telemetry: dict) -> bool:
        if not self._mqtt_client or not self.mqtt_connected:
            return False
        now = time.time()
        if (now - self._last_mqtt_ts) < 2.0:
            return False
        self._last_mqtt_ts = now
        prefix = str(self.config.get("mqtt_topic_prefix", "ruview/living_room")).strip("/")
        state_payload = {
            "present": bool(telemetry.get("present")),
            "presence_score": telemetry.get("presence_score", 0.0),
            "motion_index": telemetry.get("motion_index", 0.0),
            "breathing_bpm": telemetry.get("breathing_bpm"),
            "pose": telemetry.get("pose", "empty"),
            "active_zone": telemetry.get("active_zone", "Clear"),
            "targets": len(telemetry.get("targets") or []),
            "ts": telemetry.get("ts"),
        }
        try:
            self._mqtt_client.publish(f"{prefix}/state", json.dumps(state_payload))
            self.mqtt_published += 1
            return True
        except Exception as exc:
            self.mqtt_last_error = str(exc)
            return False

    def dispatch_event(self, event: dict, force: bool = False) -> bool:
        if not force and not self.config.get("webhook_enabled"):
            return False
        url = str(self.config.get("webhook_url", "")).strip()
        if not url.startswith(("http://", "https://")):
            return False
        kind = str(event.get("kind", "info"))
        allowed: List[str] = list(self.config.get("webhook_events", ["fall", "presence"]))
        if not force and kind not in allowed:
            return False

        now = time.time()
        if not force and (now - self._last_sent.get(kind, 0.0)) < 5.0:
            return False
        self._last_sent[kind] = now

        payload = json.dumps({"source": "ruview", **event}).encode("utf-8")

        def _post() -> None:
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.5) as resp:
                    self.webhooks_sent += 1
                    self.last_status = f"HTTP {resp.status}"
            except Exception as exc:
                self.last_status = f"error: {exc}"

        threading.Thread(target=_post, daemon=True, name="ruview-webhook").start()
        return True

    def status(self) -> dict:
        return {
            "config": dict(self.config),
            "webhooks_sent": self.webhooks_sent,
            "last_status": self.last_status,
            "mqtt_library_installed": _has_paho_mqtt(),
            "mqtt_connected": self.mqtt_connected,
            "mqtt_published": self.mqtt_published,
            "mqtt_last_error": self.mqtt_last_error,
        }


def _has_paho_mqtt() -> bool:
    try:
        import paho.mqtt.client  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False
