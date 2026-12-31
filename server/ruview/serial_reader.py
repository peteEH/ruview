"""Optional USB/UART serial reader for ESP32-S3/C3 CSI_DATA CSV streams."""

from __future__ import annotations

import threading
import time
from typing import Callable, List, Optional

from .protocol import CSIFrame, parse_csi_csv_line


def list_serial_ports() -> List[dict]:
    """List available serial ports if pyserial is installed; otherwise return empty list."""
    try:
        from serial.tools import list_ports  # type: ignore
    except ImportError:
        return []
    return [
        {
            "device": p.device,
            "description": p.description or p.device,
            "hwid": p.hwid or "",
        }
        for p in list_ports.comports()
    ]


def pyserial_available() -> bool:
    try:
        import serial  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


class SerialCSIReader:
    """Background daemon thread reading Espressif CSI_DATA CSV lines from a serial port."""

    def __init__(
        self,
        on_frame: Callable[[CSIFrame], None],
        node_id: int = 1,
    ) -> None:
        self._on_frame = on_frame
        self._node_id = node_id
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.port: Optional[str] = None
        self.baudrate: int = 921600
        self.running: bool = False
        self.last_error: Optional[str] = None
        self.frames_read: int = 0

    def start(self, port: str, baudrate: int = 921600, node_id: int = 1) -> tuple[bool, str]:
        self.stop()
        if not pyserial_available():
            msg = "pyserial is not installed (run: pip install pyserial)"
            self.last_error = msg
            return False, msg

        import serial  # type: ignore

        self.port = port
        self.baudrate = baudrate
        self._node_id = node_id
        self.last_error = None
        self.frames_read = 0
        self._stop_event.clear()

        try:
            ser = serial.Serial(port, baudrate=baudrate, timeout=0.5)
        except Exception as exc:
            msg = f"Failed to open {port}: {exc}"
            self.last_error = msg
            return False, msg

        def _loop() -> None:
            self.running = True
            try:
                while not self._stop_event.is_set():
                    raw = ser.readline()
                    if not raw:
                        continue
                    try:
                        line = raw.decode("utf-8", errors="ignore")
                    except Exception:
                        continue
                    frame = parse_csi_csv_line(line, node_id=self._node_id)
                    if frame is not None:
                        self.frames_read += 1
                        self._on_frame(frame)
            except Exception as exc:
                self.last_error = str(exc)
            finally:
                try:
                    ser.close()
                except Exception:
                    pass
                self.running = False

        self._thread = threading.Thread(target=_loop, daemon=True, name="ruview-serial")
        self._thread.start()
        return True, f"Connected to {port} @ {baudrate}"

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.running = False

    def status(self) -> dict:
        return {
            "available": pyserial_available(),
            "running": self.running,
            "port": self.port,
            "baudrate": self.baudrate,
            "frames_read": self.frames_read,
            "last_error": self.last_error,
        }
