"""Send 6DoF pose to OpenTrack over UDP.

OpenTrack's "UDP over network" input expects one datagram of six
little-endian IEEE 754 doubles:

    x, y, z, yaw, pitch, roll

Translations are centimeters and rotations are degrees.
"""

from __future__ import annotations

import socket
import struct
from typing import Iterable

PACKET = struct.Struct("<6d")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 4242


class OpenTrackUDP:
    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self.host = host
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sent = 0
        self.last_error: str | None = None

    def configure(self, host: str, port: int) -> None:
        self.host = host.strip() or DEFAULT_HOST
        self.port = int(port)

    def send(self, pose: Iterable[float]) -> bool:
        values = tuple(float(v) for v in pose)
        if len(values) != 6:
            raise ValueError("pose must contain x, y, z, yaw, pitch, roll")
        try:
            self._sock.sendto(PACKET.pack(*values), (self.host, self.port))
        except OSError as exc:
            self.last_error = str(exc)
            return False
        self.sent += 1
        self.last_error = None
        return True

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
