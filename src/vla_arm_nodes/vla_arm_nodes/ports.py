# File: src/vla_arm_nodes/vla_arm_nodes/ports.py
"""Hexagonal Ports (Protocol interfaces) for IP camera, actuator transport, and teleop I/O.

Pure domain interface definitions with zero framework or hardware dependencies.
"""

from __future__ import annotations

from typing import Optional, Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class CameraPort(Protocol):
    """Port interface for BGR frame acquisition from an HTTP/RTSP IP camera stream."""

    def open(self) -> bool:
        """Open the underlying IP camera stream. Returns True on success."""
        ...

    def read(self) -> tuple[bool, Optional[np.ndarray], float]:
        """Read one BGR frame.

        Returns:
            (ok, bgr_frame, monotonic_ts) where monotonic_ts uses time.perf_counter().
        """
        ...

    def release(self) -> None:
        """Release the underlying camera resource cleanly."""
        ...


@runtime_checkable
class ActuatorTransportPort(Protocol):
    """Port interface for sending joint angle commands (degrees) to the MCU."""

    def send_angles(self, angles: Sequence[int]) -> bool:
        """Transmit integer joint angles in degrees. Returns True if transmitted."""
        ...

    def close(self) -> None:
        """Close the underlying transport link cleanly."""
        ...


@runtime_checkable
class TeleopPort(Protocol):
    """Port interface for non-blocking operator teleoperation key polling."""

    def poll_keys(self) -> str:
        """Poll any buffered keypresses without blocking. Returns empty string if none."""
        ...

    def pause(self) -> None:
        """Temporarily restore normal terminal line mode (e.g. for interactive prompts)."""
        ...

    def resume(self) -> None:
        """Re-enter non-blocking raw/cbreak key capture mode."""
        ...

    def prompt_line(self, prompt: str) -> str:
        """Display an interactive prompt directly on the controlling TTY and read one line."""
        ...

    def close(self) -> None:
        """Restore terminal state and release teleop resources."""
        ...
