# File: src/vla_arm_nodes/vla_arm_nodes/adapters.py
"""Concrete I/O adapters implementing CameraPort, ActuatorTransportPort, and TeleopPort."""

from __future__ import annotations

import atexit
import os
import select
import sys
import threading
import time
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

import numpy as np

from vla_arm_nodes.protocol import encode_packet

try:
    import termios
    import tty
except ImportError:  # pragma: no cover - non-POSIX fallback
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

DEFAULT_IP_CAM_URL: str = "http://192.168.3.105:8081"
_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https", "rtsp", "rtmp"})


class OpenCVCameraAdapter:
    """Thread-safe OpenCV VideoCapture(url) adapter for HTTP/RTSP IP cameras."""

    def __init__(
        self,
        source: str = DEFAULT_IP_CAM_URL,
        width: int = 352,
        height: int = 288,
        fps: int = 25,
        buffer_size: int = 1,
        open_timeout_ms: int = 2000,
        read_timeout_ms: int = 1000,
    ) -> None:
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"OpenCVCameraAdapter requires an IP camera URL string, got {source!r}"
            )
        cleaned = source.strip()
        if "[" in cleaned or "](" in cleaned:
            raise ValueError(
                f"Invalid IP camera URL {source!r}: Markdown link syntax is not allowed; "
                "use plain URL string 'http://192.168.3.105:8081'."
            )
        parsed = urlparse(cleaned)
        if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.hostname:
            raise ValueError(
                f"Invalid IP camera URL {source!r}; expected http://, https://, rtsp://, or rtmp://"
            )
        self._source: str = cleaned
        self._width: int = int(width)
        self._height: int = int(height)
        self._fps: int = int(fps)
        self._buffer_size: int = int(buffer_size)
        self._open_timeout_ms: int = int(open_timeout_ms)
        self._read_timeout_ms: int = int(read_timeout_ms)
        self._cap: Any = None
        self._cv2: Any = None
        self._closing: bool = False
        # Serialize native FFmpeg/VideoCapture calls (open/read/release) so
        # avformat_close_input never races with av_read_frame.
        self._io_lock = threading.Lock()

    def _ensure_cv2(self) -> Any:
        if self._cv2 is None:
            open_us = max(100_000, self._open_timeout_ms * 1000)
            read_us = max(100_000, self._read_timeout_ms * 1000)
            os.environ.setdefault(
                "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                f"timeout;{open_us}|rw_timeout;{read_us}",
            )
            import cv2  # noqa: PLC0415

            self._cv2 = cv2
        return self._cv2

    def open(self) -> bool:
        """Open the IP camera URL directly via cv2.VideoCapture(url)."""
        cv2 = self._ensure_cv2()
        with self._io_lock:
            self._closing = False
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

            cap = cv2.VideoCapture(self._source)
            if cap is None:
                return False

            cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self._buffer_size))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._height))
            cap.set(cv2.CAP_PROP_FPS, float(self._fps))

            if not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                return False

            self._cap = cap
            return True

    def read(self) -> tuple[bool, Optional[np.ndarray], float]:
        """Read one BGR frame resized to (height, width, 3) with monotonic timestamp."""
        if self._closing:
            return False, None, time.perf_counter()

        with self._io_lock:
            ts = time.perf_counter()
            if self._closing or self._cap is None or not self._cap.isOpened():
                return False, None, ts

            try:
                ok, frame = self._cap.read()
            except Exception:
                return False, None, time.perf_counter()

        ts = time.perf_counter()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return False, None, ts

        if frame.shape[1] != self._width or frame.shape[0] != self._height:
            cv2 = self._ensure_cv2()
            frame = cv2.resize(
                frame,
                (self._width, self._height),
                interpolation=cv2.INTER_AREA,
            )

        return True, frame, ts

    def release(self) -> None:
        """Release the VideoCapture handle without deadlocking on an in-flight socket read."""
        self._closing = True
        acquired = self._io_lock.acquire(timeout=0.25)
        if acquired:
            try:
                cap = self._cap
                self._cap = None
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
            finally:
                self._io_lock.release()
        else:
            # In-flight FFmpeg read is still blocked on network I/O; drop reference
            # so process teardown is never stalled until SIGKILL.
            self._cap = None


class SerialActuatorTransport:
    """PySerial binary CRC-8 transport adapter implementing ActuatorTransportPort."""

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 115200,
        timeout_s: float = 0.05,
        write_timeout_s: float = 0.05,
        num_joints: int = 4,
    ) -> None:
        self._port: str = port
        self._baudrate: int = int(baudrate)
        self._timeout_s: float = float(timeout_s)
        self._write_timeout_s: float = float(write_timeout_s)
        self._num_joints: int = int(num_joints)
        self._ser: Any = None
        self._serial_mod: Any = None

    def _ensure_serial(self) -> Any:
        if self._serial_mod is None:
            import serial  # noqa: PLC0415

            self._serial_mod = serial
        return self._serial_mod

    def open(self) -> bool:
        """Open the serial port if not already open."""
        if self._ser is not None and getattr(self._ser, "is_open", False):
            return True
        serial_mod = self._ensure_serial()
        self.close()
        try:
            self._ser = serial_mod.Serial(
                port=self._port,
                baudrate=self._baudrate,
                timeout=self._timeout_s,
                write_timeout=self._write_timeout_s,
            )
            return bool(getattr(self._ser, "is_open", True))
        except Exception:
            self._ser = None
            return False

    def send_angles(self, angles: Sequence[int]) -> bool:
        """Encode joint angles with CRC-8 and write the 6-byte frame to serial."""
        packet = encode_packet(angles, num_joints=self._num_joints)
        if self._ser is None or not getattr(self._ser, "is_open", False):
            if not self.open():
                return False
        assert self._ser is not None
        try:
            written = self._ser.write(packet)
            if hasattr(self._ser, "flush"):
                self._ser.flush()
            return written == len(packet)
        except Exception:
            self.close()
            return False

    def close(self) -> None:
        """Close the serial handle safely."""
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            finally:
                self._ser = None


class KeyboardTeleopAdapter:
    """Non-blocking POSIX controlling-TTY (/dev/tty -> stdin) cbreak teleop adapter."""

    def __init__(self, stream: Any = None) -> None:
        self._stream: Any = stream
        self._fd: Optional[int] = None
        self._owns_fd: bool = False
        self._orig_termios: Optional[list[Any]] = None
        self._raw_active: bool = False
        self._closed: bool = False

        if stream is None:
            try:
                tty_fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
                self._fd = tty_fd
                self._owns_fd = True
            except OSError:
                self._stream = sys.stdin

        if (
            self._fd is None
            and self._stream is not None
            and hasattr(self._stream, "isatty")
        ):
            try:
                if self._stream.isatty():
                    self._fd = self._stream.fileno()
            except Exception:
                self._fd = None

        if self._fd is not None and termios is not None:
            try:
                self._orig_termios = termios.tcgetattr(self._fd)
                atexit.register(self.close)
                self.resume()
            except Exception:
                if self._owns_fd:
                    try:
                        os.close(self._fd)
                    except OSError:
                        pass
                self._fd = None
                self._owns_fd = False
                self._orig_termios = None

    def resume(self) -> None:
        """Switch terminal into cbreak mode for instant single-key reads."""
        if self._closed or self._fd is None or termios is None or tty is None:
            return
        if not self._raw_active:
            try:
                tty.setcbreak(self._fd)
                self._raw_active = True
            except Exception:
                self._raw_active = False

    def pause(self) -> None:
        """Restore canonical line + echo terminal mode for interactive prompts."""
        if self._fd is None or termios is None:
            return
        try:
            if self._orig_termios is not None:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._orig_termios)
            attrs = termios.tcgetattr(self._fd)
            attrs[3] |= termios.ICANON | termios.ECHO
            termios.tcsetattr(self._fd, termios.TCSADRAIN, attrs)
        except Exception:
            pass
        finally:
            self._raw_active = False

    def prompt_line(self, prompt: str) -> str:
        """Display prompt directly on controlling TTY and read one line cleanly."""
        if self._closed:
            return ""
        self.pause()
        try:
            if self._fd is not None:
                if termios is not None:
                    try:
                        termios.tcflush(self._fd, termios.TCIFLUSH)
                    except Exception:
                        pass
                os.write(self._fd, prompt.encode("utf-8"))
                chunks: list[bytes] = []
                while True:
                    chunk = os.read(self._fd, 256)
                    if not chunk:
                        break
                    if b"\x03" in chunk:
                        raise KeyboardInterrupt
                    chunks.append(chunk)
                    if b"\n" in chunk or b"\r" in chunk:
                        break
                line = b"".join(chunks).decode("utf-8", errors="ignore")
                return line.rstrip("\r\n")

            sys.stdout.write(prompt)
            sys.stdout.flush()
            return input()
        finally:
            if not self._closed:
                self.resume()

    def poll_keys(self) -> str:
        """Read all available buffered keys without blocking, stripping ANSI escape sequences."""
        if self._closed or self._fd is None:
            return ""
        if not self._raw_active:
            self.resume()

        collected: list[str] = []
        while True:
            readable, _, _ = select.select([self._fd], [], [], 0.0)
            if not readable:
                break
            raw_bytes = os.read(self._fd, 32)
            if not raw_bytes:
                break
            text = raw_bytes.decode("utf-8", errors="ignore")
            idx = 0
            while idx < len(text):
                ch = text[idx]
                if ch == "\x1b":
                    if idx + 1 < len(text) and text[idx + 1] in ("[", "O"):
                        idx += 2
                        while idx < len(text) and not ("@" <= text[idx] <= "~"):
                            idx += 1
                        idx += 1
                    else:
                        idx += 1
                    continue
                collected.append(ch)
                idx += 1

        return "".join(collected)

    def close(self) -> None:
        """Permanently restore terminal attributes, close owned /dev/tty fd, and mark closed."""
        if self._closed:
            return
        self.pause()
        if self._owns_fd and self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            finally:
                self._fd = None
                self._owns_fd = False
        self._closed = True


CameraAdapter = OpenCVCameraAdapter
