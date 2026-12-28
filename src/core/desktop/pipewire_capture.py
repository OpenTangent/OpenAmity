"""Persistent PipeWire frame grabber backed by ``gst-launch-1.0``.

Spawns a lightweight GStreamer pipeline inheriting the PipeWire remote FD
(``pass_fds=(pw_fd,)``) and parses complete JPEG frames (SOI ``0xFFD8`` ..
EOI ``0xFFD9``) from stdout into a lock-protected in-memory ``bytes`` buffer
with zero idle disk churn.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
import threading
from typing import Any, Callable

from PIL import Image

logger = logging.getLogger(__name__)

JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"
DEFAULT_MAX_BUFFER_BYTES = 32 * 1024 * 1024
_MAX_STDERR_BYTES = 8192


class PipeWireCaptureError(RuntimeError):
    """Raised when PipeWire GStreamer capture fails or exits prematurely."""


class JpegStreamParser:
    """Incremental JPEG ``SOI``..``EOI`` frame extractor for MJPEG byte streams."""

    def __init__(self, *, max_buffer_bytes: int = DEFAULT_MAX_BUFFER_BYTES) -> None:
        if max_buffer_bytes <= 4:
            raise ValueError(f"max_buffer_bytes must be > 4, got {max_buffer_bytes}")
        self._max_buffer_bytes = max_buffer_bytes
        self._buf = bytearray()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buf)

    def feed(self, chunk: bytes) -> list[bytes]:
        """Feed raw bytes and return any complete JPEG frames extracted."""
        if not chunk:
            return []
        self._buf.extend(chunk)
        frames: list[bytes] = []

        while self._buf:
            soi_idx = self._buf.find(JPEG_SOI)
            if soi_idx < 0:
                # Preserve a trailing 0xFF in case SOI (0xFF 0xD8) spans chunks.
                if self._buf.endswith(b"\xff"):
                    self._buf[:] = b"\xff"
                else:
                    self._buf.clear()
                break

            if soi_idx > 0:
                del self._buf[:soi_idx]

            eoi_idx = self._buf.find(JPEG_EOI, 2)
            if eoi_idx < 0:
                if len(self._buf) > self._max_buffer_bytes:
                    logger.warning(
                        "JpegStreamParser exceeded %d bytes without EOI; resetting buffer",
                        self._max_buffer_bytes,
                    )
                    self._buf.clear()
                break

            frame_end = eoi_idx + 2
            frames.append(bytes(self._buf[:frame_end]))
            del self._buf[:frame_end]

        return frames

    def reset(self) -> None:
        self._buf.clear()


class PipeWireFrameGrabber:
    """Background ``gst-launch-1.0`` ``pipewiresrc`` reader keeping only the latest frame."""

    def __init__(
        self,
        pw_fd: int,
        node_id: int,
        *,
        max_rate: int = 12,
        jpeg_quality: int = 90,
        gst_binary: str = "gst-launch-1.0",
        close_fd_on_stop: bool = True,
        popen_factory: Callable[..., Any] = subprocess.Popen,
    ) -> None:
        if pw_fd < 0:
            raise ValueError(f"Invalid PipeWire fd: {pw_fd}")
        if node_id < 0:
            raise ValueError(f"Invalid PipeWire node_id: {node_id}")
        if max_rate <= 0:
            raise ValueError(f"max_rate must be > 0, got {max_rate}")
        if not (1 <= jpeg_quality <= 100):
            raise ValueError(f"jpeg_quality must be in 1..100, got {jpeg_quality}")

        self.pw_fd = int(pw_fd)
        self.node_id = int(node_id)
        self.max_rate = int(max_rate)
        self.jpeg_quality = int(jpeg_quality)
        self.gst_binary = gst_binary
        self.close_fd_on_stop = close_fd_on_stop
        self._popen_factory = popen_factory

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._frame_event = threading.Event()
        self._latest_jpeg: bytes | None = None
        self._frame_seq: int = 0
        self._error: str | None = None
        self._proc: Any = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_lock = threading.Lock()
        self._stderr_buf = bytearray()
        self._stderr_done = threading.Event()
        self._stderr_thread: threading.Thread | None = None
        self._stopped = False
        self._fd_closed = False

    def build_command(self) -> list[str]:
        """Build the ``gst-launch-1.0`` argv list."""
        return [
            self.gst_binary,
            "-q",
            "pipewiresrc",
            f"fd={self.pw_fd}",
            f"path={self.node_id}",
            "do-timestamp=true",
            # Damage-driven Wayland compositors (Mutter) + videorate drop-only=true
            # max-rate=12 can drop a trailing repaint frame arriving <83ms after an
            # earlier frame; a 150ms keepalive flushes the final committed buffer
            # through videorate instead of stranding it for 1000ms.
            "keepalive-time=150",
            "!",
            "videoconvert",
            "!",
            "videorate",
            "drop-only=true",
            f"max-rate={self.max_rate}",
            "!",
            "jpegenc",
            f"quality={self.jpeg_quality}",
            "!",
            "fdsink",
            "fd=1",
        ]

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def is_running(self) -> bool:
        with self._lock:
            proc = self._proc
            stopped = self._stopped
            error = self._error
        return proc is not None and proc.poll() is None and not stopped and error is None

    def start(self) -> None:
        """Spawn ``gst-launch-1.0`` and start the background frame-reader thread."""
        with self._lock:
            if self._proc is not None and not self._stopped:
                return
            self._stopped = False
            self._latest_jpeg = None
            self._frame_seq = 0
            self._error = None
            self._frame_event.clear()
            with self._stderr_lock:
                self._stderr_buf.clear()
            self._stderr_done.clear()

            cmd = self.build_command()
            try:
                proc = self._popen_factory(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    pass_fds=(self.pw_fd,),
                )
            except FileNotFoundError as exc:
                raise PipeWireCaptureError(
                    f"GStreamer binary not found: {self.gst_binary!r}"
                ) from exc
            except OSError as exc:
                raise PipeWireCaptureError(f"Failed to start {self.gst_binary}: {exc}") from exc

            self._proc = proc
            if getattr(proc, "stderr", None) is not None:
                self._stderr_thread = threading.Thread(
                    target=self._stderr_drain_loop,
                    args=(proc,),
                    name=f"openamity-pw-stderr-{self.node_id}",
                    daemon=True,
                )
                self._stderr_thread.start()
            else:
                self._stderr_thread = None
                self._stderr_done.set()

            self._reader_thread = threading.Thread(
                target=self._reader_loop,
                args=(proc,),
                name=f"openamity-pw-grabber-{self.node_id}",
                daemon=True,
            )
            self._reader_thread.start()

    def _stderr_drain_loop(self, proc: Any) -> None:
        """Continuously drain ``proc.stderr`` into a bounded tail ring buffer.

        Prevents ``gst-launch-1.0`` from ever deadlocking on a full 64 KiB
        stderr pipe during long sessions or verbose GLib/libpipewire warnings.
        """
        stderr = getattr(proc, "stderr", None)
        if stderr is None:
            self._stderr_done.set()
            return
        read_fn = getattr(stderr, "read1", None) or stderr.read
        try:
            while True:
                chunk = read_fn(4096)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    raw = chunk.encode("utf-8", errors="replace")
                else:
                    raw = bytes(chunk)
                with self._stderr_lock:
                    self._stderr_buf.extend(raw)
                    if len(self._stderr_buf) > _MAX_STDERR_BYTES:
                        del self._stderr_buf[:-_MAX_STDERR_BYTES]
        except Exception:
            pass
        finally:
            self._stderr_done.set()

    def _get_stderr_tail(self) -> str:
        with self._stderr_lock:
            return bytes(self._stderr_buf).decode("utf-8", errors="replace").strip()

    def _reader_loop(self, proc: Any) -> None:
        parser = JpegStreamParser()
        stdout = getattr(proc, "stdout", None)
        if stdout is None:
            with self._frame_cond:
                self._error = "GStreamer process has no stdout pipe"
                self._frame_event.set()
                self._frame_cond.notify_all()
            return

        read_fn = getattr(stdout, "read1", None) or stdout.read
        try:
            while not self._stopped:
                chunk = read_fn(65536)
                if not chunk:
                    break
                frames = parser.feed(chunk)
                if frames:
                    with self._frame_cond:
                        self._latest_jpeg = frames[-1]
                        self._frame_seq += len(frames)
                        self._frame_event.set()
                        self._frame_cond.notify_all()
        except Exception as exc:
            if not self._stopped:
                with self._frame_cond:
                    self._error = f"PipeWire reader error: {exc}"
                    self._frame_event.set()
                    self._frame_cond.notify_all()
        finally:
            if not self._stopped:
                rc = proc.poll()
                if rc is None:
                    try:
                        rc = proc.wait(timeout=0.5)
                    except Exception:
                        rc = None
                self._stderr_done.wait(timeout=0.5)
                stderr_text = self._get_stderr_tail()
                with self._frame_cond:
                    if self._error is None:
                        detail = stderr_text or f"exit code {rc}"
                        if self._latest_jpeg is None:
                            self._error = (
                                f"PipeWire stream ended before delivering a frame ({detail})"
                            )
                        else:
                            self._error = f"PipeWire stream ended unexpectedly ({detail})"
                    self._frame_event.set()
                    self._frame_cond.notify_all()

    def wait_for_frame(self, timeout: float = 3.0) -> bytes:
        """Wait up to ``timeout`` seconds for at least one JPEG frame."""
        with self._lock:
            if self._error is not None:
                raise PipeWireCaptureError(self._error)
            if self._latest_jpeg is not None:
                return self._latest_jpeg

        if not self._frame_event.wait(timeout=timeout):
            raise TimeoutError(f"Timed out after {timeout}s waiting for PipeWire frame")

        with self._lock:
            if self._error is not None:
                raise PipeWireCaptureError(self._error)
            if self._latest_jpeg is not None:
                return self._latest_jpeg
            raise PipeWireCaptureError("PipeWire capture stopped without delivering a frame")

    def get_latest_jpeg(self) -> bytes | None:
        """Return the latest complete JPEG frame bytes, or ``None`` if none yet."""
        with self._lock:
            return self._latest_jpeg

    @property
    def frame_seq(self) -> int:
        """Monotonic count of decoded JPEG frames received so far."""
        with self._lock:
            return self._frame_seq

    def get_latest_image(self, *, timeout: float = 3.0) -> Image.Image:
        """Return the latest frame decoded into a detached RGB ``PIL.Image.Image``."""
        with self._lock:
            if self._error is not None:
                raise PipeWireCaptureError(self._error)
            jpeg_bytes = self._latest_jpeg
        if jpeg_bytes is None:
            jpeg_bytes = self.wait_for_frame(timeout=timeout)
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            return img.convert("RGB")

    def get_fresh_image(self, *, after_seq: int, timeout: float = 0.5) -> Image.Image:
        """Wait up to ``timeout``s for a frame newer than ``after_seq``, falling back to latest."""
        with self._frame_cond:
            if self._error is not None:
                raise PipeWireCaptureError(self._error)
            if self._frame_seq <= after_seq and not self._stopped and self._error is None:
                self._frame_cond.wait_for(
                    lambda: self._frame_seq > after_seq or self._stopped or self._error is not None,
                    timeout=max(0.0, float(timeout)),
                )
            if self._error is not None:
                raise PipeWireCaptureError(self._error)
            jpeg_bytes = self._latest_jpeg
        if jpeg_bytes is None:
            jpeg_bytes = self.wait_for_frame(timeout=max(timeout, 1.0))
        with Image.open(io.BytesIO(jpeg_bytes)) as img:
            return img.convert("RGB")

    def stop(self) -> None:
        """Stop ``gst-launch-1.0``, reap the child process, and close ``pw_fd``."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            proc = self._proc
            thread = self._reader_thread
            stderr_thread = self._stderr_thread
            self._proc = None
            self._reader_thread = None
            self._stderr_thread = None
            self._frame_event.set()
            self._frame_cond.notify_all()

        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=2.0)
            except Exception:
                pass
            for pipe_name in ("stdout", "stderr"):
                pipe = getattr(proc, pipe_name, None)
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

        if thread is not None and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        if stderr_thread is not None and threading.current_thread() is not stderr_thread:
            stderr_thread.join(timeout=1.0)

        if self.close_fd_on_stop and not self._fd_closed:
            self._fd_closed = True
            try:
                os.close(self.pw_fd)
            except OSError:
                pass

    def __enter__(self) -> PipeWireFrameGrabber:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
