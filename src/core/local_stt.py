import os
import sys
import types
import logging
import threading
import subprocess
import numpy as np


def _ensure_faster_whisper_av_stub() -> None:
    """Provides a lightweight stub for PyAV ('av') when PyAV is stripped (e.g. in the
    optimized Flatpak build). Because LocalSTT decodes audio via system FFmpeg into a
    NumPy array, faster_whisper never invokes PyAV at runtime, but faster_whisper.audio
    still executes 'import av' at module import time."""
    if "av" not in sys.modules:
        try:
            import av  # noqa: F401
        except ImportError:
            av_stub = types.ModuleType("av")
            av_stub.__spec__ = None
            sys.modules["av"] = av_stub


_ensure_faster_whisper_av_stub()
try:
    from faster_whisper import WhisperModel
except ImportError as _fw_err:
    WhisperModel = None
    logging.getLogger(__name__).warning(f"faster_whisper could not be imported: {_fw_err}")

# Suppress Hugging Face Hub unauthenticated warnings
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


class LocalSTT:
    _instance = None
    _lock = threading.Lock()
    engine_id = "faster-whisper/tiny.en"
    model_name = "tiny.en"

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(LocalSTT, cls).__new__(cls)
                    cls._instance.model = None
                    cls._instance.initial_prompt = "This recording explores the local colour and how we organise our town centres. It involves travelling and analysing behaviour."
        return cls._instance

    @classmethod
    def build_fidelity_record(
        cls,
        audio_path: str = "",
        *,
        channel: str = "LOCAL_GUI",
        reason: str = "local_stt_fallback",
    ):
        """Returns a canonical Step 6 `ModalityFidelityRecord` for LocalSTT transcription."""
        from core.perception import ModalityFidelityRecord
        return ModalityFidelityRecord(
            input_type="audio",
            channel=str(channel or "LOCAL_GUI"),
            ingestion_mode="local_stt_fallback",
            engine=cls.engine_id,
            prosody_preserved=False,
            filename=os.path.basename(audio_path) if audio_path else "",
            reason=str(reason or ""),
        )

    def _get_model(self, status_callback=None):
        if self.model is not None:
            return self.model

        with self._lock:
            if self.model is None:
                if WhisperModel is None:
                    raise RuntimeError("faster-whisper is not available in this environment.")

                from config import paths
                try:
                    import fcntl
                except ImportError:
                    fcntl = None

                cache_root = paths.get_app_cache_dir()
                os.makedirs(cache_root, exist_ok=True)
                lock_path = os.path.join(cache_root, ".whisper_download.lock")
                lock_fd = None
                try:
                    if fcntl is not None:
                        lock_fd = open(lock_path, "w")
                        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)

                    candidate_caches = [
                        os.path.join(cache_root, "huggingface", "hub"),
                        os.path.expanduser("~/.cache/huggingface/hub"),
                    ]
                    has_cache = False
                    for hf_cache in candidate_caches:
                        if os.path.exists(hf_cache):
                            try:
                                for item in os.listdir(hf_cache):
                                    if "tiny.en" in item or "whisper-tiny.en" in item:
                                        has_cache = True
                                        break
                            except Exception:
                                pass
                        if has_cache:
                            break

                    if not has_cache:
                        logging.info("Downloading faster-whisper (tiny.en) model for the first time...")
                        if status_callback:
                            try:
                                status_callback("[System: Downloading local speech recognition model (one-time setup)...]")
                            except Exception:
                                pass
                    else:
                        logging.info("Initializing faster-whisper (tiny.en) from cache...")

                    self.model = WhisperModel(
                        "tiny.en", device="cpu", compute_type="int8")
                    logging.info("faster-whisper loaded.")
                finally:
                    if lock_fd is not None:
                        try:
                            if fcntl is not None:
                                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
                            lock_fd.close()
                        except Exception:
                            pass
        return self.model

    MAX_AUDIO_FILE_BYTES = 100 * 1024 * 1024  # 100 MiB input guard (WS3-13)
    MAX_DECODED_PCM_BYTES = 128 * 1024 * 1024  # ~1.1h @ 16kHz mono s16le

    @staticmethod
    def _decode_audio_ffmpeg(audio_path: str) -> np.ndarray:
        """Decodes audio using system ffmpeg into a 16kHz mono float32 numpy array,
        completely bypassing PyAV (av + av.libs)."""
        if os.path.exists(audio_path) and os.path.getsize(audio_path) > LocalSTT.MAX_AUDIO_FILE_BYTES:
            raise ValueError(f"Audio file exceeds {LocalSTT.MAX_AUDIO_FILE_BYTES} byte limit.")
        cmd = [
            "ffmpeg", "-nostdin", "-threads", "0",
            "-protocol_whitelist", "file,pipe",
            "-i", audio_path,
            "-f", "s16le",
            "-ac", "1",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-t", "3600",
            "-"
        ]
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60
        )
        if len(res.stdout) > LocalSTT.MAX_DECODED_PCM_BYTES:
            raise ValueError("Decoded PCM audio exceeds safety memory ceiling.")
        return np.frombuffer(res.stdout, np.int16).astype(np.float32) / 32768.0

    def transcribe(self, audio_path: str, status_callback=None) -> str:
        """Transcribes the audio at audio_path using faster-whisper."""
        try:
            if not audio_path or not os.path.exists(audio_path) or not os.path.isfile(audio_path):
                return f"[Transcription Failed: File not found or not a valid file: {audio_path}]"

            file_size = os.path.getsize(audio_path)
            if file_size < 32:
                return f"[Transcription Failed: Audio file {audio_path} is too small or truncated ({file_size} bytes)]"
            if file_size > self.MAX_AUDIO_FILE_BYTES:
                return f"[Transcription Failed: Audio file exceeds size limit ({file_size} bytes)]"

            # Attempt FFmpeg PCM decode to bypass PyAV entirely
            try:
                audio_input = self._decode_audio_ffmpeg(audio_path)
            except Exception as e:
                logging.debug(f"LocalSTT: FFmpeg decode failed ({e}), passing path directly: {audio_path}")
                audio_input = audio_path

            model = self._get_model(status_callback=status_callback)
            logging.debug(f"Local STT transcribing: {audio_path}")

            segments, info = model.transcribe(
                audio_input,
                initial_prompt=self.initial_prompt
            )

            text = " ".join([segment.text for segment in segments]).strip()
            logging.info(f"Local Transcription result: '{text}'")

            if not text:
                return "[Transcription empty]"

            return text
        except Exception as e:
            logging.error(f"Local Transcription failed: {e}", exc_info=True)
            return f"[Transcription Failed: {e}]"

    def is_available(self, settings=None) -> bool:
        """Returns True when faster-whisper is importable in this runtime."""
        _ensure_faster_whisper_av_stub()
        return WhisperModel is not None


def get_active_stt_worker(agent_id=None, settings=None, engram_manager=None):
    """Resolves the active Pillar 3 STT worker (`core.stt.provider`, default `faster_whisper_stt`)."""
    from core.base_voice_worker import VoiceWorkerRegistry
    registry = VoiceWorkerRegistry(engram_manager=engram_manager)
    return registry.create_stt_worker(
        provider_id=None,
        agent_id=agent_id,
        settings_manager=settings,
    )

