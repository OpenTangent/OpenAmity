import sounddevice as sd
import numpy as np
import threading
import queue
import wave
import tempfile
import os
import logging
from .events import Signal
from .settings_manager import SettingsManager
from google import genai
from google.genai import types

# Audio Configuration
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # 80ms


class AudioService:
    def __init__(self, agent_id=None):
        self.agent_id = agent_id
        self.transcription_finished = Signal()
        self.audio_prompt_ready = Signal()  # text, audio_path
        self.listening_started = Signal()
        self.listening_stopped = Signal()
        self.error_occurred = Signal()
        self.initialized = Signal()

        self.running = False
        self.audio_queue = queue.Queue()
        self.transcriber = None
        self.recording_thread = None
        self.abort_flag = False
        self.finish_flag = False
        self.last_modality_fidelity = None

    def start_initialization(self):
        threading.Thread(target=self._initialize_thread, daemon=True).start()

    def _initialize_thread(self):
        try:
            self.initialize()
            self.initialized.emit()
        except Exception as e:
            self.error_occurred.emit(f"Failed to initialize audio models: {e}")

    def initialize(self):
        try:
            self.settings = SettingsManager(agent_id=self.agent_id)
            self.api_key = self.settings.get_env("GEMINI_API_KEY")
            self.client = genai.Client(
                api_key=self.api_key) if self.api_key else None
            logging.info("Audio service initialized.")
        except Exception as e:
            self.error_occurred.emit(f"Failed to initialize audio models: {e}")

    def start_listening(self):
        """Manually trigger recording."""
        if self.running:
            return
        self.running = True
        self.abort_flag = False
        self.finish_flag = False
        self.recording_thread = threading.Thread(
            target=self._record_loop, daemon=True)
        self.recording_thread.start()

    def finish_listening(self):
        """Finish recording immediately and process the collected audio."""
        self.finish_flag = True

    def stop_listening(self):
        """Cancel/Abort the current recording."""
        self.abort_flag = True
        self.running = False

    def _audio_callback(self, indata, frames, time, status):
        if status:
            logging.warning(f"Audio callback status: {status}")
        self.audio_queue.put(indata.copy().flatten())

    def _record_loop(self):
        logging.debug("Starting recording session...")
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, blocksize=CHUNK_SIZE, channels=1, dtype='int16', callback=self._audio_callback):
                # Clear queue before starting
                while not self.audio_queue.empty():
                    self.audio_queue.get()

                self._record_and_transcribe()
        except Exception as e:
            logging.error(f"Audio recording stream error: {e}", exc_info=True)
            self.error_occurred.emit(f"Audio recording failed: {e}")
        finally:
            self.running = False
            logging.debug("Recording session finished.")

    def _record_and_transcribe(self):
        self.listening_started.emit()
        logging.debug("Recording command...")

        frames = []
        silence_frames = 0
        max_recording_time = self.settings.get(
            "core.audio.max-recording-time", 60)
        silence_timeout = self.settings.get("core.audio.silence-timeout", 3.0)
        max_chunks = int(max_recording_time * SAMPLE_RATE / CHUNK_SIZE)
        silence_threshold_chunks = int(
            silence_timeout * SAMPLE_RATE / CHUNK_SIZE)
        energy_threshold = 0.005

        for _ in range(max_chunks):
            if self.abort_flag:
                logging.info("Recording aborted by user.")
                self.listening_stopped.emit()
                return

            if self.finish_flag:
                logging.info("Recording finished by user.")
                break

            try:
                data = self.audio_queue.get(timeout=1.0)
                frames.append(data)

                # Check for silence using normalized float32
                audio_float32 = data.astype(np.float32) / 32768.0
                rms = np.sqrt(np.mean(audio_float32**2))

                if rms < energy_threshold:
                    silence_frames += 1
                else:
                    silence_frames = 0

                if silence_frames > silence_threshold_chunks:
                    logging.debug("Silence detected, stopping recording.")
                    break
            except queue.Empty:
                break

        if self.abort_flag:
            self.listening_stopped.emit()
            return

        self.listening_stopped.emit()

        if not frames:
            logging.info("No audio recorded.")
            self.audio_prompt_ready.emit("", None)
            return

        logging.debug("Processing recorded audio...")
        try:
            # Save audio to wav file
            audio_data_int16 = np.concatenate(frames)
            temp_fd, temp_wav = tempfile.mkstemp(suffix=".wav")
            os.close(temp_fd)
            try:
                os.chmod(temp_wav, 0o600)
            except OSError:
                pass
            _emitted_wav = False
            with wave.open(temp_wav, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_data_int16.tobytes())

            is_low_token = self.settings.get("core.low-token-mode", False)

            if is_low_token:
                from .local_stt import LocalSTT
                text = LocalSTT().transcribe(temp_wav)
                if not text or text.startswith("Failed") or text.startswith("[Transcription Failed"):
                    raise Exception(f"Local STT error: {text}")
                text = self._correct_phonetic_errors(text)
                self.last_modality_fidelity = LocalSTT.build_fidelity_record(
                    temp_wav,
                    channel="LOCAL_GUI",
                    reason="low_token_mode",
                )
                logging.info(f"Local STT transcription result: '{text}'")
                if text and not self.abort_flag:
                    self.transcription_finished.emit(text)
                    self.audio_prompt_ready.emit(text, temp_wav); _emitted_wav = True
            else:
                from .perception import ModalityFidelityRecord
                self.last_modality_fidelity = ModalityFidelityRecord(
                    input_type="audio",
                    channel="LOCAL_GUI",
                    ingestion_mode="native_multimodal",
                    engine="native",
                    prosody_preserved=True,
                    filename=os.path.basename(temp_wav),
                )
                logging.info(f"Direct multimodal audio ready at '{temp_wav}'. Emitting audio prompt.")
                if not self.abort_flag:
                    self.audio_prompt_ready.emit("[Voice Message]", temp_wav); _emitted_wav = True

        except Exception as e:
            logging.error(f"Audio processing failed: {e}", exc_info=True)
            self.error_occurred.emit(f"Audio processing failed: {e}")
        finally:
            if 'temp_wav' in locals() and temp_wav and not locals().get('_emitted_wav', False):
                try:
                    if os.path.exists(temp_wav):
                        os.remove(temp_wav)
                except OSError:
                    pass

    def _correct_phonetic_errors(self, text: str) -> str:
        """Fixes common phonetic misinterpretations by the tiny model."""
        corrections = {

            r"\bAndrew's\b": "Andrew",  # Sometimes adds possessive
        }
        import re
        for pattern, replacement in corrections.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return text
