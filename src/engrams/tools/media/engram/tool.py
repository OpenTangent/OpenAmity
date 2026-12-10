import os
import logging
import datetime
from io import BytesIO
from typing import List, Dict, Any
from core.cerebrum import Tool
from core.base_media_worker import MediaWorkerRegistry
from core.base_voice_worker import VoiceWorkerRegistry
from config.paths import get_agent_data_dir, get_generated_media_dir
from core.cache_manager import CacheManager
from google import genai
from PIL import Image
from core.media_type import detect_mime_type



class MediaSkill(Tool):
    name = "Media"
    icon = "🖼️"
    color = "#FF69B4"
    async_commands = []
    sleep_exempt = False
    required_capabilities = ('filesystem_agent', 'credentials')
    description = "Allows the agent to explicitly read and append media files from the local file system, generate images using a model, and transcribe audio files using speech-to-text."
    commands = ["read", "generate", "transcribe_audio"]

    def get_tool_declarations(self) -> List[Dict[str, Any]]:
        decls = [
            {
                "name": "Media_read",
                "description": "Load a local image, audio file, or PDF into multimodal context.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "file_path": {
                            "type": "STRING",
                            "description": "Absolute file path."
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "Media_transcribe_audio",
                "description": "Transcribe an audio file to text via local STT (fallback if native audio fails).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "file_path": {
                            "type": "STRING",
                            "description": "Absolute audio path."
                        }
                    },
                    "required": ["file_path"]
                }
            }
        ]
        if not self.is_low_token_mode():
            decls.insert(1, {
                "name": "Media_generate",
                "description": "Generate an image into a temporary 24-hour cache (copy keepers to ~/Pictures/<YourName>/ or share before expiry).",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "prompt": {
                            "type": "STRING",
                            "description": "Image description."
                        }
                    },
                    "required": ["prompt"]
                }
            })
        return decls

    def _save_generated_image(self, image: Image.Image) -> Dict[str, Any]:
        if not (self.orchestrator and getattr(self.orchestrator, 'agent_id', None)):
            return {"result": "Error: agent_id is required to generate media."}

        save_dir = get_generated_media_dir(self.orchestrator.agent_id)
        os.makedirs(save_dir, exist_ok=True)

        # Automatically prune files older than 24 hours
        try:
            CacheManager.clear_expired(save_dir, max_age_days=1.0)
        except Exception as e:
            logging.warning(f"Failed to clear expired media cache: {e}")

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(save_dir, f"generated_image_{timestamp}.jpg")
        image.save(file_path, format="JPEG")

        return {
            "result": (
                f"Successfully generated and saved image to cache at {file_path}. "
                "Note: Generated images are temporary and will be deleted after 24 hours. "
                "Be sure to use the image (save to permanent user storage, send via social tools, or upload) before it expires."
            ),
            "media": [file_path]
        }

    def execute(self, command: str, *args, **kwargs) -> Any:
        if self.orchestrator and getattr(self.orchestrator, 'agent_id', None):
            try:
                save_dir = get_generated_media_dir(self.orchestrator.agent_id)
                CacheManager.clear_expired(save_dir, max_age_days=1.0)
            except Exception as e:
                logging.debug(f"MediaSkill: Failed to prune expired media cache: {e}")

        is_low_token = self.orchestrator.settings_manager.get(
            "core.low-token-mode", False) if hasattr(self, 'orchestrator') and self.orchestrator else False

        if command == "generate":
            if is_low_token:
                return {"result": "Error: Media_generate is disabled when Low Token Mode is active."}

            prompt = kwargs.get("prompt")
            if not prompt:
                return {"result": "Error: Missing prompt parameter."}

            settings = self.orchestrator.settings_manager if self.orchestrator else None
            image_provider = settings.get("core.media.image-provider") if settings else None
            if not image_provider:
                return {
                    "result": "Error: An image generation provider has not been set up. Please select an image provider (Gemini or OpenRouter) and configure an API key in the Media Provider settings."
                }

            agent_id = getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
            engram_manager = getattr(self.orchestrator, "engram_manager", None) if self.orchestrator else None
            # Only pass a real EngramManager (guard against MagicMock orchestrators in unit tests)
            from core.engram_manager import EngramManager
            if not isinstance(engram_manager, EngramManager):
                engram_manager = None

            registry = MediaWorkerRegistry(engram_manager=engram_manager)
            worker = registry.create_worker(
                image_provider,
                agent_id=agent_id,
                settings_manager=settings,
            )
            if worker is None:
                return {
                    "result": f"Error: An image generation provider has not been set up (unsupported provider: {image_provider})."
                }

            if not worker.is_available(settings):
                display = getattr(worker, "display_name", "") or str(image_provider)
                return {
                    "result": f"Error: An image generation provider has not been set up (no API key configured for {display}). Please add an API key in the Media Provider settings."
                }

            try:
                media_result = worker.generate_image(prompt, settings)
                image = media_result.to_pil_image()
                return self._save_generated_image(image)
            except Exception as e:
                err_msg = str(e)
                if err_msg.startswith("Error"):
                    return {"result": err_msg}
                return {"result": f"Error: {err_msg}"}

        if command == "transcribe_audio":
            file_path = kwargs.get("file_path") or (args[0] if args else None)
            if not file_path:
                return {"result": "Error: Missing file_path parameter."}

            exp_path = os.path.expanduser(file_path)

            if not os.path.exists(exp_path):
                return {"result": f"Error: File not found at {exp_path}"}

            if not os.path.isfile(exp_path):
                return {"result": f"Error: {exp_path} is not a file."}

            file_size = os.path.getsize(exp_path)
            if file_size == 0:
                return {"result": f"Error: Audio file at {exp_path} is empty (0 bytes)."}

            mime_type = detect_mime_type(exp_path)
            ext = os.path.splitext(exp_path)[1].lower()
            valid_audio_exts = {".wav", ".mp3", ".ogg", ".opus", ".m4a", ".flac", ".aac", ".wma"}
            if not ((mime_type and mime_type.startswith("audio/")) or ext in valid_audio_exts):
                return {"result": f"Error: {exp_path} does not appear to be an audio file (mime: {mime_type}, ext: {ext})."}

            try:
                settings = self.orchestrator.settings_manager if self.orchestrator else None
                agent_id = getattr(self.orchestrator, "agent_id", None) if self.orchestrator else None
                engram_manager = getattr(self.orchestrator, "engram_manager", None) if self.orchestrator else None
                from core.engram_manager import EngramManager
                if not isinstance(engram_manager, EngramManager):
                    engram_manager = None
                voice_registry = VoiceWorkerRegistry(engram_manager=engram_manager)
                stt_worker = voice_registry.create_stt_worker(
                    provider_id=None,
                    agent_id=agent_id,
                    settings_manager=settings,
                )
                transcription = stt_worker.transcribe(exp_path)
                return {"result": f"Audio Transcription ({os.path.basename(exp_path)}):\n{transcription}"}
            except Exception as e:
                logging.error(f"Media_transcribe_audio error: {e}", exc_info=True)
                return {"result": f"Error transcribing audio: {e}"}

        if command != "read":
            return {"result": f"Unknown command: {command}"}

        file_path = kwargs.get("file_path")
        if not file_path:
            return {"result": "Error: Missing file_path parameter."}

        exp_path = os.path.expanduser(file_path)

        if not os.path.exists(exp_path):
            return {"result": f"Error: File not found at {exp_path}"}

        if not os.path.isfile(exp_path):
            return {"result": f"Error: {exp_path} is not a file."}

        mime_type = detect_mime_type(exp_path)
        if not mime_type or not (mime_type.startswith('image/') or mime_type.startswith('audio/') or mime_type.startswith('video/') or mime_type == 'application/pdf'):
            return {"result": f"Error: {exp_path} does not appear to be a supported media type (mime: {mime_type})."}

        return {
            "result": f"Successfully attached media file: {exp_path}",
            "media": [exp_path]
        }
