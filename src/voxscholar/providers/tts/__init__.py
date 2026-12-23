"""Text-to-speech provider implementations."""

from voxscholar.providers.tts.kokoro import KokoroTTSProvider
from voxscholar.providers.tts.mock import MockTTSProvider

__all__ = ["KokoroTTSProvider", "MockTTSProvider"]
