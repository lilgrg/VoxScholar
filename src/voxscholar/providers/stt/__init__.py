"""Speech-to-text provider implementations."""

from voxscholar.providers.stt.faster_whisper import FasterWhisperSTTProvider
from voxscholar.providers.stt.mock import MockSTTProvider

__all__ = ["FasterWhisperSTTProvider", "MockSTTProvider"]
