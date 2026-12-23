"""Text-to-Speech platform for Gemini Live."""

import asyncio
import io
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing, suppress
from typing import Any
import wave

from homeassistant.components.tts import (
    ATTR_PREFERRED_FORMAT,
    ATTR_PREFERRED_SAMPLE_BYTES,
    ATTR_PREFERRED_SAMPLE_CHANNELS,
    ATTR_PREFERRED_SAMPLE_RATE,
    TextToSpeechEntity,
    TtsAudioType,
)
from homeassistant.components.tts.entity import TTSAudioRequest, TTSAudioResponse
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .compat import supports_tts_interruption
from .const import (
    CONF_PROVIDER,
    CONF_SUPPORT_BARGE_IN,
    DOMAIN,
    GEMINI_LIVE_LISTEN_TOKEN_PREFIX,
    GEMINI_TTS_ENTITY_ID_KEY,
    GEMINI_TURN_STORE_KEY,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_QWEN,
    PROVIDER_NOVA,
    PROVIDER_ELEVENLABS,
    ELEVENLABS_SUPPORTED_LANGUAGES,
    QWEN_SUPPORTED_LANGUAGES,
    NOVA_SUPPORTED_LANGUAGES,
    SUPPORTED_LANGUAGES,
)
from .external_speaker import wav_duration_seconds
from .runtime import AudioStream
from .utils import pcm_to_wav, streaming_wav_header

# Live providers produce 24 kHz, 16-bit mono PCM.
NATIVE_AUDIO_SAMPLE_RATE = 24000

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Gemini Live TTS platform."""
    config = {**config_entry.data, **config_entry.options}
    provider = config.get(CONF_PROVIDER, PROVIDER_GEMINI)
    entity_class = {
        PROVIDER_OPENAI: GPTRealtimeTTS,
        PROVIDER_QWEN: QwenRealtimeTTS,
        PROVIDER_NOVA: NovaBedrockTTS,
        PROVIDER_ELEVENLABS: ElevenLabsAgentsTTS,
    }.get(provider, GeminiLiveTTS)
    async_add_entities([entity_class(config_entry)])


class GeminiLiveTTS(TextToSpeechEntity):
    """Gemini Live TTS Entity.

    This entity does NOT synthesise audio itself. Instead, it retrieves or
    streams the native audio from the Gemini Live turn handled by the STT
    stage of the same pipeline run.

    The conversation text is always delivered via the
    `gemini_live_conversation_entry` event fired by conversation.py. If no
    cached audio is available, a short silence lets the pipeline complete
    cleanly.
    """

    _attr_should_poll = False
    integration_domain = DOMAIN
    integration_name = "Gemini Live"
    turn_store_key = GEMINI_TURN_STORE_KEY
    supported_language_codes = SUPPORTED_LANGUAGES

    def __init__(self, entry: ConfigEntry) -> None:
        """Initialize the TTS entity."""
        self.entry = entry
        config = {**entry.data, **entry.options}
        self._support_barge_in = bool(
            config.get(CONF_SUPPORT_BARGE_IN, False)
        ) and supports_tts_interruption()
        # Must match the STT stream: see native_rate_output in stt.py.
        self._native_rate_output = not self._support_barge_in
        self._attr_name = self.integration_name
        self._attr_unique_id = f"{entry.entry_id}_tts"

    async def async_added_to_hass(self) -> None:
        """Register this TTS entity ID for external speaker delivery."""
        await super().async_added_to_hass()
        entry_data = self.hass.data.get(self.integration_domain, {}).get(
            self.entry.entry_id
        )
        if entry_data is not None and self.entity_id:
            entry_data[GEMINI_TTS_ENTITY_ID_KEY] = self.entity_id

    async def async_will_remove_from_hass(self) -> None:
        """Unregister this TTS entity ID on unload/removal."""
        entry_data = self.hass.data.get(self.integration_domain, {}).get(
            self.entry.entry_id
        )
        if (
            entry_data is not None
            and entry_data.get(GEMINI_TTS_ENTITY_ID_KEY) == self.entity_id
        ):
            entry_data.pop(GEMINI_TTS_ENTITY_ID_KEY, None)
        await super().async_will_remove_from_hass()

    @property
    def default_language(self) -> str:
        """Return the default language."""
        return "en"

    @property
    def supported_languages(self) -> list[str]:
        """Return supported languages."""
        return self.supported_language_codes

    @property
    def supported_options(self) -> list[str]:
        """Return supported options."""
        return [
            ATTR_PREFERRED_FORMAT,
            ATTR_PREFERRED_SAMPLE_RATE,
            ATTR_PREFERRED_SAMPLE_CHANNELS,
            ATTR_PREFERRED_SAMPLE_BYTES,
        ]

    @property
    def supports_audio_interrupt(self) -> bool:
        """Use Core's uncached, single-consumer stream when barge-in is enabled."""
        return self._support_barge_in

    @property
    def default_options(self) -> dict[str, Any]:
        """Use the native WAV format for interruptible playback."""
        return {ATTR_PREFERRED_FORMAT: "wav"} if self._support_barge_in else {}

    async def async_get_tts_audio(
        self,
        message: str,
        language: str,
        options: dict[str, Any] | None = None,
    ) -> TtsAudioType:
        """Retrieve the cached audio response from hass.data."""
        if message.startswith(GEMINI_LIVE_LISTEN_TOKEN_PREFIX):
            return "wav", self._get_short_silence_wav()
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        turn_store = entry_data[self.turn_store_key]
        if hasattr(turn_store, "take_audio_with_tracker"):
            audio, tracker = turn_store.take_audio_with_tracker(message)
        else:
            audio, tracker = turn_store.take_audio(message), None
        _LOGGER.debug(
            "TTS: async_get_tts_audio called | message=%r | matched_audio=%s",
            message[:80] if message else "(none)",
            len(audio) if isinstance(audio, bytes) else type(audio).__name__,
        )
        if isinstance(audio, bytes):
            if tracker is not None:
                tracker.mark_started()
                tracker.set_duration(wav_duration_seconds(audio))
                tracker.mark_finished()
            return "wav", audio

        _LOGGER.debug(
            "TTS: No cached audio found; returning silence so the pipeline can finish."
        )

        return "wav", self._get_dummy_wav()

    async def async_stream_tts_audio(
        self,
        request: TTSAudioRequest,
    ) -> TTSAudioResponse:
        """Stream the live model's native audio response as it arrives."""
        if self._support_barge_in:
            native_options = {
                ATTR_PREFERRED_FORMAT: "wav",
                ATTR_PREFERRED_SAMPLE_RATE: 16000,
                ATTR_PREFERRED_SAMPLE_CHANNELS: 1,
                ATTR_PREFERRED_SAMPLE_BYTES: 2,
            }
            for option, native_value in native_options.items():
                value = request.options.get(option, native_value)
                if str(value) != str(native_value):
                    raise HomeAssistantError(
                        "Barge-in requires 16 kHz, mono, 16-bit PCM WAV playback"
                    )
        entry_data = self.hass.data[self.integration_domain][self.entry.entry_id]
        turn_store = entry_data[self.turn_store_key]
        try:
            initial_text = await anext(request.message_gen)
        except StopAsyncIteration:
            initial_text = ""

        def _short_silence_response() -> TTSAudioResponse:
            short_wav = self._get_short_silence_wav()

            async def short_silence_gen() -> AsyncGenerator[bytes]:
                if self._support_barge_in:
                    with wave.open(io.BytesIO(short_wav), "rb") as wav:
                        header = streaming_wav_header(wav.getframerate())
                        pcm = wav.readframes(wav.getnframes())
                    yield header
                    yield pcm
                    return
                yield short_wav

            return TTSAudioResponse("wav", short_silence_gen())

        if initial_text.startswith(GEMINI_LIVE_LISTEN_TOKEN_PREFIX):
            try:
                async for _chunk in request.message_gen:
                    pass
            except Exception:  # noqa: BLE001
                _LOGGER.debug("TTS listen-token message drain stopped early", exc_info=True)
            return _short_silence_response()

        if hasattr(turn_store, "take_streaming_audio_with_tracker"):
            audio, tracker = turn_store.take_streaming_audio_with_tracker(initial_text)
        else:
            audio, tracker = turn_store.take_streaming_audio(initial_text), None
        message = initial_text

        if audio is None:
            message += "".join([chunk async for chunk in request.message_gen])
            if message.startswith(GEMINI_LIVE_LISTEN_TOKEN_PREFIX):
                return _short_silence_response()
            if hasattr(turn_store, "take_audio_with_tracker"):
                audio, tracker = turn_store.take_audio_with_tracker(message)
            else:
                audio, tracker = turn_store.take_audio(message), None

        async def data_gen() -> AsyncGenerator[bytes]:
            if isinstance(audio, AudioStream):

                async def drain_message_stream() -> None:
                    try:
                        async for _chunk in request.message_gen:
                            pass
                    except Exception:  # noqa: BLE001
                        _LOGGER.debug(
                            "TTS message drain stopped early", exc_info=True
                        )

                drain_task = asyncio.create_task(drain_message_stream())
                unsubscribe_interrupt = None
                if (
                    self._support_barge_in
                    and (
                        on_audio_interrupt := getattr(
                            request, "on_audio_interrupt", None
                        )
                    )
                    is not None
                ):
                    unsubscribe_interrupt = audio.subscribe_interrupt(
                        on_audio_interrupt
                    )
                stream_sample_rate = audio.sample_rate or (
                    NATIVE_AUDIO_SAMPLE_RATE if self._native_rate_output else 16000
                )
                try:
                    if tracker is not None:
                        tracker.mark_started()
                    yield streaming_wav_header(stream_sample_rate)
                    async with aclosing(audio.async_chunks()) as chunks:
                        async for chunk in chunks:
                            if tracker is not None:
                                tracker.add_pcm_bytes(len(chunk), stream_sample_rate)
                            yield chunk
                finally:
                    if tracker is not None:
                        tracker.mark_finished()
                    if unsubscribe_interrupt is not None:
                        unsubscribe_interrupt()
                    drain_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await drain_task
                return
            buffered_audio = audio or self._get_dummy_wav()
            if tracker is not None:
                tracker.mark_started()
                tracker.set_duration(wav_duration_seconds(buffered_audio))
            try:
                if self._support_barge_in:
                    with wave.open(io.BytesIO(buffered_audio), "rb") as wav:
                        header = streaming_wav_header(wav.getframerate())
                        pcm = wav.readframes(wav.getnframes())
                    yield header
                    yield pcm
                    return
                yield buffered_audio
            finally:
                if tracker is not None:
                    tracker.mark_finished()

        _LOGGER.debug(
            "TTS: async_stream_tts_audio called | message=%r | streaming=%s",
            message[:80] if message else "(none)",
            isinstance(audio, AudioStream),
        )
        return TTSAudioResponse("wav", data_gen())

    def _get_dummy_wav(self) -> bytes:
        """Return 1 second of silence as 16kHz mono 16-bit PCM WAV."""
        # 16000 samples/sec * 2 bytes/sample * 1 sec = 32000 bytes of zero
        pcm_data = b"\x00" * 32000
        return pcm_to_wav(pcm_data, 16000)

    def _get_short_silence_wav(self) -> bytes:
        """Return 50 ms of silence as 16kHz mono 16-bit PCM WAV."""
        # 16000 samples/sec * 2 bytes/sample * 0.05 sec = 1600 bytes of zero
        return pcm_to_wav(b"\x00" * 1600, 16000)


class GPTRealtimeTTS(GeminiLiveTTS):
    """Play native audio produced by the GPT Realtime turn."""

    integration_name = "GPT Realtime"


class QwenRealtimeTTS(GeminiLiveTTS):
    """Play the native 24 kHz Qwen audio using the shared TTS handoff."""

    integration_name = "Qwen Realtime"

    supported_language_codes = QWEN_SUPPORTED_LANGUAGES


class NovaBedrockTTS(GeminiLiveTTS):
    """Play native Amazon Nova Sonic audio using the shared TTS handoff."""

    integration_name = "Amazon Nova Sonic"
    supported_language_codes = NOVA_SUPPORTED_LANGUAGES


class ElevenLabsAgentsTTS(GeminiLiveTTS):
    """Play the ElevenLabs agent's 24 kHz voice using the shared TTS handoff."""

    integration_name = "ElevenLabs Agents"

    supported_language_codes = ELEVENLABS_SUPPORTED_LANGUAGES
