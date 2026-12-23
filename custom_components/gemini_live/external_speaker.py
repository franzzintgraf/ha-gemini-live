"""Multi-satellite external speaker routing and playback-aware follow-up helpers."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import io
import logging
import re
import time
from typing import Any
from urllib.parse import quote
from uuid import uuid4
import wave

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .const import (
    CONF_EMIT_PLAYBACK_EVENTS,
    CONF_EXTERNAL_SPEAKER_ROUTES,
    CONF_FOLLOW_UP_ACTION,
    CONF_FOLLOW_UP_PREANNOUNCE,
    CONF_MEDIA_PLAYER_ENTITY_ID,
    CONF_PLAYBACK_BUFFER,
    CONF_PRE_BUFFER,
    CONF_SATELLITE_ENTITY_ID,
    DEFAULT_EMIT_PLAYBACK_EVENTS,
    DEFAULT_PLAYBACK_BUFFER,
    DEFAULT_PRE_BUFFER,
    EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED,
    EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED,
    GEMINI_LIVE_LISTEN_TOKEN_PREFIX,
    MAX_PLAYBACK_BUFFER,
    MAX_PRE_BUFFER,
    MIN_PLAYBACK_BUFFER,
    MIN_PRE_BUFFER,
)
from .runtime import AudioStream, LiveSessionManager, TurnStore
from .utils import pcm_to_wav

_LOGGER = logging.getLogger(__name__)
_ACTION_RE = re.compile(r"[a-z0-9_]+\.[a-z0-9_]+")


def validate_follow_up_action(action: str) -> str:
    """Validate and normalize an optional Home Assistant service action name."""
    cleaned = (action or "").strip()
    if not cleaned:
        return ""
    if not _ACTION_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Home Assistant service action: {cleaned!r}")
    return cleaned


def _clamp_playback_buffer(value: Any) -> float:
    """Convert and clamp a playback buffer duration in seconds."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_PLAYBACK_BUFFER
    return max(MIN_PLAYBACK_BUFFER, min(MAX_PLAYBACK_BUFFER, seconds))


def _clamp_pre_buffer(value: Any) -> float:
    """Convert and clamp an audio pre-buffer duration in seconds."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_PRE_BUFFER
    return max(MIN_PRE_BUFFER, min(MAX_PRE_BUFFER, seconds))


@dataclass(frozen=True, slots=True)
class ExternalSpeakerRoute:
    """Mapping from one Assist satellite to an external media player."""

    satellite_entity_id: str
    media_player_entity_id: str
    playback_buffer: float = DEFAULT_PLAYBACK_BUFFER
    follow_up_action: str = ""
    follow_up_preannounce: bool = False
    emit_playback_events: bool = DEFAULT_EMIT_PLAYBACK_EVENTS
    pre_buffer: float = DEFAULT_PRE_BUFFER

    def to_dict(self) -> dict[str, Any]:
        """Serialize the route for config entry storage."""
        return {
            CONF_SATELLITE_ENTITY_ID: self.satellite_entity_id,
            CONF_MEDIA_PLAYER_ENTITY_ID: self.media_player_entity_id,
            CONF_PLAYBACK_BUFFER: self.playback_buffer,
            CONF_FOLLOW_UP_ACTION: self.follow_up_action,
            CONF_FOLLOW_UP_PREANNOUNCE: self.follow_up_preannounce,
            CONF_EMIT_PLAYBACK_EVENTS: self.emit_playback_events,
            CONF_PRE_BUFFER: self.pre_buffer,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExternalSpeakerRoute | None:
        """Parse one stored route mapping, returning None if invalid."""
        if not isinstance(data, Mapping):
            return None
        satellite_id = str(data.get(CONF_SATELLITE_ENTITY_ID, "")).strip()
        media_player_id = str(data.get(CONF_MEDIA_PLAYER_ENTITY_ID, "")).strip()
        if not satellite_id or not media_player_id:
            return None
        raw_action = data.get(CONF_FOLLOW_UP_ACTION, "")
        try:
            follow_up_action = validate_follow_up_action(
                raw_action if isinstance(raw_action, str) else ""
            )
        except ValueError:
            _LOGGER.warning(
                "Ignoring invalid follow_up_action %r for satellite %s",
                raw_action,
                satellite_id,
            )
            follow_up_action = ""
        return cls(
            satellite_entity_id=satellite_id,
            media_player_entity_id=media_player_id,
            playback_buffer=_clamp_playback_buffer(
                data.get(CONF_PLAYBACK_BUFFER, DEFAULT_PLAYBACK_BUFFER)
            ),
            follow_up_action=follow_up_action,
            follow_up_preannounce=bool(data.get(CONF_FOLLOW_UP_PREANNOUNCE, False)),
            emit_playback_events=bool(
                data.get(CONF_EMIT_PLAYBACK_EVENTS, DEFAULT_EMIT_PLAYBACK_EVENTS)
            ),
            pre_buffer=_clamp_pre_buffer(
                data.get(CONF_PRE_BUFFER, DEFAULT_PRE_BUFFER)
            ),
        )


def parse_external_speaker_routes(raw: Any) -> list[ExternalSpeakerRoute]:
    """Parse and deduplicate routes by satellite_entity_id (last entry wins)."""
    if not isinstance(raw, list):
        return []
    by_satellite: dict[str, ExternalSpeakerRoute] = {}
    for item in raw:
        route = ExternalSpeakerRoute.from_dict(item)
        if route is None:
            continue
        if route.satellite_entity_id in by_satellite:
            del by_satellite[route.satellite_entity_id]
        by_satellite[route.satellite_entity_id] = route
    return list(by_satellite.values())


def find_external_speaker_route(
    hass: HomeAssistant,
    config: Mapping[str, Any],
    satellite_id: str | None,
    device_id: str | None,
) -> tuple[ExternalSpeakerRoute, str, str | None] | None:
    """Resolve the external speaker route for a voice turn's satellite or device."""
    routes = parse_external_speaker_routes(config.get(CONF_EXTERNAL_SPEAKER_ROUTES))
    if not routes:
        return None

    ent_reg = None
    try:
        ent_reg = er.async_get(hass)
    except Exception:  # noqa: BLE001
        ent_reg = None

    if satellite_id:
        for route in routes:
            if route.satellite_entity_id == satellite_id:
                resolved_device_id = device_id
                if not resolved_device_id and ent_reg is not None:
                    ent_entry = ent_reg.async_get(route.satellite_entity_id)
                    if ent_entry is not None:
                        resolved_device_id = ent_entry.device_id
                return route, route.satellite_entity_id, resolved_device_id

    if device_id and ent_reg is not None:
        for route in routes:
            ent_entry = ent_reg.async_get(route.satellite_entity_id)
            if ent_entry is not None and ent_entry.device_id == device_id:
                return route, route.satellite_entity_id, device_id

    return None


def wav_duration_seconds(wav_data: bytes) -> float:
    """Return the playback duration of a WAV payload in seconds."""
    if not wav_data:
        return 0.0
    try:
        with wave.open(io.BytesIO(wav_data), "rb") as wav:
            framerate = wav.getframerate()
            if framerate <= 0:
                return 0.0
            return wav.getnframes() / framerate
    except (wave.Error, EOFError, ValueError):
        return 0.0


class PlaybackTracker:
    """Track TTS stream start, completion, and duration for one redirected turn."""

    def __init__(self) -> None:
        """Initialize the tracker."""
        self.started_event = asyncio.Event()
        self.finished_event = asyncio.Event()
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self._pcm_bytes = 0
        self._sample_rate = 24000
        self._explicit_duration: float | None = None

    def mark_started(self) -> None:
        """Record that the external player began fetching the audio stream."""
        if self.started_at is None:
            self.started_at = time.monotonic()
        self.started_event.set()

    def add_pcm_bytes(self, byte_count: int, sample_rate: int) -> None:
        """Accumulate streamed 16-bit mono PCM byte count and sample rate."""
        if byte_count > 0:
            self._pcm_bytes += byte_count
        if sample_rate > 0:
            self._sample_rate = sample_rate

    def set_duration(self, seconds: float) -> None:
        """Set an explicit audio duration (used for buffered WAV payloads)."""
        self._explicit_duration = max(0.0, seconds)

    def mark_finished(self) -> None:
        """Record that the TTS stream finished yielding audio."""
        if self.finished_at is None:
            self.finished_at = time.monotonic()
        self.finished_event.set()

    @property
    def audio_duration_seconds(self) -> float:
        """Return total audio playback duration in seconds."""
        if self._explicit_duration is not None:
            return self._explicit_duration
        if self._sample_rate <= 0:
            return 0.0
        return self._pcm_bytes / (self._sample_rate * 2)


class ExternalSpeakerCoordinator:
    """Coordinate external speaker playback and delayed follow-up triggers."""

    TTS_FETCH_START_TIMEOUT = 15.0
    TTS_STREAM_FINISH_TIMEOUT = 180.0
    FOLLOW_UP_TRIGGER_TTL = 45.0

    def __init__(self) -> None:
        """Initialize the coordinator."""
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._speak_tasks: set[asyncio.Task[Any]] = set()

    def cancel_for_device(self, device_key: str | None) -> None:
        """Cancel any active external-speaker delivery task for a device."""
        if not device_key:
            return
        task = self._tasks.pop(device_key, None)
        if task is not None and not task.done():
            task.cancel()

    async def async_close_all(self) -> None:
        """Cancel all running delivery and tts.speak tasks and wait for cleanup."""
        tasks = list(self._tasks.values())
        self._tasks.clear()
        speak_tasks = list(self._speak_tasks)
        self._speak_tasks.clear()
        all_tasks = [*tasks, *speak_tasks]
        for task in all_tasks:
            if not task.done():
                task.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)

    def schedule_delivery(
        self,
        hass: HomeAssistant,
        *,
        route: ExternalSpeakerRoute,
        resolved_satellite_id: str,
        resolved_device_id: str | None,
        tts_entity_id: str,
        external_token: str,
        audio: bytes | AudioStream,
        tracker: PlaybackTracker,
        conversation_id: str,
        session_manager: LiveSessionManager,
        follow_up_future: asyncio.Future[bool],
        response_timeout: float,
        turn_store: TurnStore | None = None,
        ducking_manager: Any | None = None,
    ) -> asyncio.Task[Any]:
        """Start background external playback and optional deferred follow-up."""
        device_key = resolved_device_id or resolved_satellite_id
        self.cancel_for_device(device_key)

        coro = self._async_deliver(
            hass,
            device_key=device_key,
            route=route,
            resolved_satellite_id=resolved_satellite_id,
            resolved_device_id=resolved_device_id,
            tts_entity_id=tts_entity_id,
            external_token=external_token,
            audio=audio,
            tracker=tracker,
            conversation_id=conversation_id,
            session_manager=session_manager,
            follow_up_future=follow_up_future,
            response_timeout=response_timeout,
            turn_store=turn_store,
            ducking_manager=ducking_manager,
        )
        task_name = f"gemini_live external speaker delivery {device_key}"
        if hasattr(hass, "async_create_task"):
            task = hass.async_create_task(coro, task_name)
        else:
            task = asyncio.create_task(coro, name=task_name)
        self._tasks[device_key] = task
        return task

    async def _async_deliver(
        self,
        hass: HomeAssistant,
        *,
        device_key: str,
        route: ExternalSpeakerRoute,
        resolved_satellite_id: str,
        resolved_device_id: str | None,
        tts_entity_id: str,
        external_token: str,
        audio: bytes | AudioStream,
        tracker: PlaybackTracker,
        conversation_id: str,
        session_manager: LiveSessionManager,
        follow_up_future: asyncio.Future[bool],
        response_timeout: float,
        turn_store: TurnStore | None = None,
        ducking_manager: Any | None = None,
    ) -> None:
        """Stream audio to the external speaker and re-open the mic if needed."""
        current_task = asyncio.current_task()
        started_emitted = False
        finished_emitted = False
        should_follow_up = False
        audio_duration = 0.0

        def _fire_event(event_type: str, payload: dict[str, Any]) -> None:
            if hasattr(hass, "bus") and hass.bus is not None:
                hass.bus.async_fire(event_type, payload)

        def _fire_finished(reason: str) -> None:
            nonlocal finished_emitted
            if started_emitted and not finished_emitted:
                finished_emitted = True
                _fire_event(
                    EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED,
                    {
                        "satellite_entity_id": resolved_satellite_id,
                        "device_id": resolved_device_id,
                        "media_player_entity_id": route.media_player_entity_id,
                        "conversation_id": conversation_id,
                        "audio_duration": round(audio_duration, 3),
                        "follow_up": should_follow_up,
                        "reason": reason,
                    },
                )

        try:
            if route.emit_playback_events:
                started_emitted = True
                _fire_event(
                    EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED,
                    {
                        "satellite_entity_id": resolved_satellite_id,
                        "device_id": resolved_device_id,
                        "media_player_entity_id": route.media_player_entity_id,
                        "conversation_id": conversation_id,
                    },
                )

            delivery_audio: bytes | AudioStream = audio
            if isinstance(audio, AudioStream) and route.pre_buffer > 0:
                sample_rate = audio.sample_rate or 24000
                min_bytes = int(route.pre_buffer * sample_rate * 2)
                pre_buf_started = time.monotonic()
                completed_in_buffer = await audio.async_wait_for_buffer(
                    min_bytes,
                    timeout=max(route.pre_buffer + 5.0, 10.0),
                )
                _LOGGER.debug(
                    "External speaker pre-buffer ready for %s -> %s: "
                    "buffered_bytes=%d target_bytes=%d complete=%s waited=%.2fs",
                    resolved_satellite_id,
                    route.media_player_entity_id,
                    audio._buffered_bytes,
                    min_bytes,
                    completed_in_buffer,
                    time.monotonic() - pre_buf_started,
                )
                if completed_in_buffer:
                    pcm = b"".join([chunk async for chunk in audio.async_chunks()])
                    if not pcm:
                        should_follow_up = await follow_up_future
                        _fire_finished("completed")
                        if ducking_manager is not None:
                            ducking_manager.finish_turn(hass, conversation_id)
                        if should_follow_up:
                            session_manager.clear_pending_followup(
                                resolved_device_id, conversation_id
                            )
                            session_manager.retire_or_close(hass, conversation_id)
                        return
                    delivery_audio = pcm_to_wav(pcm, sample_rate)

            if turn_store is not None:
                turn_store.add_audio(
                    external_token,
                    delivery_audio,
                    conversation_id=conversation_id,
                    tracker=tracker,
                )

            speak_started_at = time.monotonic()
            speak_task = asyncio.create_task(
                hass.services.async_call(
                    "tts",
                    "speak",
                    {
                        "media_player_entity_id": route.media_player_entity_id,
                        "message": external_token,
                        "cache": False,
                    },
                    target={"entity_id": tts_entity_id},
                    blocking=True,
                ),
                name=f"gemini_live tts.speak {device_key}",
            )
            self._speak_tasks.add(speak_task)

            def _on_speak_done(completed_task: asyncio.Task[Any]) -> None:
                self._speak_tasks.discard(completed_task)
                if completed_task.cancelled():
                    return
                elapsed_speak = time.monotonic() - speak_started_at
                if exc := completed_task.exception():
                    _LOGGER.debug(
                        "Background tts.speak for %s -> %s failed after %.2fs: %s",
                        resolved_satellite_id,
                        route.media_player_entity_id,
                        elapsed_speak,
                        exc,
                    )
                else:
                    _LOGGER.debug(
                        "Background tts.speak for %s -> %s returned after %.2fs",
                        resolved_satellite_id,
                        route.media_player_entity_id,
                        elapsed_speak,
                    )

            speak_task.add_done_callback(_on_speak_done)

            started_waiter = asyncio.create_task(tracker.started_event.wait())
            try:
                done, _pending = await asyncio.wait(
                    {started_waiter, speak_task},
                    timeout=self.TTS_FETCH_START_TIMEOUT,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not started_waiter.done():
                    started_waiter.cancel()
                with suppress(asyncio.CancelledError):
                    await started_waiter

            if not tracker.started_event.is_set():
                if speak_task in done:
                    speak_task.result()
                    remaining_start_timeout = max(
                        0.0,
                        self.TTS_FETCH_START_TIMEOUT
                        - (time.monotonic() - speak_started_at),
                    )
                    await asyncio.wait_for(
                        tracker.started_event.wait(),
                        timeout=remaining_start_timeout,
                    )
                else:
                    raise TimeoutError(
                        f"Timed out after {self.TTS_FETCH_START_TIMEOUT:.1f}s waiting "
                        f"for {route.media_player_entity_id} to start fetching TTS stream"
                    )
            elif (
                speak_task.done()
                and not speak_task.cancelled()
                and speak_task.exception() is not None
            ):
                speak_task.result()

            finish_timeout = max(response_timeout * 2, self.TTS_STREAM_FINISH_TIMEOUT)
            await asyncio.wait_for(
                tracker.finished_event.wait(),
                timeout=finish_timeout,
            )
            if (
                speak_task.done()
                and not speak_task.cancelled()
                and speak_task.exception() is not None
            ):
                speak_task.result()

            should_follow_up = await follow_up_future
            elapsed = max(
                0.0,
                time.monotonic() - (tracker.started_at or time.monotonic()),
            )
            audio_duration = tracker.audio_duration_seconds
            remaining = max(0.0, audio_duration - elapsed) + max(
                0.0, route.playback_buffer
            )
            _LOGGER.debug(
                "External speaker stream finished for %s -> %s: "
                "audio_duration=%.2fs elapsed=%.2fs buffer=%.2fs sleep=%.2fs "
                "speak_done=%s follow_up=%s",
                resolved_satellite_id,
                route.media_player_entity_id,
                audio_duration,
                elapsed,
                route.playback_buffer,
                remaining,
                speak_task.done(),
                should_follow_up,
            )
            if not should_follow_up:
                has_ducking = (
                    ducking_manager is not None
                    and ducking_manager.has_active_players(conversation_id)
                )
                if started_emitted or has_ducking:
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                    _fire_finished("completed")
                if ducking_manager is not None:
                    ducking_manager.finish_turn(hass, conversation_id)
                return

            if remaining > 0:
                await asyncio.sleep(remaining)

            _fire_finished("completed")

            if ducking_manager is not None:
                ducking_manager.hold_for_followup(
                    hass, conversation_id, resolved_device_id
                )

            if resolved_device_id:
                session_manager.refresh_pending_followup(
                    resolved_device_id, self.FOLLOW_UP_TRIGGER_TTL
                )

            _LOGGER.debug(
                "Triggering external speaker follow-up for %s (action=%s)",
                resolved_satellite_id,
                route.follow_up_action or "assist_satellite.start_conversation",
            )
            if route.follow_up_action:
                domain, service = route.follow_up_action.split(".", 1)
                await hass.services.async_call(
                    domain,
                    service,
                    {},
                    blocking=True,
                )
            else:
                listen_token = f"{GEMINI_LIVE_LISTEN_TOKEN_PREFIX} {uuid4().hex[:8]}"
                start_media_id = (
                    f"media-source://tts/{tts_entity_id}"
                    f"?message={quote(listen_token)}&cache=false"
                )
                await hass.services.async_call(
                    "assist_satellite",
                    "start_conversation",
                    {
                        "start_media_id": start_media_id,
                        "preannounce": route.follow_up_preannounce,
                    },
                    target={"entity_id": resolved_satellite_id},
                    blocking=True,
                )
        except asyncio.CancelledError:
            _fire_finished("cancelled")
            if ducking_manager is not None:
                ducking_manager.finish_turn(hass, conversation_id)
            if isinstance(audio, AudioStream) and not tracker.started_event.is_set():
                audio.finish()
            raise
        except Exception as exc:  # noqa: BLE001
            _fire_finished("error")
            if ducking_manager is not None:
                ducking_manager.finish_turn(hass, conversation_id)
            _LOGGER.warning(
                "External speaker delivery failed for satellite %s -> %s: %s",
                resolved_satellite_id,
                route.media_player_entity_id,
                exc,
            )
            if isinstance(audio, AudioStream) and not tracker.started_event.is_set():
                audio.finish()
            should_cleanup = False
            if follow_up_future.done() and not follow_up_future.cancelled():
                should_cleanup = bool(follow_up_future.result())
            elif resolved_device_id:
                should_cleanup = True
            if should_cleanup:
                session_manager.clear_pending_followup(
                    resolved_device_id, conversation_id
                )
                session_manager.retire_or_close(hass, conversation_id)
        finally:
            if self._tasks.get(device_key) is current_task:
                self._tasks.pop(device_key, None)
