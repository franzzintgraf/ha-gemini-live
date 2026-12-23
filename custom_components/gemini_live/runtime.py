"""Runtime state for persistent live-model conversations and pipeline turns."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import time
from typing import Any
from uuid import uuid4
from weakref import WeakValueDictionary

from homeassistant.core import Context, HomeAssistant

from .live import LiveClient, LiveConfig, LiveSession

_LOGGER = logging.getLogger(__name__)

# Upper bound for audio buffered between the live model and Home Assistant's
# TTS consumer (~200 ms of 16 kHz 16-bit mono PCM). Keeping this small means a
# barge-in interruption discards very little unplayed audio, so the assistant
# stops quickly. The producer is paused while the buffer is full instead of
# racing ahead of playback.
AUDIO_STREAM_MAX_BUFFER_BYTES = 6400

# Closing a provider websocket can stall when the server never answers the
# close handshake. A follow-up turn of the same conversation waits for that
# close, so it must be bounded or the next question hangs indefinitely.
SESSION_CLOSE_TIMEOUT = 3.0

# Close idle live-model sessions before Gemini Live's 120-second server-side
# client inactivity timeout terminates them with 409 ABORTED / WS 1008.
SESSION_IDLE_TIMEOUT = 90.0

# How long to keep a session waiting for a satellite to re-open its microphone
# after external speaker playback finishes.
PENDING_FOLLOWUP_TTL = 60.0


@dataclass(slots=True)
class PipelineTurn:
    """A live-model turn waiting for later pipeline stages."""

    conversation_id: str
    user_text: str
    assistant_text: str
    audio: bytes | AudioStream
    assistant_text_stream: TextStream | None = None
    complete_conversation: bool = False


class AudioStream:
    """Buffer one live-model audio response for the TTS stage.

    When ``max_buffer_bytes`` is set (used for barge-in) and the consumer
    attaches, the producer (the live-session receive loop) pauses in
    ``add_chunk`` whenever the buffer is full. Transcribed turns may buffer
    audio before playback starts so the transcript can reach TTS without a
    deadlock. Passing ``max_buffer_bytes=None`` lets non-barge-in turns buffer
    without throttling the provider. On barge-in, ``interrupt`` can cancel the
    response before much stale audio has been handed to Home Assistant's media
    pipeline. There is a single producer per stream.
    """

    def __init__(
        self,
        on_cancel: Callable[[], None] | None = None,
        max_buffer_bytes: int | None = AUDIO_STREAM_MAX_BUFFER_BYTES,
        pause_before_consumer: bool = True,
        sample_rate: int | None = None,
    ) -> None:
        """Initialize an audio stream."""
        self.sample_rate = sample_rate
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._finished = False
        self._on_cancel = on_cancel
        self._max_buffer_bytes = (
            max(1, max_buffer_bytes) if max_buffer_bytes is not None else None
        )
        self._buffered_bytes = 0
        # With a streamed transcript, Home Assistant only starts the TTS stage
        # (the consumer) once enough text has arrived. Pausing the producer
        # before then would stop that text from ever arriving, so such streams
        # apply backpressure only after the consumer has attached.
        self._backpressure = (
            pause_before_consumer and self._max_buffer_bytes is not None
        )
        self._can_produce = asyncio.Event()
        self._can_produce.set()
        self._data_available = asyncio.Event()
        self._interrupt_callbacks: set[Callable[[], None]] = set()

    async def add_chunk(self, chunk: bytes) -> None:
        """Add one PCM audio chunk, pausing while the buffer is full.

        Backpressure keeps the queued output small so a barge-in
        interruption discards little audio and Home Assistant stops
        playback almost immediately.
        """
        if not chunk or self._finished:
            return
        while (
            self._backpressure
            and self._max_buffer_bytes is not None
            and self._buffered_bytes >= self._max_buffer_bytes
            and not self._finished
        ):
            self._can_produce.clear()
            await self._can_produce.wait()
        if self._finished:
            return
        self._buffered_bytes += len(chunk)
        self._queue.put_nowait(chunk)
        self._data_available.set()

    def finish(self) -> None:
        """Signal that no more audio chunks will arrive."""
        if not self._finished:
            self._finished = True
            self._queue.put_nowait(None)
            self._can_produce.set()
            self._data_available.set()

    async def async_wait_for_buffer(
        self, min_bytes: int, *, timeout: float | None = None
    ) -> bool:
        """Wait until at least ``min_bytes`` are buffered or the stream finishes.

        Returns ``True`` if the stream finished completely while waiting,
        ``False`` otherwise (threshold reached or timeout elapsed).
        """
        if min_bytes <= 0:
            return self._finished
        target_bytes = min_bytes
        if self._backpressure and self._max_buffer_bytes is not None:
            target_bytes = min(min_bytes, self._max_buffer_bytes)
        deadline = (
            asyncio.get_running_loop().time() + timeout
            if timeout is not None
            else None
        )
        while not self._finished and self._buffered_bytes < target_bytes:
            self._data_available.clear()
            if self._finished or self._buffered_bytes >= target_bytes:
                break
            if deadline is not None:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    await asyncio.wait_for(
                        self._data_available.wait(), timeout=remaining
                    )
                except TimeoutError:
                    break
            else:
                await self._data_available.wait()
        return self._finished

    def interrupt(self) -> None:
        """Discard queued audio without ending the stream.

        Removes PCM that Home Assistant has not consumed yet so a replacement
        response can follow in the same stream. Unlike finish() this keeps the
        stream open and does not trigger the cancellation callback.
        """
        if self._finished:
            return

        for callback in tuple(self._interrupt_callbacks):
            callback()

        discarded_chunks = 0
        discarded_bytes = 0
        while True:
            try:
                chunk = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if chunk is not None:
                discarded_chunks += 1
                discarded_bytes += len(chunk)
        self._buffered_bytes = 0
        self._can_produce.set()
        if discarded_chunks:
            _LOGGER.debug(
                "Interrupted audio stream: discarded %d queued chunks (%d bytes)",
                discarded_chunks,
                discarded_bytes,
            )

    def subscribe_interrupt(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Subscribe to discontinuities in the streamed response audio."""
        self._interrupt_callbacks.add(callback)

        def unsubscribe() -> None:
            self._interrupt_callbacks.discard(callback)

        return unsubscribe

    async def async_chunks(self) -> AsyncGenerator[bytes]:
        """Yield buffered and future PCM chunks."""
        consumed = False
        if self._max_buffer_bytes is not None:
            self._backpressure = True
        try:
            while (chunk := await self._queue.get()) is not None:
                self._buffered_bytes -= len(chunk)
                if (
                    self._max_buffer_bytes is not None
                    and self._buffered_bytes < self._max_buffer_bytes
                ):
                    self._can_produce.set()
                yield chunk
            consumed = True
        finally:
            if not consumed and self._on_cancel is not None:
                self._on_cancel()


class TextStream:
    """Buffer one live-model response transcript for the conversation stage."""

    def __init__(self) -> None:
        """Initialize a text stream."""
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._parts: list[str] = []
        self._finished = False

    @property
    def text(self) -> str:
        """Return all transcript text received so far."""
        return "".join(self._parts)

    def add_chunk(self, chunk: str) -> None:
        """Add one transcript chunk."""
        if chunk and not self._finished:
            self._parts.append(chunk)
            self._queue.put_nowait(chunk)

    def finish(self) -> None:
        """Signal that no more transcript chunks will arrive."""
        if not self._finished:
            self._finished = True
            self._queue.put_nowait(None)

    async def async_chunks(self) -> AsyncGenerator[str]:
        """Yield buffered and future transcript chunks."""
        while (chunk := await self._queue.get()) is not None:
            yield chunk


class TurnStore:
    """Keep pipeline handoffs isolated and correlate them by their text."""

    def __init__(self) -> None:
        """Initialize the turn store."""
        self._voice_turns: deque[PipelineTurn] = deque(maxlen=100)
        self._audio: deque[
            tuple[str | None, str, bytes | AudioStream, Any | None]
        ] = deque(maxlen=100)
        self._streaming_audio: deque[
            tuple[str | None, TextStream, AudioStream, Any | None]
        ] = deque(maxlen=100)

    def add_voice_turn(self, turn: PipelineTurn) -> None:
        """Store a voice turn for the conversation stage."""
        self._discard_stale_voice_audio(turn.conversation_id)
        self._voice_turns = deque(
            (
                existing_turn
                for existing_turn in self._voice_turns
                if existing_turn.conversation_id != turn.conversation_id
            ),
            maxlen=100,
        )
        self._voice_turns.append(turn)

    def _discard_stale_voice_audio(self, conversation_id: str) -> None:
        """Discard unconsumed audio left by an earlier voice turn in the same conversation."""
        remaining_audio: deque[
            tuple[str | None, str, bytes | AudioStream, Any | None]
        ] = deque(maxlen=100)
        for entry_conv_id, text, audio, tracker in self._audio:
            if entry_conv_id == conversation_id and isinstance(audio, AudioStream):
                audio.finish()
                continue
            remaining_audio.append((entry_conv_id, text, audio, tracker))
        self._audio = remaining_audio

        remaining_streaming: deque[
            tuple[str | None, TextStream, AudioStream, Any | None]
        ] = deque(maxlen=100)
        for entry_conv_id, text_stream, audio_stream, tracker in self._streaming_audio:
            if entry_conv_id == conversation_id:
                audio_stream.finish()
                continue
            remaining_streaming.append(
                (entry_conv_id, text_stream, audio_stream, tracker)
            )
        self._streaming_audio = remaining_streaming

    def take_voice_turn(
        self,
        conversation_id: str,
        user_text: str,
    ) -> PipelineTurn | None:
        """Take the oldest completed voice turn matching the STT transcript."""
        for index, turn in enumerate(self._voice_turns):
            if turn.user_text != user_text:
                continue
            if turn.conversation_id == conversation_id:
                del self._voice_turns[index]
                return turn
        return None

    def add_audio(
        self,
        assistant_text: str,
        audio: bytes | AudioStream,
        conversation_id: str | None = None,
        *,
        tracker: Any | None = None,
    ) -> None:
        """Store one response's audio for the TTS stage."""
        if audio:
            self._audio.append((conversation_id, assistant_text, audio, tracker))

    def take_audio_with_tracker(
        self, assistant_text: str
    ) -> tuple[bytes | AudioStream | None, Any | None]:
        """Take the oldest audio response and optional tracker matching the TTS message."""
        for index, (_conv_id, text, audio, tracker) in enumerate(self._audio):
            if text == assistant_text:
                del self._audio[index]
                return audio, tracker
        return None, None

    def take_audio(self, assistant_text: str) -> bytes | AudioStream | None:
        """Take the oldest audio response matching the TTS message."""
        audio, _tracker = self.take_audio_with_tracker(assistant_text)
        return audio

    def add_streaming_audio(
        self,
        text: TextStream,
        audio: AudioStream,
        conversation_id: str | None = None,
        *,
        tracker: Any | None = None,
    ) -> None:
        """Store audio waiting for Home Assistant's streaming TTS input."""
        self._streaming_audio.append((conversation_id, text, audio, tracker))
        _LOGGER.debug(
            "Queued streaming audio for transcript prefix %r",
            text.text[:80],
        )

    def take_streaming_audio_with_tracker(
        self, initial_text: str
    ) -> tuple[AudioStream | None, Any | None]:
        """Take streaming audio and optional tracker matching the TTS input."""
        for index, (_conv_id, text_stream, audio_stream, tracker) in enumerate(
            self._streaming_audio
        ):
            transcript = text_stream.text
            if transcript and (
                transcript.startswith(initial_text)
                or initial_text.startswith(transcript)
            ):
                del self._streaming_audio[index]
                _LOGGER.debug(
                    "Matched streaming audio for TTS input prefix %r",
                    initial_text[:80],
                )
                return audio_stream, tracker
        _LOGGER.debug(
            "No streaming audio matched TTS input prefix %r",
            initial_text[:80],
        )
        return None, None

    def take_streaming_audio(self, initial_text: str) -> AudioStream | None:
        """Take streaming audio whose transcript matches the TTS input."""
        audio, _tracker = self.take_streaming_audio_with_tracker(initial_text)
        return audio


@dataclass(slots=True)
class _LiveConnection:
    """An open live-model connection."""

    context_manager: Any
    session: Any
    config_signature: str
    turn_complete: bool = False


class LiveSessionManager:
    """Own one live-model connection per Home Assistant conversation."""

    def __init__(self, *, idle_timeout: float | None = SESSION_IDLE_TIMEOUT) -> None:
        """Initialize the manager."""
        self._idle_timeout = idle_timeout
        self._connections: dict[str, _LiveConnection] = {}
        self._completed_conversations: set[str] = set()
        self._sessions_to_retire: set[str] = set()
        self._listen_requested: set[str] = set()
        self._conversation_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._cleanup_registered: set[str] = set()
        self._active_turn_tasks: dict[str, asyncio.Task[Any]] = {}
        self._cancel_tasks: dict[str, asyncio.Task[Any]] = {}
        self._idle_timers: dict[str, asyncio.TimerHandle] = {}
        self._idle_close_tasks: dict[str, asyncio.Task[Any]] = {}
        self._pending_followups: dict[str, tuple[str, float]] = {}

    @asynccontextmanager
    async def acquire(
        self,
        conversation_id: str,
        client: LiveClient,
        config: LiveConfig,
    ) -> AsyncIterator[LiveSession]:
        """Yield the conversation's open session, reconnecting when necessary."""
        signature = self._config_signature(config)
        conversation_lock = self._lock_for(conversation_id)
        async with conversation_lock:
            self._cancel_idle_timer(conversation_id)
            connection = self._connections.get(conversation_id)
            if connection and (
                connection.config_signature != signature
                or not self._is_open(connection.session)
            ):
                await self._async_close(conversation_id, connection)
                connection = None
            if connection is None:
                context_manager = client.connect(config)
                session = await context_manager.__aenter__()
                connection = _LiveConnection(
                    context_manager=context_manager,
                    session=session,
                    config_signature=signature,
                )
                self._connections[conversation_id] = connection
                _LOGGER.info(
                    "Opened live-model session for conversation %s with config %s",
                    conversation_id,
                    signature[:12],
                )

            current_task = asyncio.current_task()
            connection.turn_complete = False
            if current_task is not None:
                self._active_turn_tasks[conversation_id] = current_task
            try:
                yield connection.session
            except asyncio.CancelledError:
                # Barge-in listeners outlive the model's response. Stopping
                # that idle listener for the next pipeline must preserve the
                # session and its conversation history.
                if not connection.turn_complete:
                    await self._async_close(conversation_id, connection)
                raise
            except Exception:
                await self._async_close(conversation_id, connection)
                raise
            finally:
                if self._active_turn_tasks.get(conversation_id) is current_task:
                    self._active_turn_tasks.pop(conversation_id, None)
                if (
                    conversation_id in self._completed_conversations
                    or conversation_id in self._sessions_to_retire
                ):
                    await self._async_close(conversation_id, connection)
                    self._sessions_to_retire.discard(conversation_id)
                elif self._connections.get(conversation_id) is connection:
                    self._schedule_idle_close(conversation_id, connection)

    async def async_close_all(self) -> None:
        """Close every open Live connection."""
        for timer in list(self._idle_timers.values()):
            timer.cancel()
        self._idle_timers.clear()
        idle_tasks = list(self._idle_close_tasks.values())
        self._idle_close_tasks.clear()
        for task in idle_tasks:
            if not task.done():
                task.cancel()
        if idle_tasks:
            await asyncio.gather(*idle_tasks, return_exceptions=True)
        for conversation_id, connection in list(self._connections.items()):
            await self._async_close(conversation_id, connection)
        self._completed_conversations.clear()
        self._sessions_to_retire.clear()
        self._listen_requested.clear()
        self._cleanup_registered.clear()
        self._pending_followups.clear()

    def complete_conversation(self, conversation_id: str) -> None:
        """Mark a conversation complete and retire its session after the turn."""
        self._completed_conversations.add(conversation_id)

    def retire_session(self, conversation_id: str) -> None:
        """Retire a failed session without ending the HA conversation."""
        self._sessions_to_retire.add(conversation_id)

    def retire_or_close(self, hass: HomeAssistant, conversation_id: str) -> None:
        """Retire an active turn's session or close an idle one without clearing flags."""
        if conversation_id in self._active_turn_tasks:
            self.retire_session(conversation_id)
            return
        connection = self._connections.get(conversation_id)
        if connection is None:
            return
        self._cancel_idle_timer(conversation_id)
        task = hass.async_create_task(
            self._async_close_if_idle(conversation_id, connection),
            f"close finished live-model conversation {conversation_id}",
        )
        self._idle_close_tasks[conversation_id] = task

        def close_done(completed_task: asyncio.Task[Any]) -> None:
            if self._idle_close_tasks.get(conversation_id) is completed_task:
                self._idle_close_tasks.pop(conversation_id, None)

        task.add_done_callback(close_done)

    def _cancel_idle_timer(self, conversation_id: str) -> None:
        """Cancel any scheduled idle close timer for a conversation."""
        if timer := self._idle_timers.pop(conversation_id, None):
            timer.cancel()

    def _schedule_idle_close(
        self, conversation_id: str, connection: _LiveConnection
    ) -> None:
        """Schedule closing an idle connection before the provider times it out."""
        if self._idle_timeout is None or self._idle_timeout <= 0:
            return
        self._cancel_idle_timer(conversation_id)
        loop = asyncio.get_running_loop()

        def trigger_idle_close() -> None:
            self._idle_timers.pop(conversation_id, None)
            if (
                self._connections.get(conversation_id) is not connection
                or conversation_id in self._active_turn_tasks
            ):
                return
            task = loop.create_task(
                self._async_close_if_idle(conversation_id, connection),
                name=f"idle close live-model conversation {conversation_id}",
            )
            self._idle_close_tasks[conversation_id] = task

            def close_done(completed_task: asyncio.Task[Any]) -> None:
                if self._idle_close_tasks.get(conversation_id) is completed_task:
                    self._idle_close_tasks.pop(conversation_id, None)

            task.add_done_callback(close_done)

        self._idle_timers[conversation_id] = loop.call_later(
            self._idle_timeout, trigger_idle_close
        )

    async def _async_close_if_idle(
        self, conversation_id: str, connection: _LiveConnection
    ) -> None:
        """Close the given connection only if it is still active and idle."""
        async with self._lock_for(conversation_id):
            if (
                self._connections.get(conversation_id) is connection
                and conversation_id not in self._active_turn_tasks
            ):
                _LOGGER.debug(
                    "Closing idle live-model session for conversation %s",
                    conversation_id,
                )
                await self._async_close(conversation_id, connection)

    def set_turn_complete(self, conversation_id: str, complete: bool = True) -> None:
        """Track whether the provider is idle and safe to reuse after cancellation."""
        if connection := self._connections.get(conversation_id):
            connection.turn_complete = complete

    def is_turn_complete(self, conversation_id: str) -> bool:
        """Return whether the current provider response has finished."""
        connection = self._connections.get(conversation_id)
        return connection is not None and connection.turn_complete

    def reset_conversation(self, conversation_id: str) -> None:
        """Reset completed conversation status for a new user input."""
        self._completed_conversations.discard(conversation_id)
        self._listen_requested.discard(conversation_id)

    async def async_prepare_for_new_turn(self, conversation_id: str) -> bool:
        """Finish pending cancellation and stop an overlapping provider turn."""
        cancelled = False
        if cancel_task := self._cancel_tasks.get(conversation_id):
            await asyncio.shield(cancel_task)
            cancelled = True
        return await self._async_cancel_active_turn(conversation_id) or cancelled

    async def _async_cancel_active_turn(self, conversation_id: str) -> bool:
        """Stop the previous provider listener before starting another turn."""
        task = self._active_turn_tasks.get(conversation_id)
        if task is None or task.done() or task is asyncio.current_task():
            return False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return True

    def cancel_conversation(self, hass: HomeAssistant, conversation_id: str) -> None:
        """Retire provider context after its audio consumer is cancelled."""
        existing_task = self._cancel_tasks.get(conversation_id)
        if existing_task is not None and not existing_task.done():
            return

        async def cancel_and_close() -> None:
            await self._async_cancel_active_turn(conversation_id)
            await self.async_close(conversation_id)

        task = hass.async_create_task(
            cancel_and_close(),
            f"cancel live-model conversation {conversation_id}",
        )
        self._cancel_tasks[conversation_id] = task

        def cancellation_done(completed_task: asyncio.Task[Any]) -> None:
            if self._cancel_tasks.get(conversation_id) is completed_task:
                self._cancel_tasks.pop(conversation_id, None)

        task.add_done_callback(cancellation_done)

    def should_continue_conversation(
        self, conversation_id: str, *, only_after_question: bool = False
    ) -> bool:
        """Return whether Home Assistant should keep listening.

        With only_after_question, keep listening only when the model asked to
        (keep_listening) during the current turn.
        """
        if conversation_id in self._completed_conversations:
            return False
        if only_after_question:
            return conversation_id in self._listen_requested
        return True

    def request_listen(self, conversation_id: str) -> None:
        """Keep listening after the current reply (the model asked a question)."""
        self._listen_requested.add(conversation_id)

    def register_pending_followup(
        self,
        conversation_id: str,
        device_id: str,
        ttl: float = PENDING_FOLLOWUP_TTL,
    ) -> None:
        """Keep an open session available for a deferred satellite follow-up."""
        if not device_id:
            return
        self._pending_followups[device_id] = (conversation_id, time.monotonic() + ttl)

    def refresh_pending_followup(
        self,
        device_id: str,
        ttl: float = PENDING_FOLLOWUP_TTL,
    ) -> None:
        """Extend the expiry time of a pending follow-up for a device."""
        if not device_id or device_id not in self._pending_followups:
            return
        conversation_id, _expires_at = self._pending_followups[device_id]
        self._pending_followups[device_id] = (conversation_id, time.monotonic() + ttl)

    def clear_pending_followup(
        self,
        device_id: str | None,
        conversation_id: str | None = None,
    ) -> None:
        """Discard a pending follow-up entry for a device."""
        if not device_id:
            return
        entry = self._pending_followups.get(device_id)
        if entry is None:
            return
        pending_conv_id, _expires_at = entry
        if conversation_id is None or pending_conv_id == conversation_id:
            self._pending_followups.pop(device_id, None)

    def adopt_pending_followup(
        self,
        new_conversation_id: str,
        device_id: str | None,
    ) -> str | None:
        """Move a pending follow-up's open session onto a new conversation ID."""
        if not device_id:
            return None
        entry = self._pending_followups.pop(device_id, None)
        if entry is None:
            return None
        old_conversation_id, expires_at = entry
        if (
            time.monotonic() > expires_at
            or old_conversation_id == new_conversation_id
        ):
            return None
        connection = self._connections.get(old_conversation_id)
        if (
            connection is None
            or not self._is_open(connection.session)
            or new_conversation_id in self._connections
        ):
            return None
        self._cancel_idle_timer(old_conversation_id)
        self._connections[new_conversation_id] = self._connections.pop(
            old_conversation_id
        )
        self._completed_conversations.discard(old_conversation_id)
        self._sessions_to_retire.discard(old_conversation_id)
        self._listen_requested.discard(old_conversation_id)
        self._cleanup_registered.discard(old_conversation_id)
        _LOGGER.info(
            "Adopted pending follow-up session %s -> %s for device %s",
            old_conversation_id,
            new_conversation_id,
            device_id,
        )
        return old_conversation_id

    def register_chat_session(
        self,
        hass: HomeAssistant,
        chat_session: Any,
    ) -> None:
        """Close the Live connection when Home Assistant expires the chat."""
        conversation_id = chat_session.conversation_id
        if conversation_id in self._cleanup_registered:
            return
        self._cleanup_registered.add(conversation_id)

        def close_live_session() -> None:
            self._cleanup_registered.discard(conversation_id)
            hass.async_create_task(
                self.async_close(conversation_id),
                f"close live-model conversation {conversation_id}",
            )

        chat_session.async_on_cleanup(close_live_session)

    async def async_close(self, conversation_id: str) -> None:
        """Close one conversation's Live connection and discard its state."""
        self._cancel_idle_timer(conversation_id)
        async with self._lock_for(conversation_id):
            self._cancel_idle_timer(conversation_id)
            connection = self._connections.get(conversation_id)
            if connection is not None:
                await self._async_close(conversation_id, connection)
            self._completed_conversations.discard(conversation_id)
            self._sessions_to_retire.discard(conversation_id)
            self._listen_requested.discard(conversation_id)
            for dev_id, (pending_conv_id, _expires_at) in list(
                self._pending_followups.items()
            ):
                if pending_conv_id == conversation_id:
                    self._pending_followups.pop(dev_id, None)

    def _lock_for(self, conversation_id: str) -> asyncio.Lock:
        """Return the serialization lock for a conversation."""
        lock = self._conversation_locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._conversation_locks[conversation_id] = lock
        return lock

    @staticmethod
    def _is_open(session: Any) -> bool:
        """Return whether the SDK's websocket is still open, when observable."""
        if isinstance(is_open := getattr(session, "is_open", None), bool):
            return is_open
        websocket = getattr(session, "_ws", None)
        if getattr(websocket, "closed", False):
            return False
        state = getattr(websocket, "state", None)
        state_name = getattr(state, "name", None)
        return state_name is None or state_name == "OPEN"

    @staticmethod
    def _config_signature(config: LiveConfig) -> str:
        """Return a stable signature for settings fixed when a Live session opens."""
        payload = json.dumps(
            asdict(config),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    async def _async_close(
        self,
        conversation_id: str,
        connection: _LiveConnection,
    ) -> None:
        """Close a connection if it is still the active one."""
        if self._connections.get(conversation_id) is not connection:
            return
        self._connections.pop(conversation_id, None)
        try:
            async with asyncio.timeout(SESSION_CLOSE_TIMEOUT):
                await connection.context_manager.__aexit__(None, None, None)
        except TimeoutError:
            _LOGGER.warning(
                "Closing live-model session for conversation %s timed out; "
                "abandoning it so the next turn can start",
                conversation_id,
            )
        except Exception:  # noqa: BLE001
            _LOGGER.debug(
                "Error closing live-model session for conversation %s",
                conversation_id,
                exc_info=True,
            )


def new_conversation_id() -> str:
    """Return an integration-owned ID when Home Assistant did not supply one."""
    return uuid4().hex


def active_pipeline_context(
    hass: HomeAssistant,
    stt_entity_id: str,
) -> tuple[str, str | None, Context | None]:
    """Resolve conversation, device, and command context for the active STT run.

    Home Assistant keeps these on PipelineRun but does not currently pass them
    through SpeechMetadata. The device ID is the same one Home Assistant
    forwards to the conversation agent, so the LLM API can resolve the
    satellite's area. The guarded introspection can be removed when the
    public STT API exposes a pipeline or conversation identifier.

    Home Assistant emits STT_START immediately before entering the configured
    STT provider, without yielding to another pipeline run. The most recently
    started candidate is therefore the run making this call, even when an
    older run is still active.
    """
    try:
        from homeassistant.components.assist_pipeline.pipeline import (  # noqa: PLC0415
            KEY_ASSIST_PIPELINE,
            PipelineEventType,
        )

        pipeline_data = hass.data[KEY_ASSIST_PIPELINE]
        candidates: list[tuple[str, str, str | None, Context | None]] = []
        for runs in pipeline_data.pipeline_runs._pipeline_runs.values():
            for run in runs.values():
                debug = pipeline_data.pipeline_debug.get(run.pipeline.id, {}).get(
                    run.id
                )
                if debug is None:
                    continue
                conversation_id: str | None = None
                device_id = getattr(run, "_device_id", None)
                stt_started: str | None = None
                stt_ended = False
                for event in debug.events:
                    if event.type == PipelineEventType.RUN_START and event.data:
                        conversation_id = event.data.get("conversation_id")
                    elif event.type == PipelineEventType.STT_START:
                        stt_started = (
                            event.timestamp
                            if event.data and event.data.get("engine") == stt_entity_id
                            else None
                        )
                        stt_ended = False
                    elif event.type in (
                        PipelineEventType.STT_END,
                        PipelineEventType.RUN_END,
                        PipelineEventType.ERROR,
                    ):
                        stt_ended = True
                if conversation_id and stt_started and not stt_ended:
                    candidates.append(
                        (
                            stt_started,
                            conversation_id,
                            device_id,
                            getattr(run, "context", None),
                        )
                    )
        if candidates:
            _, conversation_id, device_id, pipeline_context = max(
                candidates,
                key=lambda candidate: candidate[0],
            )
            if not isinstance(pipeline_context, Context):
                pipeline_context = None
            return conversation_id, device_id, pipeline_context
    except Exception:  # noqa: BLE001
        _LOGGER.debug(
            "Could not resolve active pipeline conversation ID",
            exc_info=True,
        )

    conversation_id = new_conversation_id()
    _LOGGER.warning(
        "Home Assistant did not expose the active STT conversation ID; "
        "using temporary conversation %s",
        conversation_id,
    )
    return conversation_id, None, None
