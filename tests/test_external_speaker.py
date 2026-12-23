"""Tests for multi-satellite external speaker routing and deferred follow-ups."""

import asyncio
from collections.abc import AsyncGenerator
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs, urlparse
import wave

import pytest
import voluptuous as vol
from homeassistant.const import CONF_LLM_HASS_API

from gemini_live.config_flow import (
    GeminiLiveConfigFlow,
    GeminiLiveOptionsFlowHandler,
)
from gemini_live.const import (
    CONF_API_KEY,
    CONF_CONFIGURE_EXTERNAL_SPEAKERS,
    CONF_EMIT_PLAYBACK_EVENTS,
    CONF_EXTERNAL_SPEAKER_ROUTES,
    CONF_FOLLOW_UP_ACTION,
    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
    CONF_FOLLOW_UP_PREANNOUNCE,
    CONF_MEDIA_PLAYER_ENTITY_ID,
    CONF_MODEL,
    CONF_PLAYBACK_BUFFER,
    CONF_PRE_BUFFER,
    CONF_PROVIDER,
    CONF_SATELLITE_ENTITY_ID,
    CONF_VOICE,
    DOMAIN,
    EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED,
    EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED,
    GEMINI_EXTERNAL_COORDINATOR_KEY,
    GEMINI_LIVE_LISTEN_TOKEN_PREFIX,
    GEMINI_SESSION_MANAGER_KEY,
    GEMINI_TTS_ENTITY_ID_KEY,
    GEMINI_TURN_STORE_KEY,
    PROVIDER_GEMINI,
)
from gemini_live.conversation import GeminiLiveConversationAgent
from gemini_live.external_speaker import (
    ExternalSpeakerCoordinator,
    ExternalSpeakerRoute,
    PlaybackTracker,
    find_external_speaker_route,
    parse_external_speaker_routes,
    validate_follow_up_action,
    wav_duration_seconds,
)
from gemini_live.live import LiveConfig
from gemini_live.runtime import AudioStream, LiveSessionManager, PipelineTurn, TextStream, TurnStore
from gemini_live.tts import GeminiLiveTTS
from gemini_live.utils import pcm_to_wav, streaming_wav_header

SAT_1 = "assist_satellite.living_room"
DEV_1 = "device-living-room"
MP_1 = "media_player.living_room_speaker"
SAT_2 = "assist_satellite.kitchen"
DEV_2 = "device-kitchen"
MP_2 = "media_player.kitchen_speaker"
TTS_ENTITY_ID = "tts.gemini_live"


class _FakeEntityRegistry:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def async_get(self, entity_id: str):
        device_id = self._mapping.get(entity_id)
        if device_id is None:
            return None
        return SimpleNamespace(entity_id=entity_id, device_id=device_id)


class _FakeBus:
    def __init__(self, timeline: list[tuple[str, object]] | None = None) -> None:
        self.events: list[tuple[str, dict]] = []
        self._timeline = timeline

    def async_fire(self, event_type: str, event_data: dict | None = None) -> None:
        payload = dict(event_data or {})
        self.events.append((event_type, payload))
        if self._timeline is not None:
            self._timeline.append(("event", event_type))


class _FakeServices:
    def __init__(self, handler=None, timeline: list[tuple[str, object]] | None = None) -> None:
        self.calls: list[tuple[str, str, dict, dict | None, bool]] = []
        self._handler = handler
        self._timeline = timeline

    async def async_call(self, domain, service, service_data=None, *, target=None, blocking=False):
        data = dict(service_data or {})
        self.calls.append((domain, service, data, target, blocking))
        if self._timeline is not None:
            self._timeline.append(("service", f"{domain}.{service}"))
        if self._handler is not None:
            await self._handler(domain, service, data, target, blocking)


class _FakeHass:
    def __init__(self, service_handler=None) -> None:
        self.data = {}
        self.timeline: list[tuple[str, object]] = []
        self.bus = _FakeBus(self.timeline)
        self.services = _FakeServices(service_handler, self.timeline)
        self._tasks: list[asyncio.Task] = []

    def async_create_task(self, coro, name=None):
        task = asyncio.create_task(coro, name=name)
        self._tasks.append(task)
        return task


class _FakeSession:
    def __init__(self, is_open: bool = True) -> None:
        self.is_open = is_open


class _FakeContextManager:
    def __init__(self, session: _FakeSession) -> None:
        self._session = session
        self.exited = False

    async def __aenter__(self):
        return self._session

    async def __aexit__(self, *_args):
        self.exited = True
        self._session.is_open = False


class _FakeClient:
    def __init__(self, session: _FakeSession | None = None) -> None:
        self.session = session or _FakeSession()
        self.cm = _FakeContextManager(self.session)

    def connect(self, _config):
        return self.cm


class _RecordingChatLog:
    def __init__(self) -> None:
        self.content: list[str] = []
        self.delta_stream_called = False

    def async_add_assistant_content_without_tools(self, content) -> None:
        self.content.append(content.content)

    async def async_add_delta_content_stream(self, _entity_id, deltas):
        self.delta_stream_called = True
        async for delta in deltas:
            if "content" in delta:
                self.content.append(delta["content"])
            yield delta


def _make_config_entry(routes: list[ExternalSpeakerRoute], **extra_options):
    return SimpleNamespace(
        entry_id="entry-1",
        title="Gemini Live",
        data={
            CONF_PROVIDER: PROVIDER_GEMINI,
            CONF_API_KEY: "test-key",
            CONF_MODEL: "gemini-4-live",
            CONF_VOICE: "Puck",
            CONF_LLM_HASS_API: [],
        },
        options={
            CONF_EXTERNAL_SPEAKER_ROUTES: [route.to_dict() for route in routes],
            **extra_options,
        },
    )


def _setup_entry_runtime(hass: _FakeHass, entry, tts_entity: GeminiLiveTTS | None = None):
    manager = LiveSessionManager(idle_timeout=None)
    turn_store = TurnStore()
    coordinator = ExternalSpeakerCoordinator()
    hass.data[DOMAIN] = {
        entry.entry_id: {
            GEMINI_SESSION_MANAGER_KEY: manager,
            GEMINI_TURN_STORE_KEY: turn_store,
            GEMINI_EXTERNAL_COORDINATOR_KEY: coordinator,
            GEMINI_TTS_ENTITY_ID_KEY: TTS_ENTITY_ID,
        }
    }
    if tts_entity is not None:
        tts_entity.hass = hass
        tts_entity.entity_id = TTS_ENTITY_ID
    return manager, turn_store, coordinator


def test_validate_follow_up_action() -> None:
    assert validate_follow_up_action("") == ""
    assert validate_follow_up_action("   ") == ""
    assert (
        validate_follow_up_action(" esphome.respeaker_xvf3800_assistant_start_va ")
        == "esphome.respeaker_xvf3800_assistant_start_va"
    )
    for bad in ("not_a_service", "Domain.service", "a.b.c", "foo.bar baz"):
        with pytest.raises(ValueError):
            validate_follow_up_action(bad)


def test_parse_and_deduplicate_routes_and_clamp_buffer() -> None:
    routes = parse_external_speaker_routes(
        [
            {
                CONF_SATELLITE_ENTITY_ID: SAT_1,
                CONF_MEDIA_PLAYER_ENTITY_ID: MP_1,
                CONF_PLAYBACK_BUFFER: -5,
                CONF_PRE_BUFFER: -1,
                CONF_FOLLOW_UP_ACTION: "bad action",
            },
            {
                CONF_SATELLITE_ENTITY_ID: SAT_2,
                CONF_MEDIA_PLAYER_ENTITY_ID: MP_2,
                CONF_PLAYBACK_BUFFER: 99,
                CONF_PRE_BUFFER: 99,
                CONF_FOLLOW_UP_PREANNOUNCE: True,
            },
            {
                CONF_SATELLITE_ENTITY_ID: SAT_1,
                CONF_MEDIA_PLAYER_ENTITY_ID: "media_player.updated",
                CONF_PLAYBACK_BUFFER: 1.5,
                CONF_PRE_BUFFER: 1.5,
            },
            "invalid",
            {CONF_SATELLITE_ENTITY_ID: SAT_1},
        ]
    )
    assert len(routes) == 2
    assert routes[0].satellite_entity_id == SAT_2
    assert routes[0].playback_buffer == 15.0
    assert routes[0].pre_buffer == 10.0
    assert routes[0].follow_up_preannounce is True
    assert routes[1].satellite_entity_id == SAT_1
    assert routes[1].media_player_entity_id == "media_player.updated"
    assert routes[1].playback_buffer == 1.5
    assert routes[1].pre_buffer == 1.5
    assert routes[1].follow_up_action == ""


def test_find_external_speaker_route_by_satellite_and_device(monkeypatch) -> None:
    registry = _FakeEntityRegistry({SAT_1: DEV_1, SAT_2: DEV_2})
    monkeypatch.setattr(
        "custom_components.gemini_live.external_speaker.er.async_get",
        lambda _hass: registry,
    )
    config = {
        CONF_EXTERNAL_SPEAKER_ROUTES: [
            ExternalSpeakerRoute(SAT_1, MP_1).to_dict(),
            ExternalSpeakerRoute(SAT_2, MP_2).to_dict(),
        ]
    }
    hass = _FakeHass()

    match_sat = find_external_speaker_route(hass, config, SAT_1, None)
    assert match_sat is not None
    assert match_sat[0].media_player_entity_id == MP_1
    assert match_sat[1] == SAT_1
    assert match_sat[2] == DEV_1

    match_dev = find_external_speaker_route(hass, config, None, DEV_2)
    assert match_dev is not None
    assert match_dev[0].media_player_entity_id == MP_2
    assert match_dev[1] == SAT_2
    assert match_dev[2] == DEV_2

    assert find_external_speaker_route(hass, config, "assist_satellite.other", "other-dev") is None


def test_playback_tracker_and_wav_duration() -> None:
    pcm = b"\x00\x01" * 12000  # 0.5 s at 24 kHz mono 16-bit
    wav_bytes = pcm_to_wav(pcm, 24000)
    assert wav_duration_seconds(wav_bytes) == pytest.approx(0.5)
    assert wav_duration_seconds(b"") == 0.0
    assert wav_duration_seconds(b"not-a-wav") == 0.0

    tracker = PlaybackTracker()
    tracker.mark_started()
    tracker.add_pcm_bytes(len(pcm), 24000)
    assert tracker.audio_duration_seconds == pytest.approx(0.5)
    tracker.set_duration(1.25)
    assert tracker.audio_duration_seconds == pytest.approx(1.25)
    tracker.mark_finished()
    assert tracker.started_event.is_set()
    assert tracker.finished_event.is_set()


@pytest.mark.asyncio
async def test_session_manager_pending_followup_lifecycle() -> None:
    manager = LiveSessionManager(idle_timeout=None)
    client = _FakeClient()
    cfg = LiveConfig(model="m", voice="v", system_instruction="")

    async with manager.acquire("conv-1", client, cfg):
        pass

    manager.register_pending_followup("conv-1", DEV_1, ttl=10.0)
    manager.refresh_pending_followup(DEV_1, ttl=30.0)
    adopted = manager.adopt_pending_followup("conv-2", DEV_1)
    assert adopted == "conv-1"
    assert "conv-2" in manager._connections
    assert "conv-1" not in manager._connections

    # Second adoption returns None because entry was consumed.
    assert manager.adopt_pending_followup("conv-3", DEV_1) is None

    # Expired entry is ignored.
    manager.register_pending_followup("conv-2", DEV_1, ttl=-1.0)
    assert manager.adopt_pending_followup("conv-4", DEV_1) is None

    # async_close purges pending followups pointing to the closed conversation.
    manager.register_pending_followup("conv-2", DEV_1, ttl=30.0)
    await manager.async_close("conv-2")
    assert DEV_1 not in manager._pending_followups
    await manager.async_close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("custom_action", ["", "esphome.respeaker_xvf3800_assistant_start_va"])
async def test_external_speaker_end_to_end_and_followup_adoption(
    monkeypatch, transcribe: bool, custom_action: str
) -> None:
    monkeypatch.setattr(
        "custom_components.gemini_live.tts.supports_tts_interruption",
        lambda: True,
    )
    registry = _FakeEntityRegistry({SAT_1: DEV_1})
    monkeypatch.setattr(
        "custom_components.gemini_live.external_speaker.er.async_get",
        lambda _hass: registry,
    )

    route = ExternalSpeakerRoute(
        satellite_entity_id=SAT_1,
        media_player_entity_id=MP_1,
        playback_buffer=0.0,
        follow_up_action=custom_action,
        follow_up_preannounce=True,
    )
    entry = _make_config_entry([route], **{CONF_FOLLOW_UP_ONLY_AFTER_QUESTION: True})
    tts_entity = GeminiLiveTTS(entry)

    async def handle_service(domain, service, data, _target, _blocking):
        if domain == "tts" and service == "speak":
            async def msg_gen() -> AsyncGenerator[str]:
                yield data["message"]

            response = await tts_entity.async_stream_tts_audio(
                SimpleNamespace(message_gen=msg_gen(), options={})
            )
            chunks = [chunk async for chunk in response.data_gen]
            assert chunks[0] == streaming_wav_header(24000)

    hass = _FakeHass(service_handler=handle_service)
    manager, turn_store, coordinator = _setup_entry_runtime(hass, entry, tts_entity)

    client = _FakeClient()
    async with manager.acquire("conv-1", client, LiveConfig(model="m", voice="v", system_instruction="")):
        pass
    manager.request_listen("conv-1")

    audio_stream = AudioStream(sample_rate=24000)
    await audio_stream.add_chunk(b"\x01\x00" * 240)
    audio_stream.finish()
    text_stream = TextStream() if transcribe else None
    if text_stream is not None:
        text_stream.add_chunk("Which light?")
        text_stream.finish()

    turn_store.add_voice_turn(
        PipelineTurn(
            conversation_id="conv-1",
            user_text="Turn on the light",
            assistant_text="-- gemini live -- turn1",
            audio=audio_stream,
            assistant_text_stream=text_stream,
        )
    )

    agent = GeminiLiveConversationAgent(hass, entry)
    agent.entity_id = "conversation.gemini_live"
    fired: list[tuple[str, str]] = []
    agent._fire_conversation_entry = lambda user, assistant: fired.append((user, assistant))

    chat_log = _RecordingChatLog()
    result = await agent._async_handle_message(
        SimpleNamespace(
            text="Turn on the light",
            language="en",
            conversation_id="conv-1",
            satellite_id=SAT_1,
            device_id=DEV_1,
        ),
        chat_log,
    )

    assert result.response.speech["plain"]["speech"] == ""
    assert result.continue_conversation is False
    assert chat_log.delta_stream_called is False
    assert chat_log.content
    assert fired

    await asyncio.gather(*list(coordinator._tasks.values()), return_exceptions=True)

    assert len(hass.services.calls) == 2
    tts_call = hass.services.calls[0]
    assert tts_call[0:2] == ("tts", "speak")
    assert tts_call[2]["media_player_entity_id"] == MP_1
    assert tts_call[2]["cache"] is False
    assert tts_call[3] == {"entity_id": TTS_ENTITY_ID}

    followup_call = hass.services.calls[1]
    if custom_action:
        assert followup_call[0:2] == ("esphome", "respeaker_xvf3800_assistant_start_va")
    else:
        assert followup_call[0:2] == ("assist_satellite", "start_conversation")
        assert followup_call[2]["preannounce"] is True
        parsed = urlparse(followup_call[2]["start_media_id"])
        token = parse_qs(parsed.query)["message"][0]
        assert token.startswith(GEMINI_LIVE_LISTEN_TOKEN_PREFIX)
        ext, short_wav = await tts_entity.async_get_tts_audio(token, "en")
        assert ext == "wav"
        with wave.open(io.BytesIO(short_wav), "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getnframes() == 800

    # Turn 2 from the same device adopts the open Gemini Live session.
    assert manager.adopt_pending_followup("conv-2", DEV_1) == "conv-1"
    await coordinator.async_close_all()
    await manager.async_close_all()


@pytest.mark.asyncio
async def test_silent_response_and_typed_turn_are_not_redirected(monkeypatch) -> None:
    registry = _FakeEntityRegistry({SAT_1: DEV_1})
    monkeypatch.setattr(
        "custom_components.gemini_live.external_speaker.er.async_get",
        lambda _hass: registry,
    )
    entry = _make_config_entry([ExternalSpeakerRoute(SAT_1, MP_1)])
    hass = _FakeHass()
    manager, turn_store, coordinator = _setup_entry_runtime(hass, entry)

    agent = GeminiLiveConversationAgent(hass, entry)
    agent.entity_id = "conversation.gemini_live"
    agent._fire_conversation_entry = lambda *_args: None

    # 1) silent_response voice turn (audio == b"")
    turn_store.add_voice_turn(
        PipelineTurn(
            conversation_id="conv-silent",
            user_text="Lights off",
            assistant_text="",
            audio=b"",
            complete_conversation=True,
        )
    )
    silent_result = await agent._async_handle_message(
        SimpleNamespace(
            text="Lights off",
            language="en",
            conversation_id="conv-silent",
            satellite_id=SAT_1,
            device_id=DEV_1,
        ),
        _RecordingChatLog(),
    )
    assert silent_result.continue_conversation is False
    assert hass.services.calls == []

    # 2) Typed Assist turn (no matching voice_turn)
    agent._async_process_text_live = AsyncMock(return_value="Hello from text")
    typed_result = await agent._async_handle_message(
        SimpleNamespace(
            text="Hello",
            language="en",
            conversation_id="conv-typed",
            satellite_id=SAT_1,
            device_id=DEV_1,
        ),
        _RecordingChatLog(),
    )
    assert typed_result.response.speech["plain"]["speech"] == "Hello from text"
    assert hass.services.calls == []
    await coordinator.async_close_all()
    await manager.async_close_all()


@pytest.mark.asyncio
async def test_audio_stream_wait_for_buffer() -> None:
    # 1) Waits until min_bytes arrives while streaming (returns False)
    stream = AudioStream(max_buffer_bytes=None, sample_rate=24000)
    waiter = asyncio.create_task(stream.async_wait_for_buffer(100, timeout=1.0))
    await asyncio.sleep(0)
    assert not waiter.done()
    await stream.add_chunk(b"\x01" * 40)
    await asyncio.sleep(0)
    assert not waiter.done()
    await stream.add_chunk(b"\x01" * 60)
    assert await asyncio.wait_for(waiter, timeout=1.0) is False

    # 2) Returns True early when finish() is called before min_bytes
    short_stream = AudioStream(max_buffer_bytes=None, sample_rate=24000)
    short_waiter = asyncio.create_task(
        short_stream.async_wait_for_buffer(500, timeout=1.0)
    )
    await short_stream.add_chunk(b"\x02" * 20)
    short_stream.finish()
    assert await asyncio.wait_for(short_waiter, timeout=1.0) is True

    # 3) Caps target at max_buffer_bytes under barge-in backpressure (no deadlock)
    bp_stream = AudioStream(
        max_buffer_bytes=100, pause_before_consumer=True, sample_rate=16000
    )
    bp_waiter = asyncio.create_task(bp_stream.async_wait_for_buffer(1000, timeout=1.0))
    await bp_stream.add_chunk(b"\x03" * 100)
    assert await asyncio.wait_for(bp_waiter, timeout=1.0) is False


@pytest.mark.asyncio
async def test_external_speaker_pre_buffer_short_and_streaming() -> None:
    coord = ExternalSpeakerCoordinator()
    mgr = LiveSessionManager(idle_timeout=None)

    # 1) Short stream finishes during pre-buffer -> finite WAV bytes in turn_store
    short_store = TurnStore()
    received_short = []
    short_tracker = PlaybackTracker()

    async def handle_short(domain, service, data, _target, _blocking):
        if domain == "tts" and service == "speak":
            audio, tracker = short_store.take_audio_with_tracker(data["message"])
            received_short.append(audio)
            assert tracker is short_tracker
            tracker.mark_started()
            tracker.set_duration(wav_duration_seconds(audio))
            tracker.mark_finished()

    h_short = _FakeHass(service_handler=handle_short)
    short_stream = AudioStream(max_buffer_bytes=None, sample_rate=24000)
    pcm_short = b"\x01\x00" * 240  # 10 ms at 24 kHz
    await short_stream.add_chunk(pcm_short)
    short_stream.finish()
    fut_short = asyncio.get_running_loop().create_future()
    fut_short.set_result(False)

    t_short = coord.schedule_delivery(
        h_short,
        route=ExternalSpeakerRoute(SAT_1, MP_1, playback_buffer=0.0, pre_buffer=1.0),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-pre-short",
        audio=short_stream,
        tracker=short_tracker,
        conversation_id="conv-pre-short",
        session_manager=mgr,
        follow_up_future=fut_short,
        response_timeout=30.0,
        turn_store=short_store,
    )
    await asyncio.wait_for(t_short, timeout=2.0)
    assert len(received_short) == 1
    assert isinstance(received_short[0], bytes)
    with wave.open(io.BytesIO(received_short[0]), "rb") as w:
        assert w.getframerate() == 24000
        assert w.readframes(w.getnframes()) == pcm_short

    # 2) Long stream hits pre-buffer while still open -> tts.speak starts before finish
    long_store = TurnStore()
    received_long = []
    speak_started = asyncio.Event()
    long_tracker = PlaybackTracker()

    async def handle_long(domain, service, data, _target, _blocking):
        if domain == "tts" and service == "speak":
            audio, tracker = long_store.take_audio_with_tracker(data["message"])
            received_long.append(audio)
            speak_started.set()
            tracker.mark_started()
            chunks = [chunk async for chunk in audio.async_chunks()]
            tracker.add_pcm_bytes(sum(len(c) for c in chunks), 24000)
            tracker.mark_finished()

    h_long = _FakeHass(service_handler=handle_long)
    long_stream = AudioStream(max_buffer_bytes=None, sample_rate=24000)
    # 0.5 s at 24 kHz mono 16-bit = 24000 bytes
    fut_long = asyncio.get_running_loop().create_future()
    fut_long.set_result(False)
    t_long = coord.schedule_delivery(
        h_long,
        route=ExternalSpeakerRoute(
            SAT_1,
            MP_1,
            playback_buffer=0.0,
            pre_buffer=0.5,
            emit_playback_events=True,
        ),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-pre-long",
        audio=long_stream,
        tracker=long_tracker,
        conversation_id="conv-pre-long",
        session_manager=mgr,
        follow_up_future=fut_long,
        response_timeout=30.0,
        turn_store=long_store,
    )
    await long_stream.add_chunk(b"\x02\x00" * 6000)
    await asyncio.sleep(0.05)
    assert not speak_started.is_set()
    # playback_started must fire immediately before pre-buffering completes.
    assert [e[0] for e in h_long.bus.events] == [
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED
    ]
    await long_stream.add_chunk(b"\x02\x00" * 6000)
    await asyncio.wait_for(speak_started.wait(), timeout=1.0)
    assert isinstance(received_long[0], AudioStream)
    await long_stream.add_chunk(b"\x02\x00" * 1000)
    long_stream.finish()
    await asyncio.wait_for(t_long, timeout=2.0)
    assert [e[0] for e in h_long.bus.events] == [
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED,
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED,
    ]
    assert h_long.bus.events[1][1]["reason"] == "completed"
    assert h_long.timeline.index(
        ("event", EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED)
    ) < h_long.timeline.index(("service", "tts.speak"))

    await coord.async_close_all()
    await mgr.async_close_all()


@pytest.mark.asyncio
async def test_playback_events_emitted_when_enabled() -> None:
    # 1) Disabled by default -> no events emitted
    async def instant_speak(domain, service, *_args):
        if domain == "tts" and service == "speak":
            tr_cur.mark_started()
            tr_cur.set_duration(0.0)
            tr_cur.mark_finished()

    tr_cur = PlaybackTracker()
    hass_off = _FakeHass(service_handler=instant_speak)
    coord = ExternalSpeakerCoordinator()
    mgr = LiveSessionManager(idle_timeout=None)
    fut_off = asyncio.get_running_loop().create_future()
    fut_off.set_result(False)
    t_off = coord.schedule_delivery(
        hass_off,
        route=ExternalSpeakerRoute(SAT_1, MP_1, playback_buffer=0.0),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-off",
        audio=b"wav",
        tracker=tr_cur,
        conversation_id="conv-off",
        session_manager=mgr,
        follow_up_future=fut_off,
        response_timeout=30.0,
    )
    await asyncio.wait_for(t_off, timeout=1.0)
    assert hass_off.bus.events == []

    # 2) Enabled, non-follow-up -> started + finished (reason=completed, follow_up=False)
    tr_cur = PlaybackTracker()
    hass_nf = _FakeHass(service_handler=instant_speak)
    fut_nf = asyncio.get_running_loop().create_future()
    fut_nf.set_result(False)
    t_nf = coord.schedule_delivery(
        hass_nf,
        route=ExternalSpeakerRoute(
            SAT_1, MP_1, playback_buffer=0.0, emit_playback_events=True
        ),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-nf",
        audio=b"wav",
        tracker=tr_cur,
        conversation_id="conv-nf",
        session_manager=mgr,
        follow_up_future=fut_nf,
        response_timeout=30.0,
    )
    await asyncio.wait_for(t_nf, timeout=1.0)
    assert [e[0] for e in hass_nf.bus.events] == [
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED,
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED,
    ]
    assert hass_nf.bus.events[1][1]["reason"] == "completed"
    assert hass_nf.bus.events[1][1]["follow_up"] is False
    assert hass_nf.bus.events[1][1]["satellite_entity_id"] == SAT_1

    # 3) Enabled, follow-up -> finished fires BEFORE follow_up_action
    tr_cur = PlaybackTracker()
    hass_fu = _FakeHass(service_handler=instant_speak)
    fut_fu = asyncio.get_running_loop().create_future()
    fut_fu.set_result(True)
    t_fu = coord.schedule_delivery(
        hass_fu,
        route=ExternalSpeakerRoute(
            SAT_1,
            MP_1,
            playback_buffer=0.0,
            follow_up_action="esphome.respeaker_xvf3800_assistant_start_va",
            emit_playback_events=True,
        ),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-fu",
        audio=b"wav",
        tracker=tr_cur,
        conversation_id="conv-fu",
        session_manager=mgr,
        follow_up_future=fut_fu,
        response_timeout=30.0,
    )
    await asyncio.wait_for(t_fu, timeout=1.0)
    assert hass_fu.bus.events[1][1]["reason"] == "completed"
    assert hass_fu.bus.events[1][1]["follow_up"] is True
    assert hass_fu.timeline.index(
        ("event", EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED)
    ) < hass_fu.timeline.index(
        ("service", "esphome.respeaker_xvf3800_assistant_start_va")
    )

    # 4) Early cancel -> finished fires with reason=cancelled
    tr_cur = PlaybackTracker()
    tr_cur.mark_started()
    tr_cur.set_duration(10.0)
    tr_cur.mark_finished()
    hass_cancel = _FakeHass()
    fut_cancel = asyncio.get_running_loop().create_future()
    fut_cancel.set_result(True)
    t_cancel = coord.schedule_delivery(
        hass_cancel,
        route=ExternalSpeakerRoute(
            SAT_1, MP_1, playback_buffer=5.0, emit_playback_events=True
        ),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-c",
        audio=b"wav",
        tracker=tr_cur,
        conversation_id="conv-c",
        session_manager=mgr,
        follow_up_future=fut_cancel,
        response_timeout=30.0,
    )
    for _ in range(10):
        if hass_cancel.bus.events:
            break
        await asyncio.sleep(0)
    assert [e[0] for e in hass_cancel.bus.events] == [
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED
    ]
    coord.cancel_for_device(DEV_1)
    with pytest.raises(asyncio.CancelledError):
        await t_cancel
    assert [e[0] for e in hass_cancel.bus.events] == [
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED,
        EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED,
    ]
    assert hass_cancel.bus.events[1][1]["reason"] == "cancelled"
    await coord.async_close_all()
    await mgr.async_close_all()


@pytest.mark.asyncio
async def test_slow_blocking_tts_speak_does_not_delay_followup() -> None:
    release_speak = asyncio.Event()
    speak_started = asyncio.Event()
    followup_called = asyncio.Event()
    tracker = PlaybackTracker()

    async def slow_service(domain, service, *_args):
        if domain == "tts" and service == "speak":
            speak_started.set()
            tracker.mark_started()
            tracker.set_duration(0.0)
            tracker.mark_finished()
            await release_speak.wait()
        elif domain == "esphome" and service == "respeaker_xvf3800_assistant_start_va":
            followup_called.set()

    hass = _FakeHass(service_handler=slow_service)
    coordinator = ExternalSpeakerCoordinator()
    manager = LiveSessionManager(idle_timeout=None)
    client = _FakeClient()
    async with manager.acquire(
        "conv-slow", client, LiveConfig(model="m", voice="v", system_instruction="")
    ):
        pass
    manager.register_pending_followup("conv-slow", DEV_1)

    follow_up_future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
    follow_up_future.set_result(True)

    task = coordinator.schedule_delivery(
        hass,
        route=ExternalSpeakerRoute(
            SAT_1,
            MP_1,
            playback_buffer=0.0,
            follow_up_action="esphome.respeaker_xvf3800_assistant_start_va",
        ),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-slow",
        audio=b"wav",
        tracker=tracker,
        conversation_id="conv-slow",
        session_manager=manager,
        follow_up_future=follow_up_future,
        response_timeout=30.0,
    )

    await asyncio.wait_for(speak_started.wait(), timeout=1.0)
    # Follow-up must trigger even though tts.speak is still blocked on release_speak.
    await asyncio.wait_for(followup_called.wait(), timeout=1.0)
    assert not release_speak.is_set()
    assert len(coordinator._speak_tasks) == 1
    await asyncio.wait_for(task, timeout=1.0)
    assert [call[0:2] for call in hass.services.calls] == [
        ("tts", "speak"),
        ("esphome", "respeaker_xvf3800_assistant_start_va"),
    ]

    release_speak.set()
    await coordinator.async_close_all()
    assert not coordinator._speak_tasks
    await manager.async_close_all()


@pytest.mark.asyncio
async def test_early_wake_word_cancels_pending_external_followup() -> None:
    hass = _FakeHass()
    coordinator = ExternalSpeakerCoordinator()
    manager = LiveSessionManager(idle_timeout=None)
    client = _FakeClient()
    async with manager.acquire("conv-1", client, LiveConfig(model="m", voice="v", system_instruction="")):
        pass
    manager.register_pending_followup("conv-1", DEV_1)

    tracker = PlaybackTracker()
    tracker.mark_started()
    tracker.set_duration(10.0)
    tracker.mark_finished()
    follow_up_future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
    follow_up_future.set_result(True)

    task = coordinator.schedule_delivery(
        hass,
        route=ExternalSpeakerRoute(SAT_1, MP_1, playback_buffer=5.0),
        resolved_satellite_id=SAT_1,
        resolved_device_id=DEV_1,
        tts_entity_id=TTS_ENTITY_ID,
        external_token="-- gemini live -- ext-cancel",
        audio=b"wav",
        tracker=tracker,
        conversation_id="conv-1",
        session_manager=manager,
        follow_up_future=follow_up_future,
        response_timeout=30.0,
    )
    await asyncio.sleep(0)
    assert not task.done()

    coordinator.cancel_for_device(DEV_1)
    with pytest.raises(asyncio.CancelledError):
        await task
    # Only tts.speak ran; delayed follow-up trigger was cancelled.
    assert [call[0:2] for call in hass.services.calls] == [("tts", "speak")]
    assert manager.adopt_pending_followup("conv-2", DEV_1) == "conv-1"
    await coordinator.async_close_all()
    await manager.async_close_all()


@pytest.mark.asyncio
async def test_tts_speak_failure_cleans_up_pending_followup(monkeypatch) -> None:
    registry = _FakeEntityRegistry({SAT_1: DEV_1})
    monkeypatch.setattr(
        "custom_components.gemini_live.external_speaker.er.async_get",
        lambda _hass: registry,
    )

    async def failing_service(domain, service, *_args):
        if domain == "tts" and service == "speak":
            raise RuntimeError("speaker offline")

    entry = _make_config_entry([ExternalSpeakerRoute(SAT_1, MP_1)])
    hass = _FakeHass(service_handler=failing_service)
    manager, turn_store, coordinator = _setup_entry_runtime(hass, entry)

    client = _FakeClient()
    async with manager.acquire("conv-err", client, LiveConfig(model="m", voice="v", system_instruction="")):
        pass
    audio_stream = AudioStream(sample_rate=24000)
    turn_store.add_voice_turn(
        PipelineTurn(
            conversation_id="conv-err",
            user_text="Hi",
            assistant_text="-- gemini live -- err",
            audio=audio_stream,
        )
    )

    agent = GeminiLiveConversationAgent(hass, entry)
    agent.entity_id = "conversation.gemini_live"
    agent._fire_conversation_entry = lambda *_args: None
    await agent._async_handle_message(
        SimpleNamespace(
            text="Hi",
            language="en",
            conversation_id="conv-err",
            satellite_id=SAT_1,
            device_id=DEV_1,
        ),
        _RecordingChatLog(),
    )
    await asyncio.gather(*list(coordinator._tasks.values()), return_exceptions=True)
    await asyncio.gather(*hass._tasks, return_exceptions=True)

    assert DEV_1 not in manager._pending_followups
    assert "conv-err" not in manager._connections
    assert audio_stream._finished is True
    assert len(hass.services.calls) == 1
    await coordinator.async_close_all()
    await manager.async_close_all()


@pytest.mark.asyncio
async def test_options_flow_manages_multiple_routes_and_reconfigure_preserves(
    monkeypatch,
) -> None:
    monkeypatch.setattr("gemini_live.config_flow.llm.async_get_apis", lambda _hass: [])
    entry = SimpleNamespace(
        title="Gemini Live",
        data={
            CONF_PROVIDER: PROVIDER_GEMINI,
            CONF_API_KEY: "key",
            CONF_MODEL: "gemini-3.8-live",
            CONF_VOICE: "Puck",
        },
        options={},
    )
    monkeypatch.setattr(GeminiLiveOptionsFlowHandler, "config_entry", entry)
    flow = GeminiLiveOptionsFlowHandler()
    flow.hass = _FakeHass()
    flow.flow_id = "opt-1"
    flow.handler = "entry-1"

    init_form = await flow.async_step_init()
    init_data = init_form["data_schema"]({CONF_CONFIGURE_EXTERNAL_SPEAKERS: True})
    routes_form = await flow.async_step_init(init_data)
    assert routes_form["step_id"] == "external_speakers"

    # Add route 1
    add_form = await flow.async_step_external_speakers({"action": "add"})
    assert add_form["step_id"] == "external_speaker_route"
    # Invalid action returns error
    bad_form = await flow.async_step_external_speaker_route(
        {
            CONF_SATELLITE_ENTITY_ID: SAT_1,
            CONF_MEDIA_PLAYER_ENTITY_ID: MP_1,
            CONF_PLAYBACK_BUFFER: 2.0,
            CONF_FOLLOW_UP_ACTION: "not valid",
        }
    )
    assert bad_form["errors"] == {CONF_FOLLOW_UP_ACTION: "invalid_follow_up_action"}

    routes_form = await flow.async_step_external_speaker_route(
        {
            CONF_SATELLITE_ENTITY_ID: SAT_1,
            CONF_MEDIA_PLAYER_ENTITY_ID: MP_1,
            CONF_PLAYBACK_BUFFER: 2.5,
            CONF_FOLLOW_UP_ACTION: "esphome.respeaker_xvf3800_assistant_start_va",
            CONF_FOLLOW_UP_PREANNOUNCE: False,
        }
    )
    assert SAT_1 in routes_form["description_placeholders"]["routes_summary"]

    # Add route 2
    await flow.async_step_external_speakers({"action": "add"})
    await flow.async_step_external_speaker_route(
        {
            CONF_SATELLITE_ENTITY_ID: SAT_2,
            CONF_MEDIA_PLAYER_ENTITY_ID: MP_2,
            CONF_PLAYBACK_BUFFER: 1.0,
            CONF_FOLLOW_UP_ACTION: "",
            CONF_FOLLOW_UP_PREANNOUNCE: True,
        }
    )

    # Edit route 1
    await flow.async_step_external_speakers({"action": f"edit:{SAT_1}"})
    await flow.async_step_external_speaker_route(
        {
            CONF_SATELLITE_ENTITY_ID: SAT_1,
            CONF_MEDIA_PLAYER_ENTITY_ID: "media_player.new_living_room",
            CONF_PLAYBACK_BUFFER: 3.0,
            CONF_PRE_BUFFER: 1.5,
            CONF_FOLLOW_UP_ACTION: "",
            CONF_FOLLOW_UP_PREANNOUNCE: True,
            CONF_EMIT_PLAYBACK_EVENTS: True,
        }
    )

    # Remove route 2
    await flow.async_step_external_speakers({"action": f"remove:{SAT_2}"})

    saved = await flow.async_step_external_speakers({"action": "save"})
    assert saved["data"][CONF_EXTERNAL_SPEAKER_ROUTES] == [
        ExternalSpeakerRoute(
            SAT_1, "media_player.new_living_room", 3.0, "", True, True, 1.5
        ).to_dict()
    ]
    assert CONF_CONFIGURE_EXTERNAL_SPEAKERS not in saved["data"]

    # Subsequent options save without opening the route manager preserves routes.
    entry.options = saved["data"]
    flow2 = GeminiLiveOptionsFlowHandler()
    flow2.hass = _FakeHass()
    flow2.flow_id = "opt-2"
    flow2.handler = "entry-1"
    init_form2 = await flow2.async_step_init()
    saved2 = await flow2.async_step_init(
        init_form2["data_schema"]({CONF_CONFIGURE_EXTERNAL_SPEAKERS: False})
    )
    assert saved2["data"][CONF_EXTERNAL_SPEAKER_ROUTES] == saved["data"][CONF_EXTERNAL_SPEAKER_ROUTES]

    # Reconfigure preserves routes in data_updates even though options={}.
    reconf_flow = GeminiLiveConfigFlow()
    reconf_flow.hass = _FakeHass()
    reconf_flow.context = {"source": "reconfigure"}
    reconf_flow.flow_id = "rec-1"
    reconf_flow.handler = "gemini_live"
    monkeypatch.setattr(reconf_flow, "_get_reconfigure_entry", lambda: entry)
    captured = {}
    reconf_flow.async_update_reload_and_abort = lambda _e, data_updates, options: captured.update(
        {"data_updates": data_updates, "options": options}
    ) or {"type": "abort"}
    rec_form = await reconf_flow.async_step_reconfigure()
    await reconf_flow.async_step_reconfigure(rec_form["data_schema"]({}))
    assert captured["options"] == {}
    assert captured["data_updates"][CONF_EXTERNAL_SPEAKER_ROUTES] == saved["data"][CONF_EXTERNAL_SPEAKER_ROUTES]
