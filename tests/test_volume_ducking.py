"""Tests for multi-player, per-satellite volume ducking."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.const import CONF_LLM_HASS_API

from gemini_live.config_flow import (
    GeminiLiveConfigFlow,
    GeminiLiveOptionsFlowHandler,
)
from gemini_live.const import (
    CONF_API_KEY,
    CONF_CONFIGURE_EXTERNAL_SPEAKERS,
    CONF_CONFIGURE_VOLUME_DUCKING,
    CONF_DUCKING_ACTIVE_STATES,
    CONF_DUCKING_FADE_DURATION,
    CONF_DUCKING_MIN_VOLUME,
    CONF_DUCKING_MODE,
    CONF_DUCKING_PHASE,
    CONF_DUCKING_RESTORE_DELAY,
    CONF_DUCKING_VOLUME,
    CONF_EXTERNAL_SPEAKER_ROUTES,
    CONF_MEDIA_PLAYER_ENTITY_ID,
    CONF_MODEL,
    CONF_PLAYBACK_BUFFER,
    CONF_PROVIDER,
    CONF_SATELLITE_ENTITY_ID,
    CONF_VOICE,
    CONF_VOLUME_DUCKING_RULES,
    DOMAIN,
    DUCKING_ACTIVE_ALWAYS,
    DUCKING_ACTIVE_PLAYING,
    DUCKING_ACTIVE_PLAYING_OR_ON,
    DUCKING_MODE_ABSOLUTE,
    DUCKING_MODE_MUTE,
    DUCKING_MODE_PAUSE,
    DUCKING_MODE_RELATIVE,
    DUCKING_PHASE_FULL_TURN,
    DUCKING_PHASE_LISTENING_ONLY,
    GEMINI_DUCKING_MANAGER_KEY,
    GEMINI_EXTERNAL_COORDINATOR_KEY,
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
)
from gemini_live.runtime import AudioStream, LiveSessionManager, PipelineTurn, TurnStore
from gemini_live.volume_ducking import (
    VolumeDuckingManager,
    VolumeDuckingRule,
    find_volume_ducking_rules,
    parse_volume_ducking_rules,
)

SAT_1 = "assist_satellite.living_room"
DEV_1 = "dev-living"
SAT_2 = "assist_satellite.kitchen"
DEV_2 = "dev-kitchen"
MP_TV = "media_player.lg_tv"
MP_SONOS = "media_player.sonos_arc"
MP_KITCHEN = "media_player.sonos_kitchen"
MP_OFFLINE = "media_player.offline"


class _FakeEntityRegistry:
    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = mapping

    def async_get(self, entity_id: str):
        dev = self._mapping.get(entity_id)
        return SimpleNamespace(entity_id=entity_id, device_id=dev) if dev else None


class _FakeStates:
    def __init__(self, initial: dict[str, tuple[str, dict]] | None = None) -> None:
        self._states: dict[str, SimpleNamespace] = {}
        for entity_id, (state, attrs) in (initial or {}).items():
            self.set(entity_id, state, attrs)

    def set(self, entity_id: str, state: str, attrs: dict | None = None) -> None:
        self._states[entity_id] = SimpleNamespace(
            entity_id=entity_id, state=state, attributes=dict(attrs or {})
        )

    def get(self, entity_id: str):
        return self._states.get(entity_id)


class _FakeServices:
    def __init__(self, states: _FakeStates, *, auto_apply: bool = True, fail_on: set[str] | None = None) -> None:
        self.calls: list[tuple[str, str, dict, dict | None]] = []
        self._states = states
        self._auto_apply = auto_apply
        self._fail_on = fail_on or set()

    async def async_call(self, domain, service, data=None, *, target=None, blocking=False):
        payload = dict(data or {})
        entity_id = (target or {}).get("entity_id")
        self.calls.append((domain, service, payload, target))
        if entity_id in self._fail_on:
            raise RuntimeError(f"{entity_id} failed")
        if self._auto_apply and domain == "media_player" and entity_id:
            st = self._states.get(entity_id)
            if st is None:
                return
            attrs = dict(st.attributes)
            if service == "volume_set":
                attrs["volume_level"] = payload["volume_level"]
                self._states.set(entity_id, st.state, attrs)
            elif service == "volume_mute":
                attrs["is_volume_muted"] = payload["is_volume_muted"]
                self._states.set(entity_id, st.state, attrs)
            elif service == "media_pause":
                self._states.set(entity_id, "paused", attrs)
            elif service == "media_play":
                self._states.set(entity_id, "playing", attrs)


class _FakeBus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def async_fire(self, event_type: str, event_data: dict | None = None) -> None:
        self.events.append((event_type, dict(event_data or {})))


class _FakeHass:
    def __init__(self, initial_states: dict[str, tuple[str, dict]] | None = None, **svc_kwargs) -> None:
        self.data = {}
        self.states = _FakeStates(initial_states)
        self.services = _FakeServices(self.states, **svc_kwargs)
        self.bus = _FakeBus()
        self._tasks: list[asyncio.Task] = []

    def async_create_task(self, coro, name=None):
        task = asyncio.create_task(coro, name=name)
        self._tasks.append(task)
        return task


class _RecordingChatLog:
    def __init__(self) -> None:
        self.content: list[str] = []

    def async_add_assistant_content_without_tools(self, content) -> None:
        self.content.append(content.content)

    async def async_add_delta_content_stream(self, _eid, deltas):
        async for d in deltas:
            if "content" in d:
                self.content.append(d["content"])
            yield d


async def _flush_tasks(hass: _FakeHass) -> None:
    while pending := [t for t in hass._tasks if not t.done()]:
        await asyncio.gather(*pending, return_exceptions=True)


def test_parse_clamp_and_per_satellite_override(monkeypatch) -> None:
    registry = _FakeEntityRegistry({SAT_1: DEV_1, SAT_2: DEV_2})
    monkeypatch.setattr(
        "custom_components.gemini_live.volume_ducking.er.async_get",
        lambda _hass: registry,
    )
    rules = parse_volume_ducking_rules(
        [
            {
                CONF_MEDIA_PLAYER_ENTITY_ID: MP_SONOS,
                CONF_DUCKING_MODE: DUCKING_MODE_RELATIVE,
                CONF_DUCKING_VOLUME: 150,
                CONF_DUCKING_MIN_VOLUME: -10,
                CONF_DUCKING_RESTORE_DELAY: 99,
                CONF_DUCKING_FADE_DURATION: 99,
            },
            {
                CONF_SATELLITE_ENTITY_ID: SAT_1,
                CONF_MEDIA_PLAYER_ENTITY_ID: MP_SONOS,
                CONF_DUCKING_MODE: DUCKING_MODE_MUTE,
            },
            {
                CONF_SATELLITE_ENTITY_ID: SAT_2,
                CONF_MEDIA_PLAYER_ENTITY_ID: MP_SONOS,
                CONF_DUCKING_MODE: DUCKING_MODE_PAUSE,
            },
            {CONF_MEDIA_PLAYER_ENTITY_ID: MP_TV, CONF_DUCKING_MODE: "bogus"},
        ]
    )
    assert len(rules) == 4
    assert rules[0].volume_level == 100
    assert rules[0].min_volume == 0
    assert rules[0].restore_delay == 10.0
    assert rules[0].fade_duration == 5.0
    assert rules[3].mode == DUCKING_MODE_RELATIVE

    cfg = {CONF_VOLUME_DUCKING_RULES: [r.to_dict() for r in rules]}
    hass = _FakeHass()

    sat1_rules = {
        r.media_player_entity_id: r
        for r in find_volume_ducking_rules(hass, cfg, SAT_1, None)
    }
    assert sat1_rules[MP_SONOS].mode == DUCKING_MODE_MUTE
    assert sat1_rules[MP_TV].mode == DUCKING_MODE_RELATIVE

    sat2_rules = {
        r.media_player_entity_id: r
        for r in find_volume_ducking_rules(hass, cfg, None, DEV_2)
    }
    assert sat2_rules[MP_SONOS].mode == DUCKING_MODE_PAUSE


@pytest.mark.asyncio
async def test_all_modes_active_states_and_never_raises_volume() -> None:
    hass = _FakeHass(
        {
            MP_SONOS: ("playing", {"volume_level": 0.40, "is_volume_muted": False}),
            MP_TV: ("on", {"volume_level": 0.10, "is_volume_muted": False}),
            MP_KITCHEN: ("playing", {"volume_level": 0.50, "is_volume_muted": False}),
            MP_OFFLINE: ("unavailable", {"volume_level": 0.50}),
            "media_player.muted": ("idle", {"volume_level": 0.30, "is_volume_muted": False}),
            "media_player.quiet": ("playing", {"volume_level": 0.08, "is_volume_muted": False}),
        },
        fail_on={MP_OFFLINE},
    )
    mgr = VolumeDuckingManager()
    cfg = {
        CONF_VOLUME_DUCKING_RULES: [
            VolumeDuckingRule(MP_SONOS, mode=DUCKING_MODE_RELATIVE, volume_level=30, min_volume=15, restore_delay=0.0).to_dict(),
            VolumeDuckingRule(MP_TV, mode=DUCKING_MODE_ABSOLUTE, volume_level=20, active_states=DUCKING_ACTIVE_PLAYING_OR_ON, restore_delay=0.0).to_dict(),
            VolumeDuckingRule(MP_KITCHEN, mode=DUCKING_MODE_PAUSE, active_states=DUCKING_ACTIVE_PLAYING, restore_delay=0.0).to_dict(),
            VolumeDuckingRule("media_player.muted", mode=DUCKING_MODE_MUTE, active_states=DUCKING_ACTIVE_ALWAYS, restore_delay=0.0).to_dict(),
            VolumeDuckingRule("media_player.quiet", mode=DUCKING_MODE_ABSOLUTE, volume_level=15, active_states=DUCKING_ACTIVE_PLAYING, restore_delay=0.0).to_dict(),
            VolumeDuckingRule(MP_OFFLINE, mode=DUCKING_MODE_RELATIVE, volume_level=30, active_states=DUCKING_ACTIVE_ALWAYS, restore_delay=0.0).to_dict(),
        ]
    }
    mgr.start_turn(hass, cfg, conversation_id="c1")
    await _flush_tasks(hass)

    # min_volume=15% overrides 40% * 30% = 12%
    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.15)
    # TV at 10% must NOT be raised to 20%; quiet at 8% must NOT be raised to 15%
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.10)
    assert hass.states.get("media_player.quiet").attributes["volume_level"] == pytest.approx(0.08)
    assert hass.states.get(MP_KITCHEN).state == "paused"
    assert hass.states.get("media_player.muted").attributes["is_volume_muted"] is True

    mgr.finish_turn(hass, "c1")
    await _flush_tasks(hass)

    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.40)
    assert hass.states.get(MP_KITCHEN).state == "playing"
    assert hass.states.get("media_player.muted").attributes["is_volume_muted"] is False
    await mgr.async_close_all(hass)


@pytest.mark.asyncio
async def test_listening_only_followup_continuity_refcount_and_external_override(monkeypatch) -> None:
    registry = _FakeEntityRegistry({SAT_1: DEV_1, SAT_2: DEV_2})
    monkeypatch.setattr(
        "custom_components.gemini_live.volume_ducking.er.async_get",
        lambda _hass: registry,
    )
    hass = _FakeHass(
        {
            MP_SONOS: ("playing", {"volume_level": 0.50, "is_volume_muted": False}),
            MP_TV: ("on", {"volume_level": 0.60, "is_volume_muted": False}),
        }
    )
    mgr = VolumeDuckingManager()
    cfg = {
        CONF_VOLUME_DUCKING_RULES: [
            VolumeDuckingRule(MP_SONOS, mode=DUCKING_MODE_RELATIVE, volume_level=40, phase=DUCKING_PHASE_LISTENING_ONLY, restore_delay=0.0).to_dict(),
            VolumeDuckingRule(MP_TV, mode=DUCKING_MODE_ABSOLUTE, volume_level=20, active_states=DUCKING_ACTIVE_PLAYING_OR_ON, phase=DUCKING_PHASE_FULL_TURN, restore_delay=0.0).to_dict(),
        ]
    }
    # Turn 1 starts on SAT_1
    mgr.start_turn(hass, cfg, conversation_id="c1", device_id=DEV_1)
    await _flush_tasks(hass)
    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.20)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.20)

    # End listening restores MP_SONOS while keeping MP_TV ducked
    mgr.end_listening(hass, "c1")
    await _flush_tasks(hass)
    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.50)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.20)

    # Hold for follow-up keeps MP_TV ducked with zero bounce into Turn 2
    mgr.hold_for_followup(hass, "c1", DEV_1, ttl=10.0)
    mgr.start_turn(hass, cfg, conversation_id="c2", device_id=DEV_1)
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.20)
    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.20)

    # Overlapping turn on SAT_2 shares MP_TV ref-count
    mgr.start_turn(hass, cfg, conversation_id="c3", device_id=DEV_2)
    await _flush_tasks(hass)
    mgr.finish_turn(hass, "c2")
    await _flush_tasks(hass)
    # Still ducked because c3 still holds it
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.20)

    # User manually changes MP_TV volume while ducked -> restore must NOT overwrite it
    hass.states.set(MP_TV, "on", {"volume_level": 0.42, "is_volume_muted": False})
    mgr.finish_turn(hass, "c3")
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.42)
    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.50)
    await mgr.async_close_all(hass)


@pytest.mark.asyncio
async def test_fade_duration_and_unload_restore() -> None:
    hass = _FakeHass({MP_SONOS: ("playing", {"volume_level": 0.50})})
    mgr = VolumeDuckingManager()
    cfg = {
        CONF_VOLUME_DUCKING_RULES: [
            VolumeDuckingRule(
                MP_SONOS,
                mode=DUCKING_MODE_ABSOLUTE,
                volume_level=10,
                restore_delay=5.0,
                fade_duration=0.3,
            ).to_dict()
        ]
    }
    mgr.start_turn(hass, cfg, conversation_id="cf")
    await _flush_tasks(hass)
    vol_calls = [c[2]["volume_level"] for c in hass.services.calls if c[1] == "volume_set"]
    assert len(vol_calls) >= 2
    assert vol_calls[-1] == pytest.approx(0.10)

    # async_close_all immediately restores even with restore_delay=5.0
    await mgr.async_close_all(hass)
    assert hass.states.get(MP_SONOS).attributes["volume_level"] == pytest.approx(0.50)


@pytest.mark.asyncio
async def test_conversation_onboard_silent_and_external_speaker_ducking(monkeypatch) -> None:
    registry = _FakeEntityRegistry({SAT_1: DEV_1})
    monkeypatch.setattr(
        "custom_components.gemini_live.volume_ducking.er.async_get",
        lambda _hass: registry,
    )
    monkeypatch.setattr(
        "custom_components.gemini_live.external_speaker.er.async_get",
        lambda _hass: registry,
    )

    hass = _FakeHass({MP_TV: ("on", {"volume_level": 0.60})})
    duck_mgr = VolumeDuckingManager()
    turn_store = TurnStore()
    session_mgr = LiveSessionManager(idle_timeout=None)
    coord = ExternalSpeakerCoordinator()
    entry = SimpleNamespace(
        entry_id="e1",
        title="Gemini Live",
        data={
            CONF_PROVIDER: PROVIDER_GEMINI,
            CONF_API_KEY: "k",
            CONF_MODEL: "gemini-4-live",
            CONF_VOICE: "Puck",
            CONF_LLM_HASS_API: [],
        },
        options={
            CONF_VOLUME_DUCKING_RULES: [
                VolumeDuckingRule(
                    MP_TV,
                    satellite_entity_id=SAT_1,
                    mode=DUCKING_MODE_ABSOLUTE,
                    volume_level=20,
                    active_states=DUCKING_ACTIVE_PLAYING_OR_ON,
                    restore_delay=0.0,
                ).to_dict()
            ],
            CONF_EXTERNAL_SPEAKER_ROUTES: [
                ExternalSpeakerRoute(SAT_1, MP_SONOS, playback_buffer=0.0).to_dict()
            ],
        },
    )
    hass.data[DOMAIN] = {
        "e1": {
            GEMINI_SESSION_MANAGER_KEY: session_mgr,
            GEMINI_TURN_STORE_KEY: turn_store,
            GEMINI_EXTERNAL_COORDINATOR_KEY: coord,
            GEMINI_DUCKING_MANAGER_KEY: duck_mgr,
            GEMINI_TTS_ENTITY_ID_KEY: "tts.gemini_live",
        }
    }
    agent = GeminiLiveConversationAgent(hass, entry)
    agent.entity_id = "conversation.gemini_live"
    agent._fire_conversation_entry = lambda *_a: None

    # 1) Typed turn does NOT duck
    agent._async_process_text_live = AsyncMock(return_value="Hi")
    await agent._async_handle_message(
        SimpleNamespace(text="Hi", language="en", conversation_id="ct", satellite_id=SAT_1, device_id=DEV_1),
        _RecordingChatLog(),
    )
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.60)

    # 2) silent_response restores immediately
    duck_mgr.start_turn(hass, {**entry.data, **entry.options}, conversation_id="cs", device_id=DEV_1)
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.20)
    turn_store.add_voice_turn(PipelineTurn("cs", "Lights off", "", b"", complete_conversation=True))
    await agent._async_handle_message(
        SimpleNamespace(text="Lights off", language="en", conversation_id="cs", satellite_id=SAT_1, device_id=DEV_1),
        _RecordingChatLog(),
    )
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.60)

    # 3) External speaker delivery restores after stream completes even with emit_playback_events=False
    async def instant_speak(domain, service, data, *_a):
        if domain == "tts" and service == "speak":
            _audio, trk = turn_store.take_audio_with_tracker(data["message"])
            trk.mark_started()
            trk.set_duration(0.0)
            trk.mark_finished()

    orig_call = hass.services.async_call

    async def wrapped_call(domain, service, data=None, *, target=None, blocking=False):
        await orig_call(domain, service, data, target=target, blocking=blocking)
        await instant_speak(domain, service, data or {})

    hass.services.async_call = wrapped_call
    duck_mgr.start_turn(hass, {**entry.data, **entry.options}, conversation_id="ce", device_id=DEV_1)
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.20)
    ast = AudioStream(sample_rate=24000)
    await ast.add_chunk(b"\x01\x00" * 100)
    ast.finish()
    turn_store.add_voice_turn(PipelineTurn("ce", "Time?", "-- gemini live -- e", ast, complete_conversation=True))
    await agent._async_handle_message(
        SimpleNamespace(text="Time?", language="en", conversation_id="ce", satellite_id=SAT_1, device_id=DEV_1),
        _RecordingChatLog(),
    )
    await asyncio.gather(*list(coord._tasks.values()), return_exceptions=True)
    await _flush_tasks(hass)
    assert hass.states.get(MP_TV).attributes["volume_level"] == pytest.approx(0.60)
    await coord.async_close_all()
    await duck_mgr.async_close_all(hass)
    await session_mgr.async_close_all()


@pytest.mark.asyncio
async def test_options_flow_ducking_chaining_and_reconfigure_preserve(monkeypatch) -> None:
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
    flow.flow_id = "opt-d1"
    flow.handler = "entry-1"

    f0 = await flow.async_step_init()
    step_ext = await flow.async_step_init(
        f0["data_schema"](
            {CONF_CONFIGURE_EXTERNAL_SPEAKERS: True, CONF_CONFIGURE_VOLUME_DUCKING: True}
        )
    )
    assert step_ext["step_id"] == "external_speakers"
    await flow.async_step_external_speakers({"action": "add"})
    await flow.async_step_external_speaker_route(
        {
            CONF_SATELLITE_ENTITY_ID: SAT_1,
            CONF_MEDIA_PLAYER_ENTITY_ID: MP_SONOS,
            CONF_PLAYBACK_BUFFER: 1.0,
        }
    )
    step_duck = await flow.async_step_external_speakers({"action": "save"})
    assert step_duck["step_id"] == "volume_ducking"

    await flow.async_step_volume_ducking({"action": "add"})
    await flow.async_step_volume_ducking_rule(
        {
            CONF_SATELLITE_ENTITY_ID: SAT_1,
            CONF_MEDIA_PLAYER_ENTITY_ID: MP_TV,
            CONF_DUCKING_MODE: DUCKING_MODE_ABSOLUTE,
            CONF_DUCKING_VOLUME: 15,
            CONF_DUCKING_ACTIVE_STATES: DUCKING_ACTIVE_PLAYING_OR_ON,
            CONF_DUCKING_PHASE: DUCKING_PHASE_FULL_TURN,
            CONF_DUCKING_RESTORE_DELAY: 1.0,
            CONF_DUCKING_FADE_DURATION: 0.5,
        }
    )
    await flow.async_step_volume_ducking({"action": "add"})
    await flow.async_step_volume_ducking_rule(
        {
            CONF_SATELLITE_ENTITY_ID: None,
            CONF_MEDIA_PLAYER_ENTITY_ID: MP_SONOS,
            CONF_DUCKING_MODE: DUCKING_MODE_RELATIVE,
            CONF_DUCKING_VOLUME: 30,
            CONF_DUCKING_MIN_VOLUME: 5,
            CONF_DUCKING_ACTIVE_STATES: DUCKING_ACTIVE_PLAYING,
            CONF_DUCKING_PHASE: DUCKING_PHASE_LISTENING_ONLY,
            CONF_DUCKING_RESTORE_DELAY: 0.5,
            CONF_DUCKING_FADE_DURATION: 0.0,
        }
    )
    saved = await flow.async_step_volume_ducking({"action": "save"})
    assert CONF_CONFIGURE_VOLUME_DUCKING not in saved["data"]
    assert CONF_CONFIGURE_EXTERNAL_SPEAKERS not in saved["data"]
    assert len(saved["data"][CONF_VOLUME_DUCKING_RULES]) == 2
    assert len(saved["data"][CONF_EXTERNAL_SPEAKER_ROUTES]) == 1

    # Preserve on subsequent options save and reconfigure
    entry.options = saved["data"]
    flow2 = GeminiLiveOptionsFlowHandler()
    flow2.hass = _FakeHass()
    f2 = await flow2.async_step_init()
    saved2 = await flow2.async_step_init(f2["data_schema"]({}))
    assert saved2["data"][CONF_VOLUME_DUCKING_RULES] == saved["data"][CONF_VOLUME_DUCKING_RULES]

    reconf = GeminiLiveConfigFlow()
    reconf.hass = _FakeHass()
    reconf.context = {"source": "reconfigure"}
    monkeypatch.setattr(reconf, "_get_reconfigure_entry", lambda: entry)
    captured = {}
    reconf.async_update_reload_and_abort = lambda _e, data_updates, options: captured.update(
        {"data_updates": data_updates, "options": options}
    ) or {"type": "abort"}
    rf = await reconf.async_step_reconfigure()
    await reconf.async_step_reconfigure(rf["data_schema"]({}))
    assert captured["options"] == {}
    assert captured["data_updates"][CONF_VOLUME_DUCKING_RULES] == saved["data"][CONF_VOLUME_DUCKING_RULES]
