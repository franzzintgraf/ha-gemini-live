"""Tests for the Gemini Live adapter's barge-in behaviour."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from google.genai import types

from gemini_live.gemini import (
    GeminiLiveClient,
    GeminiLiveSession,
    GeminiVoice,
    _gemini_config,
    async_create_gemini_client,
    async_list_gemini_voices,
)
from gemini_live.live import LiveConfig, LiveEvent, LiveTool


def _make_config(**overrides) -> LiveConfig:
    defaults = {"model": "m", "voice": "v", "system_instruction": "s"}
    defaults.update(overrides)
    return LiveConfig(**defaults)


def _server_content(**overrides):
    defaults = {
        "model_turn": None,
        "output_transcription": None,
        "input_transcription": None,
        "interrupted": False,
        "turn_complete": False,
        "interaction_status": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _sdk_response(server_content=None, **attributes):
    return SimpleNamespace(
        tool_call=None,
        server_content=server_content,
        go_away=None,
        session_resumption_update=None,
        **attributes,
    )


class _FakeSDKSession:
    def __init__(self, responses):
        self._responses = responses

    async def receive(self):
        for response in self._responses:
            yield response


class _TurnBoundedFakeSDKSession:
    """Model the SDK returning one iterator per completed server turn."""

    def __init__(self, turns):
        self._turns = iter(turns)
        self.receive_count = 0

    async def receive(self):
        self.receive_count += 1
        for response in next(self._turns, []):
            yield response


class _FakeConnectContext:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *_exc):
        return None


class _FakeSDKClient:
    def __init__(self, session):
        self.context = _FakeConnectContext(session)
        self.aio = SimpleNamespace(
            live=SimpleNamespace(connect=lambda **_kwargs: self.context)
        )


async def _collect(session: GeminiLiveSession) -> list[LiveEvent]:
    return [event async for event in session.receive()]


def test_gemini_config_without_barge_in_uses_manual_activity():
    config = _gemini_config(_make_config())

    assert config["realtime_input_config"] == {
        "automatic_activity_detection": {"disabled": True},
        "activity_handling": "NO_INTERRUPTION",
        "turn_coverage": "TURN_INCLUDES_ONLY_ACTIVITY"
    }


async def test_gemini_manual_audio_boundaries_across_reused_session():
    sdk = SimpleNamespace(send_realtime_input=AsyncMock())
    session = GeminiLiveSession(sdk)

    await session.send_audio(b"first")
    await session.send_audio(b"second")
    await session.end_audio()
    await session.end_audio()
    await session.send_audio(b"next turn")
    await session.end_audio()

    assert sdk.send_realtime_input.await_args_list == [
        call(activity_start=types.ActivityStart()),
        call(audio=types.Blob(data=b"first", mime_type="audio/pcm;rate=16000")),
        call(audio=types.Blob(data=b"second", mime_type="audio/pcm;rate=16000")),
        call(activity_end=types.ActivityEnd()),
        call(activity_start=types.ActivityStart()),
        call(audio=types.Blob(data=b"next turn", mime_type="audio/pcm;rate=16000")),
        call(activity_end=types.ActivityEnd()),
    ]
    assert session.last_outgoing == "realtime activity_end"


async def test_gemini_empty_audio_does_not_open_manual_turn():
    sdk = SimpleNamespace(send_realtime_input=AsyncMock())
    session = GeminiLiveSession(sdk)

    await session.end_audio()
    await session.send_audio(b"")
    await session.end_audio()

    sdk.send_realtime_input.assert_not_awaited()


async def test_gemini_manual_mode_supports_typed_then_voice_turns():
    sdk = SimpleNamespace(
        send_realtime_input=AsyncMock(), send_client_content=AsyncMock()
    )
    session = GeminiLiveSession(sdk)

    await session.send_text("Turn on the lights")

    sdk.send_client_content.assert_awaited_once_with(
        turns={"role": "user", "parts": [{"text": "Turn on the lights"}]},
        turn_complete=True,
    )
    sdk.send_realtime_input.assert_not_awaited()
    assert session.last_outgoing == "client_content text (18 chars)"

    await session.send_audio(b"voice")
    await session.end_audio()
    assert sdk.send_realtime_input.await_args_list[0] == call(
        activity_start=types.ActivityStart()
    )
    assert sdk.send_realtime_input.await_args_list[-1] == call(
        activity_end=types.ActivityEnd()
    )


async def test_gemini_barge_in_keeps_automatic_audio_and_text_activity():
    sdk = SimpleNamespace(
        send_realtime_input=AsyncMock(), send_client_content=AsyncMock()
    )
    session = GeminiLiveSession(sdk, support_barge_in=True)

    await session.send_audio(b"voice")
    await session.end_audio()
    await session.send_text("hello")

    assert sdk.send_realtime_input.await_args_list == [
        call(audio=types.Blob(data=b"voice", mime_type="audio/pcm;rate=16000")),
        call(audio_stream_end=True),
        call(text="hello"),
    ]
    sdk.send_client_content.assert_not_awaited()


def test_gemini_config_barge_in_enables_activity_interruption():
    config = _gemini_config(_make_config(support_barge_in=True))

    realtime_input = config["realtime_input_config"]
    assert realtime_input["automatic_activity_detection"]["disabled"] is False
    assert realtime_input["activity_handling"] == "START_OF_ACTIVITY_INTERRUPTS"
    assert realtime_input["turn_coverage"] == "TURN_INCLUDES_ONLY_ACTIVITY"


def test_gemini_config_barge_in_does_not_change_other_settings():
    legacy = _gemini_config(_make_config())
    barge_in = _gemini_config(_make_config(support_barge_in=True))

    for key in legacy:
        if key != "realtime_input_config":
            assert legacy[key] == barge_in[key]


def test_gemini_config_legacy_tools_have_no_behaviour():
    config = _gemini_config(
        _make_config(
            model="gemini-3.1-flash-live-preview",
            tools=[LiveTool("my_tool", "does things", {"type": "object"})],
        )
    )

    declaration = config["tools"][0]["function_declarations"][0]
    assert "behavior" not in declaration


def test_gemini_config_38_live_tools_opt_into_blocking_behaviour():
    config = _gemini_config(
        _make_config(
            model="gemini-3.8-live",
            tools=[LiveTool("my_tool", "does things", {"type": "object"})],
        )
    )

    declaration = config["tools"][0]["function_declarations"][0]
    assert declaration["behavior"] == "BLOCKING"
    assert "parameters" not in declaration


def test_gemini_config_omits_empty_top_level_parameters_but_keeps_nested_placeholder():
    from gemini_live.sounds import PLAY_SOUND_TOOL

    config = _gemini_config(
        _make_config(
            model="gemini-4-live",
            tools=[
                PLAY_SOUND_TOOL,
                LiveTool(
                    "nested_empty",
                    "takes nested empty object",
                    {
                        "type": "object",
                        "properties": {"data": {"type": "object"}},
                    },
                ),
            ],
        )
    )

    play_sound_decl = config["tools"][0]["function_declarations"][0]
    assert play_sound_decl["name"] == "play_sound"
    assert "parameters" not in play_sound_decl

    nested_decl = config["tools"][0]["function_declarations"][1]
    assert nested_decl["parameters"] == {
        "type": "OBJECT",
        "properties": {
            "data": {
                "type": "OBJECT",
                "properties": {"json": {"type": "STRING"}},
                "required": [],
            }
        },
    }


@pytest.mark.parametrize(
    ("model", "level", "expected_level", "behavior"),
    [
        ("gemini-live-1", None, None, "BLOCKING"),
        ("gemini-live-1", "minimal", None, "BLOCKING"),
        ("gemini-live-1", "low", "low", "NON_BLOCKING"),
        ("gemini-live-1", "medium", "medium", "NON_BLOCKING"),
        ("gemini-live-1", "high", "high", "NON_BLOCKING"),
        ("gemini-4-live", None, None, "BLOCKING"),
        ("gemini-4-live", "minimal", None, "BLOCKING"),
        ("gemini-4-live", "low", "low", "NON_BLOCKING"),
        ("gemini-4-live", "medium", "medium", "NON_BLOCKING"),
        ("gemini-4-live", "high", "high", "NON_BLOCKING"),
        ("gemini-3.8-live-extended-thinking", None, "low", "NON_BLOCKING"),
        ("gemini-3.8-live-extended-thinking", "high", "high", "NON_BLOCKING"),
        ("gemini-3.8-live", "high", None, "BLOCKING"),
    ],
)
def test_gemini_config_thinking_levels_and_tool_behavior(
    model, level, expected_level, behavior
):
    config = _gemini_config(
        _make_config(
            model=model,
            thinking_level=level,
            tools=[LiveTool("my_tool", "does things")],
        )
    )

    declaration = config["tools"][0]["function_declarations"][0]
    assert declaration["behavior"] == behavior
    assert config.get("thinking_config") == (
        {"thinking_level": expected_level} if expected_level else None
    )


@pytest.mark.parametrize("model", ["gemini-live-1", "gemini-4-live"])
def test_gemini_4_live_uses_fast_mode_with_extended_voice_and_locale(model):
    config = _gemini_config(
        _make_config(
            model=model,
            voice="en-gb-storyteller-4",
            speech_language="en-GB",
            use_extended_voices=True,
            thinking_level="minimal",
            tools=[LiveTool("my_tool", "does things")],
        )
    )

    assert config["speech_config"] == {
        "voice_config": {"voice": "en-gb-storyteller-4"},
        "language_code": "en-GB",
    }
    assert "thinking_config" not in config
    assert config["tools"][0]["function_declarations"][0]["behavior"] == "BLOCKING"


def test_gemini_speech_locale_is_optional_and_gated_by_model():
    for model, language, expected in (
        ("gemini-live-1", "de-DE", {"language_code": "de-DE"}),
        ("gemini-4-live", "", {}),
        ("gemini-3.8-live", "en-AU", {"language_code": "en-AU"}),
        ("gemini-3.8-live-extended-thinking", "en-GB", {"language_code": "en-GB"}),
        ("gemini-2.5-flash-native-audio-preview-12-2025", "en-AU", {}),
    ):
        config = _gemini_config(
            _make_config(model=model, voice="Puck", speech_language=language)
        )
        assert config["speech_config"] == {
            "voice_config": {"prebuilt_voice_config": {"voice_name": "Puck"}},
            **expected,
        }


async def test_gemini_voice_catalog_fetches_all_prebuilt_pages(monkeypatch):
    close_mock = MagicMock()
    voice = SimpleNamespace(
        id="en-gb-storyteller-4", display_name="Storyteller", language_code="en-GB"
    )
    voice_list = MagicMock(
        side_effect=[
            SimpleNamespace(voices=[], next_page_token="next"),
            SimpleNamespace(voices=[voice], next_page_token=None),
        ]
    )
    client = SimpleNamespace(
        voices=SimpleNamespace(list=voice_list),
        close=close_mock,
    )
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: client)
    hass = SimpleNamespace(async_add_executor_job=AsyncMock(side_effect=lambda job: job()))

    assert await async_list_gemini_voices(hass, "key") == [
        GeminiVoice("en-gb-storyteller-4", "Storyteller", "en-GB")
    ]
    assert voice_list.call_args_list == [
        call(type_=["prebuilt"], page_size=1000, page_token=None),
        call(type_=["prebuilt"], page_size=1000, page_token="next"),
    ]
    close_mock.assert_called_once()


def test_gemini_config_search_grounding_combines_with_function_tools():
    config = _gemini_config(
        _make_config(
            model="gemini-3.8-live",
            search_grounding=True,
            tools=[LiveTool("my_tool", "does things")],
        )
    )

    assert config["tools"][0] == {"google_search": {}}
    assert config["tools"][1]["function_declarations"][0]["name"] == "my_tool"


def test_gemini_config_affective_dialog_only_for_25_native_audio():
    enabled = _gemini_config(
        _make_config(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            affective_dialog=True,
        )
    )
    assert enabled["generation_config"] == {"enable_affective_dialog": True}
    assert "enable_affective_dialog" not in enabled
    assert "proactivity" not in enabled

    disabled = _gemini_config(
        _make_config(
            model="gemini-2.5-flash-native-audio-preview-12-2025",
            affective_dialog=False,
        )
    )
    assert "generation_config" not in disabled

    for model in (
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-3.1-flash-live-preview",
    ):
        removed = _gemini_config(
            _make_config(model=model, affective_dialog=True)
        )
        assert "generation_config" not in removed


async def test_gemini_client_pins_v1beta(monkeypatch):
    captured = {}

    class _FakeHttpOptions:
        def __init__(self, api_version=None):
            self.api_version = api_version
            captured["api_version"] = api_version

    class _FakeClient:
        def __init__(self, api_key=None, http_options=None):
            self.api_key = api_key
            self.http_options = http_options

    class _FakeGenaiModule:
        types = SimpleNamespace(HttpOptions=_FakeHttpOptions)
        Client = _FakeClient

    monkeypatch.setitem(
        sys.modules, "google", SimpleNamespace(genai=_FakeGenaiModule)
    )
    monkeypatch.setitem(sys.modules, "google.genai", _FakeGenaiModule)

    class _Hass:
        async def async_add_executor_job(self, func):
            return func()

    client = await async_create_gemini_client(
        _Hass(), "test-key", affective_dialog=True
    )

    assert isinstance(client, GeminiLiveClient)
    assert client._client.api_key == "test-key"
    assert client._client.http_options is not None
    assert captured["api_version"] == "v1beta"

    client = await async_create_gemini_client(_Hass(), "test-key")

    assert isinstance(client, GeminiLiveClient)
    assert client._client.http_options is None


async def test_gemini_interrupted_event_is_normalized():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(interrupted=True)),
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=True, turn_complete=False)]


async def test_gemini_combined_interrupted_and_turn_complete_single_event():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(interrupted=True, turn_complete=True)),
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=True, turn_complete=True)]


async def test_gemini_plain_turn_complete_remains_terminal_marker():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(turn_complete=True)),
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(turn_complete=True)]


@pytest.mark.parametrize(
    ("model", "expected_receives"),
    [
        ("gemini-live-1", 3),
        ("gemini-4-live", 3),
        ("gemini-3.8-live-extended-thinking", 2),
    ],
)
async def test_gemini_4_thinking_tracks_status_across_utterances(model, expected_receives):
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(
                    _server_content(
                        turn_complete=True,
                        interaction_status="IN_PROGRESS",
                    ),
                )
            ],
            [
                _sdk_response(_server_content(turn_complete=True)),
            ],
            [
                _sdk_response(
                    _server_content(
                        interaction_status="IDLE",
                    ),
                )
            ],
        ]
    )
    client = GeminiLiveClient(_FakeSDKClient(sdk_session))
    async with client.connect(_make_config(model=model, thinking_level="medium")) as session:
        events = await _collect(session)

    assert events == [LiveEvent(turn_complete=True)]
    assert sdk_session.receive_count == expected_receives


async def test_gemini_server_content_without_interrupted_attribute():
    # Older SDK payloads may not carry the interrupted attribute at all.
    content = SimpleNamespace(
        model_turn=None,
        output_transcription=None,
        input_transcription=None,
        turn_complete=True,
    )
    session = GeminiLiveSession(_FakeSDKSession([_sdk_response(content)]))

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=False, turn_complete=True)]


async def test_gemini_full_interrupted_sequence_normalization():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(_server_content(turn_complete=True, interrupted=False)),
                _sdk_response(_server_content(interrupted=True, turn_complete=True)),
            ]
        )
    )

    events = await _collect(session)

    assert [event.turn_complete for event in events] == [True, True]
    assert [event.interrupted for event in events] == [False, True]


async def test_gemini_barge_in_reenters_sdk_receive_for_replacement_turn():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(_server_content(interrupted=True)),
                _sdk_response(
                    _server_content(turn_complete=True)
                )
            ],
            [_sdk_response(_server_content(turn_complete=True))],
        ]
    )
    session = GeminiLiveSession(sdk_session, support_barge_in=True)

    events = await _collect(session)

    assert events == [
        LiveEvent(interrupted=True),
        LiveEvent(turn_complete=True),
        LiveEvent(turn_complete=True),
    ]
    assert sdk_session.receive_count == 3


async def test_gemini_client_passes_barge_in_mode_to_session():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [_sdk_response(_server_content(interrupted=True, turn_complete=True))],
            [_sdk_response(_server_content(turn_complete=True))],
        ]
    )
    client = GeminiLiveClient(_FakeSDKClient(sdk_session))

    async with client.connect(_make_config(support_barge_in=True)) as session:
        events = await _collect(session)

    assert events[-1] == LiveEvent(turn_complete=True)
    assert sdk_session.receive_count == 3


async def test_gemini_legacy_does_not_reenter_sdk_receive():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(
                    _server_content(interrupted=True, turn_complete=True)
                )
            ],
            [_sdk_response(_server_content(turn_complete=True))],
        ]
    )
    session = GeminiLiveSession(sdk_session, support_barge_in=False)

    events = await _collect(session)

    assert events == [LiveEvent(interrupted=True, turn_complete=True)]
    assert sdk_session.receive_count == 1


async def test_barge_in_receives_next_utterance_after_normal_turn_completion():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [_sdk_response(_server_content(turn_complete=True))],
            [
                _sdk_response(
                    _server_content(
                        input_transcription=SimpleNamespace(text="Stop, a new question")
                    )
                ),
                _sdk_response(
                    _server_content(
                        model_turn=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text=None,
                                    inline_data=SimpleNamespace(data=b"replacement"),
                                )
                            ]
                        )
                    )
                ),
                _sdk_response(_server_content(turn_complete=True)),
            ],
        ]
    )
    events = await _collect(GeminiLiveSession(sdk_session, support_barge_in=True))
    assert events == [
        LiveEvent(turn_complete=True),
        LiveEvent(input_transcript="Stop, a new question"),
        LiveEvent(audio=b"replacement"),
        LiveEvent(turn_complete=True),
    ]
    assert sdk_session.receive_count == 3  # Two turns followed by transport EOF.


async def test_barge_in_listener_waits_after_normal_completion_and_can_be_cancelled():
    entered_next_turn = asyncio.Event()
    never_respond = asyncio.Event()

    class WaitingSDKSession:
        def __init__(self):
            self.receive_count = 0

        async def receive(self):
            self.receive_count += 1
            if self.receive_count == 1:
                yield _sdk_response(_server_content(turn_complete=True))
                return
            entered_next_turn.set()
            await never_respond.wait()

    session = GeminiLiveSession(WaitingSDKSession(), support_barge_in=True)
    task = asyncio.create_task(_collect(session))
    try:
        await asyncio.wait_for(entered_next_turn.wait(), timeout=1)
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled()


async def test_gemini_thought_parts_are_ignored():
    parts = [
        SimpleNamespace(text="internal reasoning", thought=True, inline_data=None),
        SimpleNamespace(text="spoken reply", thought=False, inline_data=None),
        SimpleNamespace(text="plain text", inline_data=None),
    ]
    session = GeminiLiveSession(
        _FakeSDKSession(
            [_sdk_response(_server_content(model_turn=SimpleNamespace(parts=parts)))]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(text="spoken reply"), LiveEvent(text="plain text")]


async def test_gemini_top_level_idle_without_server_content_completes_turn():
    sdk_session = _TurnBoundedFakeSDKSession(
        [
            [
                _sdk_response(
                    _server_content(turn_complete=True, interaction_status="IN_PROGRESS")
                )
            ],
            [_sdk_response(None, interaction_status="IDLE")],
        ]
    )
    client = GeminiLiveClient(_FakeSDKClient(sdk_session))
    async with client.connect(_make_config(model="gemini-4-live", thinking_level="low")) as session:
        events = await _collect(session)

    assert events == [LiveEvent(turn_complete=True)]


async def test_gemini_tool_call_cancellation_event_is_normalized():
    session = GeminiLiveSession(
        _FakeSDKSession(
            [
                _sdk_response(
                    None,
                    tool_call_cancellation=SimpleNamespace(ids=["call-1", "call-2"]),
                )
            ]
        )
    )

    events = await _collect(session)

    assert events == [LiveEvent(cancelled_tool_call_ids=["call-1", "call-2"])]


def test_gemini_escape_decode_handles_valid_and_invalid_escapes():
    from gemini_live.gemini import _escape_decode

    assert _escape_decode("Küche") == "Küche"
    assert _escape_decode(r"line1\nline2") == "line1\nline2"
    assert _escape_decode(r"quote \"hi\" and \u00fc") == 'quote "hi" and ü'
    assert _escape_decode(r"bad\xZZ") == r"bad\xZZ"
    assert _escape_decode("trailing\\") == "trailing\\"
    assert _escape_decode([{"k": r"a\tb"}]) == [{"k": "a\tb"}]


def test_gemini_schema_handles_list_type_and_union_keywords():
    from gemini_live.gemini import _gemini_schema

    assert _gemini_schema({"type": ["string", "null"], "format": "date-time"}) == {
        "type": "STRING",
        "nullable": True,
        "format": "date-time",
    }
    assert _gemini_schema(
        {"anyOf": [{"type": "integer", "format": "int32"}, {"type": "null"}]}
    ) == {"type": "INTEGER", "format": "int32", "nullable": True}
    assert _gemini_schema(
        {"oneOf": [{"type": "boolean"}, {"type": "null"}]}
    ) == {"type": "BOOLEAN", "nullable": True}


def test_gemini_schema_handles_hass_start_timer_anyof_required():
    from gemini_live.gemini import _gemini_schema

    schema = {
        "type": "object",
        "properties": {
            "hours": {"type": "integer"},
            "minutes": {"type": "integer"},
            "name": {"type": "string"},
        },
        "anyOf": [{"required": ["hours"]}, {"required": ["minutes"]}],
    }
    result = _gemini_schema(schema, top_level=True)

    assert result == {
        "type": "OBJECT",
        "properties": {
            "hours": {"type": "INTEGER"},
            "minutes": {"type": "INTEGER"},
            "name": {"type": "STRING"},
        },
    }
    assert "required" not in result


def test_gemini_schema_merges_top_level_object_union():
    from gemini_live.gemini import _gemini_schema

    schema = {
        "anyOf": [
            {
                "type": "object",
                "properties": {"hours": {"type": "integer"}},
                "required": ["hours"],
            },
            {
                "type": "object",
                "properties": {"minutes": {"type": "integer"}},
                "required": ["minutes"],
            },
        ]
    }
    result = _gemini_schema(schema, top_level=True)

    assert result == {
        "type": "OBJECT",
        "properties": {
            "hours": {"type": "INTEGER"},
            "minutes": {"type": "INTEGER"},
        },
    }
    assert "required" not in result


def test_gemini_schema_strips_required_from_non_object_and_unknown_properties():
    from gemini_live.gemini import _gemini_schema

    assert _gemini_schema({"type": "string", "required": ["foo"]}) == {
        "type": "STRING"
    }
    assert _gemini_schema(
        {
            "type": "object",
            "properties": {"present": {"type": "string"}},
            "required": ["present", "missing"],
        }
    ) == {
        "type": "OBJECT",
        "properties": {"present": {"type": "STRING"}},
        "required": ["present"],
    }


async def test_gemini_client_async_close_and_cache_reuse(monkeypatch):
    from gemini_live.const import GEMINI_CLIENT_KEY
    from gemini_live.gemini import async_get_or_create_gemini_client

    created = []

    class _FakeHttpOptions:
        def __init__(self, api_version=None):
            self.api_version = api_version

    class _FakeAio:
        def __init__(self):
            self.aclose = AsyncMock()

    class _FakeClient:
        def __init__(self, api_key=None, http_options=None):
            self.api_key = api_key
            self.http_options = http_options
            self.aio = _FakeAio()
            self.close_calls = 0
            created.append(self)

        def close(self):
            self.close_calls += 1

    class _FakeGenaiModule:
        types = SimpleNamespace(HttpOptions=_FakeHttpOptions)
        Client = _FakeClient

    monkeypatch.setitem(
        sys.modules, "google", SimpleNamespace(genai=_FakeGenaiModule)
    )
    monkeypatch.setitem(sys.modules, "google.genai", _FakeGenaiModule)

    class _Hass:
        async def async_add_executor_job(self, func):
            return func()

    hass = _Hass()
    entry_data = {}
    first = await async_get_or_create_gemini_client(hass, entry_data, "key-1", False)
    reused = await async_get_or_create_gemini_client(hass, entry_data, "key-1", False)
    assert first is reused
    assert len(created) == 1

    replaced = await async_get_or_create_gemini_client(hass, entry_data, "key-2", False)
    assert replaced is not first
    assert len(created) == 2
    created[0].aio.aclose.assert_awaited_once()
    assert created[0].close_calls == 1

    await replaced.async_close(hass)
    created[1].aio.aclose.assert_awaited_once()
    assert created[1].close_calls == 1
    assert entry_data[GEMINI_CLIENT_KEY][1] is replaced


@pytest.mark.parametrize(
    ("speech_language", "voice", "use_extended_voices", "expected"),
    [
        ("de", "de-de-advisor-10", True, "de-DE"),
        ("de", "de-at-narrator-1", True, "de-AT"),
        ("de", "Puck", False, "de-DE"),
        ("de", "en-gb-storyteller-4", True, "de-DE"),
        ("de-CH", "de-de-advisor-10", True, "de-CH"),
        ("", "de-de-advisor-10", True, None),
    ],
)
def test_gemini_config_normalizes_speech_language_to_bcp47(
    speech_language, voice, use_extended_voices, expected
):
    config = _gemini_config(
        _make_config(
            model="gemini-4-live",
            voice=voice,
            speech_language=speech_language,
            use_extended_voices=use_extended_voices,
        )
    )
    assert config["speech_config"].get("language_code") == expected
