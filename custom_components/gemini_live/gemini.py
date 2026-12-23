"""Google Gemini Live adapter for the provider-neutral live contract."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
import json
import re
from typing import Any

from .const import (
    DEFAULT_THINKING_LEVEL,
    DEFAULT_VOICE,
    EXTENDED_THINKING_MODEL,
    EXTENDED_VOICES_MODELS,
    GEMINI_4_LIVE_MODEL,
    GEMINI_CLIENT_KEY,
    GEMINI_LIVE_1_MODEL,
    MINIMAL_THINKING_MODELS,
    SPEECH_LANGUAGE_MODELS,
    THINKING_LEVELS,
    supports_affective_dialog,
)
from .live import LiveConfig, LiveEvent, LiveTool, LiveToolCall, LiveToolResponse

_JSON_ESCAPE_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})')
_VOICE_LOCALE_RE = re.compile(r"^([a-zA-Z]{2,3})-([a-zA-Z]{2})(?:-|$)")

_DEFAULT_SPEECH_REGIONS: dict[str, str] = {
    "ar": "ar-EG",
    "bg": "bg-BG",
    "bn": "bn-IN",
    "ca": "ca-ES",
    "cmn": "cmn-CN",
    "cs": "cs-CZ",
    "da": "da-DK",
    "de": "de-DE",
    "el": "el-GR",
    "en": "en-US",
    "es": "es-ES",
    "fi": "fi-FI",
    "fil": "fil-PH",
    "fr": "fr-FR",
    "gu": "gu-IN",
    "he": "he-IL",
    "hi": "hi-IN",
    "hr": "hr-HR",
    "hu": "hu-HU",
    "id": "id-ID",
    "it": "it-IT",
    "ja": "ja-JP",
    "kn": "kn-IN",
    "ko": "ko-KR",
    "ml": "ml-IN",
    "mr": "mr-IN",
    "ms": "ms-MY",
    "nb": "nb-NO",
    "nl": "nl-NL",
    "pl": "pl-PL",
    "pt": "pt-BR",
    "ro": "ro-RO",
    "ru": "ru-RU",
    "sk": "sk-SK",
    "sv": "sv-SE",
    "ta": "ta-IN",
    "te": "te-IN",
    "th": "th-TH",
    "tr": "tr-TR",
    "uk": "uk-UA",
    "ur": "ur-PK",
    "vi": "vi-VN",
}


def _normalize_speech_language(
    speech_language: str, voice: str = "", use_extended_voices: bool = False
) -> str:
    """Promote bare language tags to full BCP-47 locales for Gemini Live."""
    cleaned = speech_language.strip()
    if not cleaned:
        return ""
    if "-" in cleaned:
        return cleaned
    lang = cleaned.casefold()
    if use_extended_voices and voice:
        if match := _VOICE_LOCALE_RE.match(voice):
            if match.group(1).casefold() == lang:
                return f"{match.group(1).lower()}-{match.group(2).upper()}"
    return _DEFAULT_SPEECH_REGIONS.get(lang, cleaned)

_SUPPORTED_SCHEMA_KEYS = {
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "max_items",
    "min_items",
    "properties",
    "required",
    "items",
}

# Model generations whose default function-calling mode is asynchronous
# (NON_BLOCKING). Opt into BLOCKING for fast sessions. Background thinking
# requires NON_BLOCKING declarations and uses a separate interaction lifecycle.
_ASYNC_FUNCTION_CALLING_MODEL_PREFIXES = (
    "gemini-3.8",
    GEMINI_4_LIVE_MODEL,
    GEMINI_LIVE_1_MODEL,
)


def _uses_async_function_calling(model: str | None) -> bool:
    """Return whether a model defaults to asynchronous function calling."""
    if not model:
        return False
    return model.startswith(_ASYNC_FUNCTION_CALLING_MODEL_PREFIXES)


async def async_create_gemini_client(
    hass: Any, api_key: str, affective_dialog: bool = False
) -> GeminiLiveClient:
    """Create the Google SDK client and wrap it in the neutral adapter."""
    from google.genai import types  # noqa: PLC0415
    from google import genai  # noqa: PLC0415

    http_options = None
    if affective_dialog:
        # Affective dialog is only accepted on the v1beta endpoint; newer SDK
        # default versions reject it with "Request contains an invalid
        # argument" (websocket close 1007).
        http_options = types.HttpOptions(api_version="v1beta")

    def _create_client() -> Any:
        return genai.Client(api_key=api_key, http_options=http_options)

    client = await hass.async_add_executor_job(_create_client)
    return GeminiLiveClient(client)


async def async_get_or_create_gemini_client(
    hass: Any,
    entry_data: dict[str, Any] | None,
    api_key: str,
    affective_dialog: bool = False,
) -> GeminiLiveClient:
    """Reuse a cached Gemini client per config entry, replacing it if settings change."""
    if entry_data is None:
        return await async_create_gemini_client(
            hass, api_key, affective_dialog=affective_dialog
        )
    cache_key = (api_key, affective_dialog)
    cached = entry_data.get(GEMINI_CLIENT_KEY)
    if cached is not None:
        cached_key, cached_client = cached
        if cached_key == cache_key:
            return cached_client
        await cached_client.async_close(hass)
    client = await async_create_gemini_client(
        hass, api_key, affective_dialog=affective_dialog
    )
    entry_data[GEMINI_CLIENT_KEY] = (cache_key, client)
    return client


@dataclass(frozen=True)
class GeminiVoice:
    """A voice and its primary locale in Google's prebuilt catalog."""

    id: str
    name: str
    language: str

    def supports_language(self, language: str) -> bool:
        """Match a regional tag exactly or a bare language across regions."""
        locale = self.language.casefold()
        language = language.casefold()
        return not language or locale == language or (
            "-" not in language and locale.startswith(f"{language}-")
        )


async def async_list_gemini_voices(hass: Any, api_key: str) -> list[GeminiVoice]:
    """Fetch all pages of prebuilt voices with the configured Gemini key."""
    from google import genai  # noqa: PLC0415

    def _fetch_voices() -> list[GeminiVoice]:
        client = genai.Client(
            api_key=api_key,
            http_options={"api_version": "v1beta", "timeout": 15_000},
        )
        voices: dict[str, GeminiVoice] = {}
        page_token = None
        try:
            while True:
                page = client.voices.list(
                    type_=["prebuilt"], page_size=1000, page_token=page_token
                )
                for voice in page.voices or []:
                    if voice.id:
                        voices[voice.id] = GeminiVoice(
                            voice.id,
                            voice.display_name or voice.id,
                            voice.language_code or "",
                        )
                page_token = page.next_page_token
                if not page_token:
                    break
        finally:
            client.close()
        return sorted(
            voices.values(), key=lambda voice: (voice.name.casefold(), voice.id)
        )

    async with asyncio.timeout(15):
        return await hass.async_add_executor_job(_fetch_voices)


class GeminiLiveClient:
    """Create normalized sessions backed by the Google Gen AI SDK."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def connect(self, config: LiveConfig) -> _GeminiConnect:
        return _GeminiConnect(self._client, config)

    async def async_close(self, hass: Any) -> None:
        """Close the underlying SDK client's async and sync transports."""
        aio_client = getattr(self._client, "aio", None)
        aclose = getattr(aio_client, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:  # noqa: BLE001
                pass
        close = getattr(self._client, "close", None)
        if callable(close):
            try:
                await hass.async_add_executor_job(close)
            except Exception:  # noqa: BLE001
                pass


class _GeminiConnect:
    def __init__(self, client: Any, config: LiveConfig) -> None:
        session_config = _gemini_config(config)
        self._context: AbstractAsyncContextManager[Any] = client.aio.live.connect(
            model=config.model,
            config=session_config,
        )
        self._support_barge_in = config.support_barge_in
        self._gemini_4_thinking = (
            config.model in MINIMAL_THINKING_MODELS
            and "thinking_config" in session_config
        )
        self._extended_thinking = (
            config.model == EXTENDED_THINKING_MODEL or self._gemini_4_thinking
        )
        self._session: GeminiLiveSession | None = None

    async def __aenter__(self) -> GeminiLiveSession:
        self._session = GeminiLiveSession(
            await self._context.__aenter__(),
            support_barge_in=self._support_barge_in,
            extended_thinking=self._extended_thinking,
            gemini_4_thinking=self._gemini_4_thinking,
        )
        return self._session

    async def __aexit__(self, *exc: Any) -> None:
        await self._context.__aexit__(*exc)


class GeminiLiveSession:
    """Translate Gemini SDK calls and responses to the neutral contract."""

    def __init__(
        self,
        session: Any,
        support_barge_in: bool = False,
        extended_thinking: bool = False,
        gemini_4_thinking: bool = False,
    ) -> None:
        self._session = session
        self._support_barge_in = support_barge_in
        self._extended_thinking = extended_thinking
        self._gemini_4_thinking = gemini_4_thinking
        self._audio_activity_started = False
        # Describes the most recent client message handed to the provider, so
        # a transport failure can be attributed to the message that likely
        # triggered it. The setup message counts as accepted once connect()
        # returns; the server rejects invalid setups before yielding a
        # session at all.
        self.last_outgoing = "setup (accepted)"

    @property
    def is_open(self) -> bool:
        websocket = getattr(self._session, "_ws", None)
        if getattr(websocket, "closed", False):
            return False
        state_name = getattr(getattr(websocket, "state", None), "name", None)
        return state_name is None or state_name == "OPEN"

    async def send_audio(self, audio: bytes) -> None:
        from google.genai import types  # noqa: PLC0415

        if not audio:
            return
        if not self._support_barge_in and not self._audio_activity_started:
            await self._session.send_realtime_input(activity_start=types.ActivityStart())
            self._audio_activity_started = True
            self.last_outgoing = "realtime activity_start"
        await self._session.send_realtime_input(
            audio=types.Blob(data=audio, mime_type="audio/pcm;rate=16000")
        )
        self.last_outgoing = f"realtime audio chunk ({len(audio)} bytes)"

    async def end_audio(self) -> None:
        if self._support_barge_in:
            await self._session.send_realtime_input(audio_stream_end=True)
            self.last_outgoing = "realtime audio_stream_end"
        elif self._audio_activity_started:
            from google.genai import types  # noqa: PLC0415

            await self._session.send_realtime_input(activity_end=types.ActivityEnd())
            self._audio_activity_started = False
            self.last_outgoing = "realtime activity_end"

    async def send_text(self, text: str) -> None:
        if self._support_barge_in:
            await self._session.send_realtime_input(text=text)
            self.last_outgoing = f"realtime text ({len(text)} chars)"
        else:
            # Realtime text relies on automatic activity detection. Typed turns
            # need an explicit completion when HA owns the activity boundaries.
            await self._session.send_client_content(
                turns={"role": "user", "parts": [{"text": text}]},
                turn_complete=True,
            )
            self.last_outgoing = f"client_content text ({len(text)} chars)"

    async def send_tool_responses(
        self, responses: list[LiveToolResponse]
    ) -> None:
        from google.genai import types  # noqa: PLC0415

        await self._session.send_tool_response(
            function_responses=[
                types.FunctionResponse(
                    name=response.name,
                    id=response.call_id,
                    response=response.response,
                )
                for response in responses
            ]
        )
        self.last_outgoing = (
            f"tool_response for {[response.name for response in responses]}"
        )

    async def receive(self) -> AsyncIterator[LiveEvent]:
        last_interaction_status = None
        while True:
            interrupted_turn = False
            receive_next_turn = False
            async for response in self._session.receive():
                status = _interaction_status(response)
                became_idle = False
                if self._gemini_4_thinking:
                    became_idle = (
                        last_interaction_status == "IN_PROGRESS" and status == "IDLE"
                    )
                    # Gemini 4 can omit status while the same interaction is active.
                    if status in ("IN_PROGRESS", "IDLE"):
                        last_interaction_status = status
                    status = last_interaction_status
                interaction_in_progress = status == "IN_PROGRESS"
                if response.tool_call:
                    yield LiveEvent(
                        tool_calls=[
                            LiveToolCall(
                                name=call.name or "",
                                call_id=call.id,
                                arguments=_escape_decode(call.args or {}),
                            )
                            for call in response.tool_call.function_calls or []
                        ]
                    )

                cancellation = getattr(response, "tool_call_cancellation", None)
                if cancellation and (ids := getattr(cancellation, "ids", None)):
                    yield LiveEvent(cancelled_tool_call_ids=list(ids))

                content = response.server_content
                if content:
                    if content.model_turn:
                        for part in content.model_turn.parts or []:
                            if part.text and not getattr(part, "thought", False):
                                yield LiveEvent(text=part.text)
                            if part.inline_data and part.inline_data.data:
                                yield LiveEvent(audio=part.inline_data.data)
                    if content.output_transcription and content.output_transcription.text:
                        yield LiveEvent(
                            output_transcript=content.output_transcription.text
                        )
                    if content.input_transcription and content.input_transcription.text:
                        yield LiveEvent(input_transcript=content.input_transcription.text)

                    interrupted = bool(getattr(content, "interrupted", False))
                    if interrupted:
                        interrupted_turn = True
                    if content.turn_complete:
                        # The SDK ends receive() at each completed server turn.
                        # In barge-in mode, ordinary completion must not close
                        # the listener: the satellite can still be playing and
                        # the same session must accept another user utterance.
                        # The STT owner closes/cancels this iterator when its
                        # pipeline microphone stream ends.
                        receive_next_turn = self._support_barge_in or (
                            self._extended_thinking
                            and (interrupted_turn or interaction_in_progress)
                        )
                    terminal_turn = became_idle or (
                        bool(content.turn_complete)
                        and not (self._extended_thinking and interaction_in_progress)
                    )
                    if interrupted or terminal_turn:
                        # A single server message may carry both flags; one
                        # normalized event keeps interrupted processed before the
                        # consumer decides whether turn_complete is terminal.
                        yield LiveEvent(
                            interrupted=interrupted,
                            turn_complete=terminal_turn,
                        )
                elif became_idle:
                    yield LiveEvent(turn_complete=True)

                if response.go_away or response.session_resumption_update:
                    yield LiveEvent(
                        go_away=response.go_away,
                        session_resumption_update=response.session_resumption_update,
                    )

            if not receive_next_turn:
                break


def _gemini_config(config: LiveConfig) -> dict[str, Any]:
    voice_config: dict[str, Any]
    if config.use_extended_voices and config.model in EXTENDED_VOICES_MODELS:
        voice_config = {"voice": config.voice}
    else:
        voice = DEFAULT_VOICE if config.use_extended_voices else config.voice
        voice_config = {"prebuilt_voice_config": {"voice_name": voice}}

    speech_config: dict[str, Any] = {"voice_config": voice_config}
    if config.speech_language and config.model in SPEECH_LANGUAGE_MODELS:
        speech_config["language_code"] = _normalize_speech_language(
            config.speech_language,
            config.voice,
            config.use_extended_voices,
        )

    result: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "speech_config": speech_config,
        "system_instruction": {"parts": [{"text": config.system_instruction}]},
        "input_audio_transcription": {},
        "realtime_input_config": {
            # HA already bounds the microphone stream in non-barge-in mode.
            # Mark that activity explicitly rather than detecting speech twice.
            "automatic_activity_detection": {"disabled": True},
            # Gemini defaults to interrupting an in-progress response when new
            # activity is detected. Disable that behaviour explicitly unless
            # the user has opted into barge-in; some satellites keep sending
            # microphone audio while the model starts its response.
            "activity_handling": "NO_INTERRUPTION",
            "turn_coverage": "TURN_INCLUDES_ONLY_ACTIVITY"
        },
    }
    if config.support_barge_in:
        # START_OF_ACTIVITY_INTERRUPTS is Gemini's barge-in mode: new user
        # speech interrupts the current generation. Set explicitly so the
        # behaviour is deterministic and tied to the configuration option.
        result["realtime_input_config"] = {
            "automatic_activity_detection": {
                "disabled": False,
            },
            "activity_handling": "START_OF_ACTIVITY_INTERRUPTS",
            "turn_coverage": "TURN_INCLUDES_ONLY_ACTIVITY",
        }
    if config.transcribe_output:
        result["output_audio_transcription"] = {}
    if supports_affective_dialog(config.model) and config.affective_dialog:
        # Let the model read the tone and emotion in the user's voice and
        # adapt its own speaking style to match. The v1beta wire proto only
        # defines enable_affective_dialog inside generation_config; sending it
        # at the top level of the setup (which the SDK also accepts) makes the
        # server abort the session with "Request contains an invalid
        # argument" (websocket close 1007).
        result.setdefault("generation_config", {})[
            "enable_affective_dialog"
        ] = True
    if config.model == EXTENDED_THINKING_MODEL:
        result["thinking_config"] = {
            "thinking_level": config.thinking_level or DEFAULT_THINKING_LEVEL
        }
    elif (
        config.model in MINIMAL_THINKING_MODELS
        and config.thinking_level in THINKING_LEVELS
    ):
        result["thinking_config"] = {"thinking_level": config.thinking_level}
    if config.search_grounding:
        result.setdefault("tools", []).append({"google_search": {}})
    if config.tools:
        behavior = (
            "NON_BLOCKING"
            if "thinking_config" in result
            else "BLOCKING" if _uses_async_function_calling(config.model) else None
        )
        result.setdefault("tools", []).append(
            {
                "function_declarations": [
                    _gemini_tool(tool, behavior) for tool in config.tools
                ]
            }
        )
    return result


def _gemini_tool(
    tool: LiveTool, behavior: str | None = None
) -> dict[str, Any]:
    declaration: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
    }
    if behavior:
        # Standard 3.8 sessions retain the integration's synchronous tool
        # flow. Extended Thinking requires non-blocking declarations.
        declaration["behavior"] = behavior
    if tool.parameters:
        if parameters := _gemini_schema(tool.parameters, top_level=True):
            declaration["parameters"] = parameters
    return declaration


def _interaction_status(response: Any) -> str | None:
    """Normalize an SDK interaction-status enum or string."""
    status = getattr(response, "interaction_status", None)
    if status is None and (content := getattr(response, "server_content", None)):
        status = getattr(content, "interaction_status", None)
    if status is None:
        return None
    value = getattr(status, "value", status)
    return str(value).rsplit(".", 1)[-1].upper()


def _gemini_schema(
    schema: dict[str, Any], *, top_level: bool = False
) -> dict[str, Any]:
    raw_type = schema.get("type")
    has_object_fields = (
        raw_type == "object"
        or "properties" in schema
        or (isinstance(raw_type, list) and "object" in raw_type)
    )
    has_combinators = any(schema.get(k) for k in ("allOf", "anyOf", "oneOf"))

    if has_combinators and (top_level or has_object_fields):
        properties: dict[str, Any] = {}
        required: list[str] = []
        seen_required: set[str] = set()

        def _merge_object(node: dict[str, Any], *, include_required: bool) -> None:
            if isinstance(node.get("properties"), dict):
                properties.update(node["properties"])
            if include_required and isinstance(node.get("required"), list):
                for name in node["required"]:
                    if isinstance(name, str) and name not in seen_required:
                        seen_required.add(name)
                        required.append(name)
            for sub in node.get("allOf") or ():
                if isinstance(sub, dict):
                    _merge_object(sub, include_required=include_required)
            for comb in ("anyOf", "oneOf"):
                for sub in node.get(comb) or ():
                    if isinstance(sub, dict):
                        _merge_object(sub, include_required=False)

        _merge_object(schema, include_required=True)
        converted_properties = {
            name: _gemini_schema(item) for name, item in properties.items()
        }
        if not converted_properties:
            if top_level:
                return {}
            return {
                "type": "OBJECT",
                "properties": {"json": {"type": "STRING"}},
                "required": [],
            }
        result: dict[str, Any] = {
            "type": "OBJECT",
            "properties": converted_properties,
        }
        if isinstance(schema.get("description"), str):
            result["description"] = schema["description"]
        if schema.get("nullable") is True or (
            isinstance(raw_type, list) and "null" in raw_type
        ):
            result["nullable"] = True
        filtered_required = [
            name for name in required if name in converted_properties
        ]
        if filtered_required:
            result["required"] = filtered_required
        return result

    if subschemas := schema.get("allOf"):
        dict_subs = [sub for sub in subschemas if isinstance(sub, dict)]
        if dict_subs:
            chosen = next((sub for sub in dict_subs if "type" in sub), dict_subs[0])
            return _gemini_schema(chosen, top_level=top_level)

    if subschemas := schema.get("anyOf") or schema.get("oneOf"):
        nullable = any(
            isinstance(sub, dict) and sub.get("type") == "null"
            for sub in subschemas
        )
        non_null = [
            sub
            for sub in subschemas
            if isinstance(sub, dict) and sub.get("type") != "null"
        ]
        if not non_null:
            return {}
        if any(
            "properties" in sub or sub.get("type") == "object" for sub in non_null
        ):
            merged_props: dict[str, Any] = {}
            for sub in non_null:
                if isinstance(sub.get("properties"), dict):
                    merged_props.update(sub["properties"])
            converted = _gemini_schema(
                {"type": "object", "properties": merged_props},
                top_level=top_level,
            )
            if nullable and converted:
                converted["nullable"] = True
            if (
                isinstance(schema.get("description"), str)
                and converted
                and "description" not in converted
            ):
                converted["description"] = schema["description"]
            return converted
        chosen = next((sub for sub in non_null if "type" in sub), non_null[0])
        converted = _gemini_schema(chosen, top_level=False)
        if nullable and converted:
            converted["nullable"] = True
        if (
            isinstance(schema.get("description"), str)
            and converted
            and "description" not in converted
        ):
            converted["description"] = schema["description"]
        return _gemini_schema(converted, top_level=top_level) if top_level else converted

    resolved_type: str | None = None
    result = {}
    if isinstance(raw_type, list):
        if "null" in raw_type:
            result["nullable"] = True
        resolved_type = next(
            (item for item in raw_type if isinstance(item, str) and item != "null"),
            None,
        )
    elif isinstance(raw_type, str):
        resolved_type = raw_type

    for original_key, original_value in schema.items():
        key = _camel_to_snake(original_key)
        if key not in _SUPPORTED_SCHEMA_KEYS:
            continue
        value = original_value
        if key == "type":
            if resolved_type is None:
                continue
            value = resolved_type.upper()
        elif key == "format":
            supported = {
                "string": ("enum", "date-time"),
                "number": ("float", "double"),
                "integer": ("int32", "int64"),
            }
            if value not in supported.get(resolved_type, ()):
                continue
        elif key == "items":
            value = _gemini_schema(value)
        elif key == "properties":
            value = {name: _gemini_schema(item) for name, item in value.items()}
        result[key] = value

    if result.get("enum") and result.get("type") != "STRING":
        result["type"] = "STRING"
        result["enum"] = [str(item) for item in result["enum"]]

    if "properties" in result and "type" not in result:
        result["type"] = "OBJECT"

    if result.get("type") == "OBJECT":
        if not result.get("properties"):
            if top_level:
                return {}
            result["properties"] = {"json": {"type": "STRING"}}
            result["required"] = []
        elif "required" in result:
            filtered_required = [
                name for name in result["required"] if name in result["properties"]
            ]
            if filtered_required:
                result["required"] = filtered_required
            else:
                result.pop("required", None)
    else:
        result.pop("required", None)
        result.pop("properties", None)

    if result.get("type") != "ARRAY":
        result.pop("items", None)
        result.pop("min_items", None)
        result.pop("max_items", None)

    if top_level and result and result.get("type") != "OBJECT":
        return {}

    return result


def _camel_to_snake(name: str) -> str:
    return "".join(
        "_" + char.lower() if char.isupper() else char for char in name
    ).lstrip("_")


def _escape_decode(value: Any) -> Any:
    """Decode escaped Gemini string arguments recursively."""
    if isinstance(value, str):
        if "\\" not in value:
            return value

        def _replace(match: re.Match[str]) -> str:
            try:
                return json.loads(f'"{match.group(0)}"')
            except (ValueError, UnicodeDecodeError):
                return match.group(0)

        return _JSON_ESCAPE_RE.sub(_replace, value)
    if isinstance(value, list):
        return [_escape_decode(item) for item in value]
    if isinstance(value, dict):
        return {key: _escape_decode(item) for key, item in value.items()}
    return value
