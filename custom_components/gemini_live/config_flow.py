"""Config flow for live voice-model providers."""

from collections.abc import Callable
import logging
import re
from typing import Any

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import llm, selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .compat import supports_tts_interruption
from .const import (
    AVAILABLE_MODELS,
    AVAILABLE_VOICES,
    AVAILABLE_VOICES_INFO,
    CONF_AFFECTIVE_DIALOG,
    CONF_API_KEY,
    CONF_AWS_ACCESS_KEY_ID,
    CONF_AWS_REGION,
    CONF_AWS_SECRET_ACCESS_KEY,
    CONF_AWS_SESSION_TOKEN,
    CONF_CONFIGURE_EXTERNAL_SPEAKERS,
    CONF_CONFIGURE_VOLUME_DUCKING,
    CONF_DETAILED_LOGGING,
    CONF_DUCKING_ACTIVE_STATES,
    CONF_DUCKING_FADE_DURATION,
    CONF_DUCKING_MIN_VOLUME,
    CONF_DUCKING_MODE,
    CONF_DUCKING_PHASE,
    CONF_DUCKING_RESTORE_DELAY,
    CONF_DUCKING_VOLUME,
    CONF_ELEVENLABS_AGENT_ID,
    CONF_EMIT_PLAYBACK_EVENTS,
    CONF_ENCOURAGE_WEB_SEARCH,
    CONF_ENABLE_SOUND_RESPONSES,
    CONF_ENABLE_SILENT_RESPONSES,
    CONF_EXTERNAL_SPEAKER_ROUTES,
    CONF_FOLLOW_UP_ACTION,
    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
    CONF_FOLLOW_UP_PREANNOUNCE,
    CONF_MEDIA_PLAYER_ENTITY_ID,
    CONF_MODEL,
    CONF_OVERRIDE_DEFAULT_INSTRUCTIONS,
    CONF_PLAYBACK_BUFFER,
    CONF_PRE_BUFFER,
    CONF_PROVIDER,
    CONF_RESPONSE_TIMEOUT,
    CONF_SATELLITE_ENTITY_ID,
    CONF_SEARCH_GROUNDING,
    CONF_SPEECH_LANGUAGE,
    CONF_SUPPORT_BARGE_IN,
    CONF_SYSTEM_INSTRUCTION,
    CONF_THINKING_LEVEL,
    CONF_TRANSCRIBE_GEMINI,
    CONF_TRANSCRIBE_GPT,
    CONF_TRANSCRIBE_NOVA,
    CONF_USE_EXTENDED_VOICES,
    CONF_VOICE,
    CONF_VOLUME_DUCKING_RULES,
    DEFAULT_AFFECTIVE_DIALOG,
    DEFAULT_DUCKING_ACTIVE_STATES,
    DEFAULT_DUCKING_FADE_DURATION,
    DEFAULT_DUCKING_MIN_VOLUME,
    DEFAULT_DUCKING_MODE,
    DEFAULT_DUCKING_PHASE,
    DEFAULT_DUCKING_RESTORE_DELAY,
    DEFAULT_DUCKING_VOLUME,
    DEFAULT_EMIT_PLAYBACK_EVENTS,
    DEFAULT_ENCOURAGE_WEB_SEARCH,
    DEFAULT_ENABLE_SOUND_RESPONSES,
    DEFAULT_ENABLE_SILENT_RESPONSES,
    DEFAULT_FOLLOW_UP_ONLY_AFTER_QUESTION,
    DEFAULT_MODEL,
    DEFAULT_OVERRIDE_DEFAULT_INSTRUCTIONS,
    DEFAULT_PLAYBACK_BUFFER,
    DEFAULT_PRE_BUFFER,
    DEFAULT_RESPONSE_TIMEOUT,
    DEFAULT_SEARCH_GROUNDING,
    DEFAULT_SUPPORT_BARGE_IN,
    DEFAULT_THINKING_LEVEL,
    DEFAULT_TRANSCRIBE_GEMINI,
    DEFAULT_TRANSCRIBE_GPT,
    DEFAULT_VOICE,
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
    EXTENDED_VOICES_MODELS,
    MINIMAL_THINKING_LEVEL,
    MINIMAL_THINKING_MODELS,
    NOVA_AVAILABLE_MODELS,
    NOVA_AVAILABLE_VOICES,
    NOVA_DEFAULT_MODEL,
    NOVA_DEFAULT_VOICE,
    NOVA_REGIONS,
    OPENAI_AVAILABLE_MODELS,
    OPENAI_AVAILABLE_VOICES_INFO,
    OPENAI_DEFAULT_MODEL,
    OPENAI_DEFAULT_VOICE,
    PERSONAPLEX_AVAILABLE_MODELS,
    PERSONAPLEX_AVAILABLE_VOICES_INFO,
    PERSONAPLEX_DEFAULT_MODEL,
    PERSONAPLEX_DEFAULT_VOICE,
    MAX_DUCKING_FADE_DURATION,
    MAX_DUCKING_RESTORE_DELAY,
    MAX_PLAYBACK_BUFFER,
    MAX_PRE_BUFFER,
    MAX_RESPONSE_TIMEOUT,
    MIN_DUCKING_FADE_DURATION,
    MIN_DUCKING_RESTORE_DELAY,
    MIN_PLAYBACK_BUFFER,
    MIN_PRE_BUFFER,
    MIN_RESPONSE_TIMEOUT,
    PROVIDER_QWEN,
    PROVIDER_ELEVENLABS,
    CONF_TRANSCRIBE_ELEVENLABS,
    ELEVENLABS_AVAILABLE_MODELS,
    ELEVENLABS_DEFAULT_MODEL,
    ELEVENLABS_DEFAULT_VOICE,
    QWEN_AVAILABLE_MODELS,
    QWEN_DEFAULT_MODEL,
    CONF_TRANSCRIBE_QWEN,
    QWEN_AVAILABLE_VOICES,
    QWEN_DEFAULT_VOICE,
    PROVIDER_GEMINI,
    PROVIDER_OPENAI,
    PROVIDER_NOVA,
    PROVIDER_PERSONAPLEX,
    SPEECH_LANGUAGE_MODELS,
    SUPPORTED_LANGUAGES,
    THINKING_LEVELS,
    THINKING_LEVELS_WITH_MINIMAL,
    supports_affective_dialog,
    supports_thinking_level,
)
from .elevenlabs import (
    ElevenLabsAgentsError,
    agent_language,
    async_create_agent,
    async_list_voices,
    async_update_agent,
)
from .external_speaker import (
    ExternalSpeakerRoute,
    parse_external_speaker_routes,
    validate_follow_up_action,
)
from .gemini import GeminiVoice, async_list_gemini_voices
from .volume_ducking import VolumeDuckingRule, parse_volume_ducking_rules

_LOGGER = logging.getLogger(__name__)
_SPEECH_LANGUAGE_TAG = re.compile(r"[a-zA-Z]{2,8}(?:-[a-zA-Z0-9]{1,8})*")
_GEMINI_DEFAULT_LANGUAGE = "_default"
_GEMINI_SPEECH_LOCALES = {
    *SUPPORTED_LANGUAGES,
    "pt-BR",
    "pt-PT",
    "zh-Hans",
    "zh-Hant",
}

PROVIDER_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=PROVIDER_GEMINI, label="Google Gemini"),
            selector.SelectOptionDict(value=PROVIDER_OPENAI, label="OpenAI"),
            selector.SelectOptionDict(value=PROVIDER_QWEN, label="QwenCloud"),
            selector.SelectOptionDict(value=PROVIDER_NOVA, label="Amazon Nova (Bedrock)"),
            selector.SelectOptionDict(
                value=PROVIDER_ELEVENLABS, label="ElevenLabs Agents"
            ),
            selector.SelectOptionDict(
                value=PROVIDER_PERSONAPLEX, label="fal.ai PersonaPlex"
            ),
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)


def _model_selector(
    models: list[str], *, custom_value: bool = False
) -> selector.SelectSelector:
    """Return a compact dropdown for a provider's model choices."""
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=models,
            mode=selector.SelectSelectorMode.DROPDOWN,
            custom_value=custom_value,
        )
    )


def _elevenlabs_voice_selector(
    voices: list[tuple[str, str]],
) -> selector.SelectSelector:
    """Return the account's ElevenLabs voices, allowing any voice ID."""
    return selector.SelectSelector(
        selector.SelectSelectorConfig(
            options=[
                selector.SelectOptionDict(value=voice_id, label=name)
                for voice_id, name in voices
            ],
            mode=selector.SelectSelectorMode.DROPDOWN,
            custom_value=True,
        )
    )


async def _async_elevenlabs_voices(
    hass: HomeAssistant, api_key: str
) -> list[tuple[str, str]] | None:
    """Return the account's voices, or None when the key is not accepted."""
    try:
        return await async_list_voices(async_get_clientsession(hass), api_key)
    except ElevenLabsAgentsError:
        return None


async def _async_elevenlabs_agent(
    hass: HomeAssistant, api_key: str, agent_id: str | None, title: str
) -> str:
    """Repair the integration's agent, or create it when it is missing."""
    http_session = async_get_clientsession(hass)
    language = agent_language(hass.config.language)
    if agent_id:
        try:
            await async_update_agent(http_session, api_key, agent_id, language)
        except ElevenLabsAgentsError as exc:
            # Only a missing agent gets replaced: deleted in the dashboard, or
            # the API key now names another account. Other errors must not
            # leave a second agent behind.
            if exc.status != 404:
                raise
        else:
            return agent_id
    return await async_create_agent(
        http_session, api_key, f"Home Assistant ({title})", language
    )


GEMINI_VOICE_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(
                value=name,
                label=f"{name} - {gender}, {description}",
            )
            for name, gender, description in AVAILABLE_VOICES_INFO
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)

OPENAI_VOICE_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=name, label=f"{name} - {description}")
            for name, description in OPENAI_AVAILABLE_VOICES_INFO
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)

PERSONAPLEX_VOICE_SELECTOR = selector.SelectSelector(
    selector.SelectSelectorConfig(
        options=[
            selector.SelectOptionDict(value=name, label=f"{name} - {description}")
            for name, description in PERSONAPLEX_AVAILABLE_VOICES_INFO
        ],
        mode=selector.SelectSelectorMode.DROPDOWN,
    )
)


def _provider(config: dict[str, Any]) -> str:
    """Return the configured provider, defaulting legacy entries to Gemini."""
    return config.get(CONF_PROVIDER, PROVIDER_GEMINI)


def _provider_schema(
    provider: str,
    config: dict[str, Any] | None = None,
    hass: HomeAssistant | None = None,
    voices: list[tuple[str, str]] | None = None,
    *,
    gemini_voices: list[GeminiVoice] | None = None,
    gemini_voice_catalog: list[GeminiVoice] | None = None,
    include_external_speakers_toggle: bool = False,
) -> vol.Schema:
    """Build a provider-specific setup/options schema.

    ElevenLabs voices are account-specific, so its voice field is only shown
    once ``voices`` were fetched with the entered API key.
    """
    current = config or {}
    is_gemini = provider == PROVIDER_GEMINI
    is_nova = provider == PROVIDER_NOVA
    is_elevenlabs = provider == PROVIDER_ELEVENLABS
    is_qwen = provider == PROVIDER_QWEN
    is_openai = provider == PROVIDER_OPENAI
    is_personaplex = provider == PROVIDER_PERSONAPLEX
    models = (
        QWEN_AVAILABLE_MODELS
        if is_qwen
        else PERSONAPLEX_AVAILABLE_MODELS
        if is_personaplex
        else OPENAI_AVAILABLE_MODELS
        if is_openai
        else AVAILABLE_MODELS
    )
    default_model = (
        QWEN_DEFAULT_MODEL
        if is_qwen
        else PERSONAPLEX_DEFAULT_MODEL
        if is_personaplex
        else OPENAI_DEFAULT_MODEL
        if is_openai
        else DEFAULT_MODEL
    )
    default_voice = (
        PERSONAPLEX_DEFAULT_VOICE
        if is_personaplex
        else OPENAI_DEFAULT_VOICE
        if is_openai
        else DEFAULT_VOICE
    )
    voice_selector = (
        PERSONAPLEX_VOICE_SELECTOR
        if is_personaplex
        else OPENAI_VOICE_SELECTOR
        if is_openai
        else GEMINI_VOICE_SELECTOR
    )
    if is_qwen:
        default_voice = QWEN_DEFAULT_VOICE
        voice_selector = _model_selector(QWEN_AVAILABLE_VOICES)
    if is_elevenlabs:
        models = ELEVENLABS_AVAILABLE_MODELS
        default_model = ELEVENLABS_DEFAULT_MODEL
        default_voice = ELEVENLABS_DEFAULT_VOICE
        voice_selector = _elevenlabs_voice_selector(voices or [])
    if is_nova:
        models = NOVA_AVAILABLE_MODELS
        default_model = NOVA_DEFAULT_MODEL
        default_voice = NOVA_DEFAULT_VOICE
        voice_selector = selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=[
                    selector.SelectOptionDict(value=voice, label=f"{voice} — {locale}")
                    for voice, locale in NOVA_AVAILABLE_VOICES.items()
                ],
                mode=selector.SelectSelectorMode.DROPDOWN,
            )
        )
    transcribe_key = (
        CONF_TRANSCRIBE_ELEVENLABS
        if is_elevenlabs
        else CONF_TRANSCRIBE_QWEN
        if is_qwen
        else CONF_TRANSCRIBE_GPT
        if is_openai
        else CONF_TRANSCRIBE_NOVA
        if is_nova
        else CONF_TRANSCRIBE_GEMINI
    )
    default_transcribe = (
        DEFAULT_TRANSCRIBE_GPT if is_openai else DEFAULT_TRANSCRIBE_GEMINI
    )

    fields: dict[vol.Marker, Any] = {}
    if is_nova:
        for key in (CONF_AWS_ACCESS_KEY_ID, CONF_AWS_SECRET_ACCESS_KEY):
            field = vol.Required(key, default=current[key]) if key in current else vol.Required(key)
            fields[field] = selector.TextSelector(
                selector.TextSelectorConfig(
                    type=selector.TextSelectorType.PASSWORD
                    if key == CONF_AWS_SECRET_ACCESS_KEY
                    else selector.TextSelectorType.TEXT
                )
            )
        fields[
            vol.Optional(
                CONF_AWS_SESSION_TOKEN,
                default="",
                description={"suggested_value": current.get(CONF_AWS_SESSION_TOKEN, "")},
            )
        ] = selector.TextSelector(
            selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
        )
        fields[
            vol.Required(CONF_AWS_REGION, default=current.get(CONF_AWS_REGION, NOVA_REGIONS[0]))
        ] = _model_selector(NOVA_REGIONS)
    else:
        api_key_field = (
            vol.Required(CONF_API_KEY, default=current[CONF_API_KEY])
            if CONF_API_KEY in current
            else vol.Required(CONF_API_KEY)
        )
        fields[api_key_field] = str
    fields[
        vol.Required(CONF_MODEL, default=current.get(CONF_MODEL, default_model))
    ] = _model_selector(models, custom_value=is_elevenlabs)
    model = current.get(CONF_MODEL, default_model)
    if is_gemini and model in SPEECH_LANGUAGE_MODELS:
        language = current.get(CONF_SPEECH_LANGUAGE, "")
        locales = _GEMINI_SPEECH_LOCALES | {
            voice.language for voice in gemini_voice_catalog or [] if voice.language
        }
        if language:
            locales.add(language)
        fields[
            vol.Required(
                CONF_SPEECH_LANGUAGE, default=language or _GEMINI_DEFAULT_LANGUAGE
            )
        ] = selector.SelectSelector(
            selector.SelectSelectorConfig(
                options=[
                    selector.SelectOptionDict(
                        value=_GEMINI_DEFAULT_LANGUAGE, label="Use Gemini's default"
                    ),
                    *(
                        selector.SelectOptionDict(value=locale, label=locale)
                        for locale in sorted(locales)
                    ),
                ],
                mode=selector.SelectSelectorMode.DROPDOWN,
            )
        )
    if is_gemini and model in EXTENDED_VOICES_MODELS:
        fields[
            vol.Optional(
                CONF_USE_EXTENDED_VOICES,
                default=current.get(CONF_USE_EXTENDED_VOICES, False),
            )
        ] = selector.BooleanSelector()
    if (
        is_gemini
        and model in EXTENDED_VOICES_MODELS
        and current.get(CONF_USE_EXTENDED_VOICES)
    ):
        if gemini_voices:
            voice_ids = {voice.id for voice in gemini_voices}
            selected_voice = current.get(CONF_VOICE)
            voice_field = (
                vol.Required(CONF_VOICE, default=selected_voice)
                if selected_voice in voice_ids
                else vol.Required(CONF_VOICE)
            )
            fields[voice_field] = selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=[
                        selector.SelectOptionDict(
                            value=voice.id,
                            label=(
                                f"{voice.name} ({voice.id})"
                                if voice.name != voice.id
                                else voice.id
                            ),
                        )
                        for voice in gemini_voices
                    ],
                    mode=selector.SelectSelectorMode.DROPDOWN,
                )
            )
    elif not is_elevenlabs or voices is not None:
        selected_voice = current.get(CONF_VOICE, default_voice)
        if is_gemini and selected_voice not in AVAILABLE_VOICES:
            selected_voice = default_voice
        fields[vol.Required(CONF_VOICE, default=selected_voice)] = voice_selector
    fields |= {
        vol.Optional(
            CONF_SYSTEM_INSTRUCTION,
            description={"suggested_value": current.get(CONF_SYSTEM_INSTRUCTION, "")},
        ): selector.TextSelector(
            selector.TextSelectorConfig(
                type=selector.TextSelectorType.TEXT,
                multiline=True,
            )
        ),
        vol.Optional(
            CONF_DETAILED_LOGGING,
            default=current.get(CONF_DETAILED_LOGGING, False),
        ): selector.BooleanSelector(),
        vol.Optional(
            transcribe_key,
            default=current.get(transcribe_key, default_transcribe),
        ): selector.BooleanSelector(),
        vol.Optional(
            CONF_RESPONSE_TIMEOUT,
            default=current.get(CONF_RESPONSE_TIMEOUT, DEFAULT_RESPONSE_TIMEOUT),
        ): selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=MIN_RESPONSE_TIMEOUT,
                max=MAX_RESPONSE_TIMEOUT,
                step=1,
                mode=selector.NumberSelectorMode.BOX,
                unit_of_measurement="seconds",
            )
        ),
    }
    if not is_personaplex:
        fields[
            vol.Optional(
                CONF_OVERRIDE_DEFAULT_INSTRUCTIONS,
                default=current.get(
                    CONF_OVERRIDE_DEFAULT_INSTRUCTIONS,
                    DEFAULT_OVERRIDE_DEFAULT_INSTRUCTIONS,
                ),
            )
        ] = selector.BooleanSelector()
        fields[
            vol.Optional(
                CONF_ENABLE_SOUND_RESPONSES,
                default=current.get(
                    CONF_ENABLE_SOUND_RESPONSES, DEFAULT_ENABLE_SOUND_RESPONSES
                ),
            )
        ] = selector.BooleanSelector()
        fields[
            vol.Optional(
                CONF_ENABLE_SILENT_RESPONSES,
                default=current.get(
                    CONF_ENABLE_SILENT_RESPONSES, DEFAULT_ENABLE_SILENT_RESPONSES
                ),
            )
        ] = selector.BooleanSelector()
        fields[
            vol.Optional(
                CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
                default=current.get(
                    CONF_FOLLOW_UP_ONLY_AFTER_QUESTION,
                    DEFAULT_FOLLOW_UP_ONLY_AFTER_QUESTION,
                ),
            )
        ] = selector.BooleanSelector()
    if hass is not None and not is_personaplex:
        apis = [
            selector.SelectOptionDict(value=api.id, label=api.name)
            for api in llm.async_get_apis(hass)
        ]
        known_api_ids = {api["value"] for api in apis}
        selected_apis = current.get(CONF_LLM_HASS_API, [llm.LLM_API_ASSIST])
        if isinstance(selected_apis, str):
            selected_apis = [selected_apis]
        selected_apis = [api_id for api_id in selected_apis if api_id in known_api_ids]
        fields[
            vol.Optional(
                CONF_LLM_HASS_API,
                default=selected_apis,
                description={"suggested_value": selected_apis},
            )
        ] = selector.SelectSelector(
            selector.SelectSelectorConfig(options=apis, multiple=True)
        )
    if provider == PROVIDER_GEMINI:
        # All Gemini Live models offered by this integration support Google's
        # server-side Search grounding tool. It is a separate, opt-in
        # preference from the former Assist search-tool prompt hint.
        fields[
            vol.Optional(
                CONF_SEARCH_GROUNDING,
                default=current.get(
                    CONF_SEARCH_GROUNDING,
                    DEFAULT_SEARCH_GROUNDING,
                ),
            )
        ] = selector.BooleanSelector()
    elif is_openai:
        fields[
            vol.Optional(
                CONF_ENCOURAGE_WEB_SEARCH,
                default=current.get(
                    CONF_ENCOURAGE_WEB_SEARCH,
                    DEFAULT_ENCOURAGE_WEB_SEARCH,
                ),
            )
        ] = selector.BooleanSelector()
    if not is_personaplex and not is_elevenlabs and supports_tts_interruption():
        # Barge-in needs Core's complete TTS interruption path. When the
        # installed Core cannot propagate interruptions, the setting cannot do
        # anything, so it is hidden entirely and never blocks setup.
        fields[
            vol.Optional(
                CONF_SUPPORT_BARGE_IN,
                default=current.get(
                    CONF_SUPPORT_BARGE_IN,
                    DEFAULT_SUPPORT_BARGE_IN,
                ),
            )
        ] = selector.BooleanSelector()
    # The affective-dialog switch is Gemini-specific and only rendered for
    # models that support it; Home Assistant config forms cannot render a
    # disabled field, so it is hidden instead.
    if (
        provider == PROVIDER_GEMINI
        and supports_affective_dialog(current.get(CONF_MODEL))
    ):
        fields[
            vol.Optional(
                CONF_AFFECTIVE_DIALOG,
                default=current.get(
                    CONF_AFFECTIVE_DIALOG,
                    DEFAULT_AFFECTIVE_DIALOG,
                ),
            )
        ] = selector.BooleanSelector()
    if is_gemini and supports_thinking_level(model):
        thinking_levels = THINKING_LEVELS
        thinking_level = current.get(CONF_THINKING_LEVEL, DEFAULT_THINKING_LEVEL)
        if model in MINIMAL_THINKING_MODELS:
            thinking_levels = THINKING_LEVELS_WITH_MINIMAL
            thinking_level = current.get(CONF_THINKING_LEVEL)
            if thinking_level not in thinking_levels:
                thinking_level = MINIMAL_THINKING_LEVEL
        fields[
            vol.Optional(CONF_THINKING_LEVEL, default=thinking_level)
        ] = _model_selector(thinking_levels)
    if include_external_speakers_toggle and not is_personaplex:
        fields[
            vol.Optional(
                CONF_CONFIGURE_EXTERNAL_SPEAKERS,
                default=bool(current.get(CONF_CONFIGURE_EXTERNAL_SPEAKERS, False)),
            )
        ] = selector.BooleanSelector()
        fields[
            vol.Optional(
                CONF_CONFIGURE_VOLUME_DUCKING,
                default=bool(current.get(CONF_CONFIGURE_VOLUME_DUCKING, False)),
            )
        ] = selector.BooleanSelector()
    return vol.Schema(fields)


def _strip_unsupported_settings(user_input: dict[str, Any]) -> dict[str, Any]:
    """Drop settings the selected model or Core does not support."""
    if not supports_affective_dialog(user_input.get(CONF_MODEL)):
        user_input.pop(CONF_AFFECTIVE_DIALOG, None)
    if not supports_thinking_level(user_input.get(CONF_MODEL)):
        user_input.pop(CONF_THINKING_LEVEL, None)
    if not supports_tts_interruption():
        user_input.pop(CONF_SUPPORT_BARGE_IN, None)
    if user_input.get(CONF_MODEL) in QWEN_AVAILABLE_MODELS:
        user_input.pop(CONF_SEARCH_GROUNDING, None)
        user_input.pop(CONF_ENCOURAGE_WEB_SEARCH, None)
    return user_input


def _needs_model_specific_refresh(user_input: dict[str, Any]) -> bool:
    """Return whether a newly selected model needs its settings form shown."""
    model = user_input.get(CONF_MODEL)
    return (
        (supports_thinking_level(model) and CONF_THINKING_LEVEL not in user_input)
        or (supports_affective_dialog(model) and CONF_AFFECTIVE_DIALOG not in user_input)
        or (model in SPEECH_LANGUAGE_MODELS and CONF_SPEECH_LANGUAGE not in user_input)
        or (model in EXTENDED_VOICES_MODELS and CONF_USE_EXTENDED_VOICES not in user_input)
    )


class _GeminiSpeechFlow:
    """Keep the optional voice catalog and the last displayed filter per flow."""

    hass: HomeAssistant
    _gemini_catalog_key: str | None = None
    _gemini_voice_catalog: list[GeminiVoice]
    _gemini_voice_filter: tuple[str, str] | None = None
    _displayed_model: str | None = None

    async def _async_gemini_form(
        self,
        step_id: str,
        user_input: dict[str, Any] | None,
        current: dict[str, Any],
        *,
        include_external_speakers_toggle: bool = False,
    ) -> config_entries.ConfigFlowResult | None:
        """Refresh model settings and only accept a voice from the current picker."""
        settings = {**current} if user_input is None else {**user_input}
        model = settings.get(CONF_MODEL, DEFAULT_MODEL)
        if (
            self._displayed_model is not None
            and model != self._displayed_model
            and (model in MINIMAL_THINKING_MODELS)
            != (self._displayed_model in MINIMAL_THINKING_MODELS)
        ):
            settings.pop(CONF_THINKING_LEVEL, None)
        refresh = user_input is None or _needs_model_specific_refresh(settings)
        language = (
            settings.get(CONF_SPEECH_LANGUAGE, "").strip()
            if model in SPEECH_LANGUAGE_MODELS
            else ""
        )
        if language == _GEMINI_DEFAULT_LANGUAGE:
            language = ""
        extended = model in EXTENDED_VOICES_MODELS and settings.get(
            CONF_USE_EXTENDED_VOICES, False
        )
        settings[CONF_SPEECH_LANGUAGE] = language
        settings[CONF_USE_EXTENDED_VOICES] = extended
        errors: dict[str, str] = {}
        if language and not _SPEECH_LANGUAGE_TAG.fullmatch(language):
            errors[CONF_SPEECH_LANGUAGE] = "invalid_speech_language"

        voices = None
        catalog = None
        voice_filter = None
        if extended:
            api_key = settings[CONF_API_KEY]
            voice_filter = (api_key, language.casefold())
            if not errors:
                try:
                    if self._gemini_catalog_key != api_key:
                        self._gemini_voice_catalog = await async_list_gemini_voices(
                            self.hass, api_key
                        )
                        self._gemini_catalog_key = api_key
                except Exception as exc:
                    _LOGGER.debug(
                        "Could not load Gemini voices (%s)", type(exc).__name__
                    )
                    errors["base"] = "gemini_voice_catalog_unavailable"
                else:
                    catalog = self._gemini_voice_catalog
                    voices = [
                        voice
                        for voice in catalog
                        if voice.supports_language(language)
                    ]
                    if not voices:
                        errors["base"] = "gemini_no_voices"

        refresh = (
            refresh
            or voice_filter != self._gemini_voice_filter
            or (not extended and CONF_VOICE not in settings)
        )
        self._gemini_voice_filter = voice_filter if voices else None
        if (
            not refresh
            and voices
            and all(voice.id != settings.get(CONF_VOICE) for voice in voices)
        ):
            errors[CONF_VOICE] = "gemini_invalid_voice"
        if user_input is not None and not refresh and not errors:
            # Empty/false values override older settings stored in entry data.
            user_input[CONF_SPEECH_LANGUAGE] = language
            user_input[CONF_USE_EXTENDED_VOICES] = extended
            return None
        self._displayed_model = model
        return self.async_show_form(
            step_id=step_id,
            data_schema=_provider_schema(
                PROVIDER_GEMINI,
                settings,
                self.hass,
                gemini_voices=voices,
                gemini_voice_catalog=catalog,
                include_external_speakers_toggle=include_external_speakers_toggle,
            ),
            errors=errors,
            description_placeholders=(
                {"provider": "Google Gemini"} if step_id == "provider" else None
            ),
        )


async def _async_elevenlabs_step(
    flow: config_entries.ConfigFlow | config_entries.OptionsFlow,
    step_id: str,
    user_input: dict[str, Any] | None,
    current: dict[str, Any],
    title: str,
    finish: Callable[[dict[str, Any]], Any],
    *,
    include_external_speakers_toggle: bool = False,
):
    """Run one ElevenLabs settings form: check the key, pick a voice, save.

    The first submission without a voice validates the API key and shows the
    form again with the account's voices. The final submission creates or
    repairs the dedicated agent before ``finish`` stores the settings.
    """
    hass = flow.hass
    errors: dict[str, str] = {}
    if user_input is None:
        voices = None
        if api_key := current.get(CONF_API_KEY):
            voices = await _async_elevenlabs_voices(hass, api_key)
        return _elevenlabs_form(
            flow,
            step_id,
            current,
            voices,
            errors,
            include_external_speakers_toggle=include_external_speakers_toggle,
        )
    voices = await _async_elevenlabs_voices(hass, user_input[CONF_API_KEY])
    if voices is None:
        errors[CONF_API_KEY] = "invalid_auth"
    elif CONF_VOICE in user_input:
        try:
            agent_id = await _async_elevenlabs_agent(
                hass,
                user_input[CONF_API_KEY],
                current.get(CONF_ELEVENLABS_AGENT_ID),
                title,
            )
        except ElevenLabsAgentsError as exc:
            _LOGGER.error("Could not set up the ElevenLabs agent: %s", exc)
            errors["base"] = "cannot_connect"
        else:
            data = _strip_unsupported_settings(user_input)
            data[CONF_PROVIDER] = PROVIDER_ELEVENLABS
            data[CONF_ELEVENLABS_AGENT_ID] = agent_id
            data.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            return finish(data)
    return _elevenlabs_form(
        flow,
        step_id,
        {**current, **user_input},
        voices,
        errors,
        include_external_speakers_toggle=include_external_speakers_toggle,
    )


def _elevenlabs_form(
    flow: config_entries.ConfigFlow | config_entries.OptionsFlow,
    step_id: str,
    current: dict[str, Any],
    voices: list[tuple[str, str]] | None,
    errors: dict[str, str],
    *,
    include_external_speakers_toggle: bool = False,
):
    return flow.async_show_form(
        step_id=step_id,
        data_schema=_provider_schema(
            PROVIDER_ELEVENLABS,
            current,
            flow.hass,
            voices,
            include_external_speakers_toggle=include_external_speakers_toggle,
        ),
        errors=errors,
        description_placeholders={"provider": "ElevenLabs"},
    )


class GeminiLiveConfigFlow(_GeminiSpeechFlow, config_entries.ConfigFlow, domain=DOMAIN):
    """Configure a realtime voice provider."""

    VERSION = 1

    async def async_step_user(self, user_input=None):
        """Select the live model provider."""
        if user_input is not None:
            return await self.async_step_provider(provider=user_input[CONF_PROVIDER])
        return self.async_show_form(
            step_id="user",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        CONF_PROVIDER,
                        default=PROVIDER_GEMINI,
                    ): PROVIDER_SELECTOR
                }
            ),
        )

    async def async_step_provider(
        self,
        user_input=None,
        *,
        provider: str | None = None,
    ):
        """Collect settings for the selected provider."""
        selected_provider = provider or self.context[CONF_PROVIDER]
        self.context[CONF_PROVIDER] = selected_provider
        if selected_provider == PROVIDER_ELEVENLABS:
            return await _async_elevenlabs_step(
                self,
                "provider",
                user_input,
                {},
                "ElevenLabs Agents",
                lambda data: self.async_create_entry(
                    title="ElevenLabs Agents", data=data
                ),
            )
        if selected_provider == PROVIDER_GEMINI:
            if form := await self._async_gemini_form("provider", user_input, {}):
                return form
        if user_input is not None:
            user_input = _strip_unsupported_settings(user_input)
            user_input[CONF_PROVIDER] = selected_provider
            user_input.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            title = {
                PROVIDER_OPENAI: "GPT Realtime",
                PROVIDER_QWEN: "Qwen Realtime",
                PROVIDER_NOVA: "Amazon Nova Sonic",
                PROVIDER_PERSONAPLEX: "PersonaPlex",
            }.get(selected_provider, "Gemini Live")
            return self.async_create_entry(title=title, data=user_input)
        return self.async_show_form(
            step_id="provider",
            data_schema=_provider_schema(selected_provider, hass=self.hass),
            description_placeholders={
                "provider": {
                    PROVIDER_OPENAI: "OpenAI",
                    PROVIDER_QWEN: "QwenCloud",
                    PROVIDER_NOVA: "Amazon Nova (Bedrock)",
                    PROVIDER_PERSONAPLEX: "fal.ai PersonaPlex",
                }.get(selected_provider, "Google Gemini")
            },
        )

    async def async_step_reconfigure(self, user_input=None):
        """Reconfigure an existing provider entry."""
        entry = self._get_reconfigure_entry()
        config = {**entry.data, **entry.options}
        provider = _provider(config)
        if provider == PROVIDER_ELEVENLABS:
            def _finish_reconfigure(data: dict[str, Any]):
                if CONF_EXTERNAL_SPEAKER_ROUTES in config:
                    data[CONF_EXTERNAL_SPEAKER_ROUTES] = config[
                        CONF_EXTERNAL_SPEAKER_ROUTES
                    ]
                if CONF_VOLUME_DUCKING_RULES in config:
                    data[CONF_VOLUME_DUCKING_RULES] = config[
                        CONF_VOLUME_DUCKING_RULES
                    ]
                return self.async_update_reload_and_abort(
                    entry, data_updates=data, options={}
                )

            return await _async_elevenlabs_step(
                self,
                "reconfigure",
                user_input,
                config,
                entry.title,
                _finish_reconfigure,
            )
        if provider == PROVIDER_GEMINI:
            if form := await self._async_gemini_form("reconfigure", user_input, config):
                return form
        if user_input is not None:
            user_input = _strip_unsupported_settings(user_input)
            user_input[CONF_PROVIDER] = provider
            user_input.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            if CONF_EXTERNAL_SPEAKER_ROUTES in config:
                user_input[CONF_EXTERNAL_SPEAKER_ROUTES] = config[
                    CONF_EXTERNAL_SPEAKER_ROUTES
                ]
            if CONF_VOLUME_DUCKING_RULES in config:
                user_input[CONF_VOLUME_DUCKING_RULES] = config[
                    CONF_VOLUME_DUCKING_RULES
                ]
            return self.async_update_reload_and_abort(
                entry,
                data_updates=user_input,
                options={},
            )
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=_provider_schema(provider, config, self.hass),
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Return the options flow."""
        return GeminiLiveOptionsFlowHandler()


class GeminiLiveOptionsFlowHandler(_GeminiSpeechFlow, config_entries.OptionsFlow):
    """Manage live provider options."""

    def __init__(self) -> None:
        """Initialize per-flow external speaker and ducking editing state."""
        self._pending_options: dict[str, Any] | None = None
        self._routes: list[ExternalSpeakerRoute] = []
        self._editing_satellite_id: str | None = None
        self._ducking_rules: list[VolumeDuckingRule] = []
        self._editing_ducking_key: str | None = None
        self._manage_volume_ducking: bool = False

    async def _async_finish_or_manage_speakers(
        self, data: dict[str, Any], existing_config: dict[str, Any]
    ):
        """Save options directly or open speaker/ducking management steps."""
        manage_speakers = bool(data.pop(CONF_CONFIGURE_EXTERNAL_SPEAKERS, False))
        manage_ducking = bool(data.pop(CONF_CONFIGURE_VOLUME_DUCKING, False))
        existing_routes = parse_external_speaker_routes(
            existing_config.get(CONF_EXTERNAL_SPEAKER_ROUTES)
        )
        existing_ducking = parse_volume_ducking_rules(
            existing_config.get(CONF_VOLUME_DUCKING_RULES)
        )
        if existing_routes or CONF_EXTERNAL_SPEAKER_ROUTES in existing_config:
            data[CONF_EXTERNAL_SPEAKER_ROUTES] = [
                route.to_dict() for route in existing_routes
            ]
        if existing_ducking or CONF_VOLUME_DUCKING_RULES in existing_config:
            data[CONF_VOLUME_DUCKING_RULES] = [
                rule.to_dict() for rule in existing_ducking
            ]
        if not manage_speakers and not manage_ducking:
            return self.async_create_entry(title="", data=data)
        self._pending_options = data
        self._routes = list(existing_routes)
        self._ducking_rules = list(existing_ducking)
        self._editing_satellite_id = None
        self._editing_ducking_key = None
        self._manage_volume_ducking = manage_ducking
        if manage_speakers:
            return await self.async_step_external_speakers()
        return await self.async_step_volume_ducking()

    async def async_step_init(self, user_input=None):
        """Update the provider's connection and response settings."""
        config = {**self.config_entry.data, **self.config_entry.options}
        provider = _provider(config)
        if provider == PROVIDER_ELEVENLABS:
            result = await _async_elevenlabs_step(
                self,
                "init",
                user_input,
                config,
                self.config_entry.title,
                lambda data: data,
                include_external_speakers_toggle=True,
            )
            if isinstance(result, dict):
                return await self._async_finish_or_manage_speakers(result, config)
            return result
        if provider == PROVIDER_GEMINI:
            if form := await self._async_gemini_form(
                "init",
                user_input,
                config,
                include_external_speakers_toggle=True,
            ):
                return form
        if user_input is not None:
            user_input = _strip_unsupported_settings(user_input)
            user_input[CONF_PROVIDER] = provider
            user_input.setdefault(CONF_SYSTEM_INSTRUCTION, "")
            return await self._async_finish_or_manage_speakers(user_input, config)
        return self.async_show_form(
            step_id="init",
            data_schema=_provider_schema(
                provider,
                config,
                self.hass,
                include_external_speakers_toggle=True,
            ),
        )

    async def async_step_external_speakers(self, user_input=None):
        """Manage satellite-to-external-speaker routes."""
        if user_input is not None:
            action = user_input.get("action", "save")
            if action == "add":
                self._editing_satellite_id = None
                return await self.async_step_external_speaker_route()
            if action.startswith("edit:"):
                self._editing_satellite_id = action.removeprefix("edit:")
                return await self.async_step_external_speaker_route()
            if action.startswith("remove:"):
                target_id = action.removeprefix("remove:")
                self._routes = [
                    route
                    for route in self._routes
                    if route.satellite_entity_id != target_id
                ]
                return await self.async_step_external_speakers()
            data = dict(self._pending_options or {})
            data[CONF_EXTERNAL_SPEAKER_ROUTES] = [
                route.to_dict() for route in self._routes
            ]
            if self._manage_volume_ducking:
                self._pending_options = data
                self._manage_volume_ducking = False
                return await self.async_step_volume_ducking()
            return self.async_create_entry(title="", data=data)

        options: list[selector.SelectOptionDict] = [
            selector.SelectOptionDict(
                value="add", label="Add satellite speaker route"
            )
        ]
        summary_lines: list[str] = []
        for route in self._routes:
            mode = (
                f"action: {route.follow_up_action}"
                if route.follow_up_action
                else (
                    "assist_satellite.start_conversation "
                    f"(preannounce: {'on' if route.follow_up_preannounce else 'off'})"
                )
            )
            pre_buffer_label = (
                f"pre-buffer: {route.pre_buffer:g}s, "
                if route.pre_buffer > 0
                else ""
            )
            events_label = ", events: on" if route.emit_playback_events else ""
            summary_lines.append(
                f"- {route.satellite_entity_id} -> {route.media_player_entity_id} "
                f"({pre_buffer_label}buffer: {route.playback_buffer:g}s, {mode}{events_label})"
            )
            options.append(
                selector.SelectOptionDict(
                    value=f"edit:{route.satellite_entity_id}",
                    label=f"Edit {route.satellite_entity_id} -> {route.media_player_entity_id}",
                )
            )
            options.append(
                selector.SelectOptionDict(
                    value=f"remove:{route.satellite_entity_id}",
                    label=f"Remove {route.satellite_entity_id}",
                )
            )
        options.append(
            selector.SelectOptionDict(value="save", label="Save and finish")
        )
        routes_summary = (
            "\n".join(summary_lines)
            if summary_lines
            else "No external speaker routes configured."
        )
        return self.async_show_form(
            step_id="external_speakers",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        "action", default="save" if self._routes else "add"
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=options,
                            mode=selector.SelectSelectorMode.LIST,
                        )
                    )
                }
            ),
            description_placeholders={"routes_summary": routes_summary},
        )

    async def async_step_external_speaker_route(self, user_input=None):
        """Add or edit a single satellite-to-external-speaker route."""
        editing_route = next(
            (
                route
                for route in self._routes
                if self._editing_satellite_id
                and route.satellite_entity_id == self._editing_satellite_id
            ),
            None,
        )
        errors: dict[str, str] = {}
        current_values = user_input
        if user_input is not None:
            raw_action = user_input.get(CONF_FOLLOW_UP_ACTION, "")
            try:
                follow_up_action = validate_follow_up_action(raw_action)
            except ValueError:
                errors[CONF_FOLLOW_UP_ACTION] = "invalid_follow_up_action"
            else:
                new_route = ExternalSpeakerRoute(
                    satellite_entity_id=user_input[CONF_SATELLITE_ENTITY_ID],
                    media_player_entity_id=user_input[CONF_MEDIA_PLAYER_ENTITY_ID],
                    playback_buffer=float(
                        user_input.get(CONF_PLAYBACK_BUFFER, DEFAULT_PLAYBACK_BUFFER)
                    ),
                    follow_up_action=follow_up_action,
                    follow_up_preannounce=bool(
                        user_input.get(CONF_FOLLOW_UP_PREANNOUNCE, False)
                    ),
                    emit_playback_events=bool(
                        user_input.get(
                            CONF_EMIT_PLAYBACK_EVENTS, DEFAULT_EMIT_PLAYBACK_EVENTS
                        )
                    ),
                    pre_buffer=float(
                        user_input.get(CONF_PRE_BUFFER, DEFAULT_PRE_BUFFER)
                    ),
                )
                excluded = {new_route.satellite_entity_id}
                if self._editing_satellite_id:
                    excluded.add(self._editing_satellite_id)
                self._routes = [
                    route
                    for route in self._routes
                    if route.satellite_entity_id not in excluded
                ]
                self._routes.append(new_route)
                self._editing_satellite_id = None
                return await self.async_step_external_speakers()

        satellite_default = (
            current_values.get(CONF_SATELLITE_ENTITY_ID)
            if current_values is not None
            else (editing_route.satellite_entity_id if editing_route else None)
        )
        media_player_default = (
            current_values.get(CONF_MEDIA_PLAYER_ENTITY_ID)
            if current_values is not None
            else (editing_route.media_player_entity_id if editing_route else None)
        )
        buffer_default = (
            current_values.get(CONF_PLAYBACK_BUFFER, DEFAULT_PLAYBACK_BUFFER)
            if current_values is not None
            else (
                editing_route.playback_buffer
                if editing_route
                else DEFAULT_PLAYBACK_BUFFER
            )
        )
        preannounce_default = (
            bool(current_values.get(CONF_FOLLOW_UP_PREANNOUNCE, False))
            if current_values is not None
            else (editing_route.follow_up_preannounce if editing_route else False)
        )
        emit_events_default = (
            bool(
                current_values.get(
                    CONF_EMIT_PLAYBACK_EVENTS, DEFAULT_EMIT_PLAYBACK_EVENTS
                )
            )
            if current_values is not None
            else (
                editing_route.emit_playback_events
                if editing_route
                else DEFAULT_EMIT_PLAYBACK_EVENTS
            )
        )
        pre_buffer_default = (
            current_values.get(CONF_PRE_BUFFER, DEFAULT_PRE_BUFFER)
            if current_values is not None
            else (
                editing_route.pre_buffer
                if editing_route
                else DEFAULT_PRE_BUFFER
            )
        )
        action_suggested = (
            current_values.get(CONF_FOLLOW_UP_ACTION, "")
            if current_values is not None
            else (editing_route.follow_up_action if editing_route else "")
        )

        satellite_marker = (
            vol.Required(CONF_SATELLITE_ENTITY_ID, default=satellite_default)
            if satellite_default
            else vol.Required(CONF_SATELLITE_ENTITY_ID)
        )
        media_player_marker = (
            vol.Required(CONF_MEDIA_PLAYER_ENTITY_ID, default=media_player_default)
            if media_player_default
            else vol.Required(CONF_MEDIA_PLAYER_ENTITY_ID)
        )
        return self.async_show_form(
            step_id="external_speaker_route",
            data_schema=vol.Schema(
                {
                    satellite_marker: selector.EntitySelector(
                        selector.EntitySelectorConfig(domain="assist_satellite")
                    ),
                    media_player_marker: selector.EntitySelector(
                        selector.EntitySelectorConfig(domain="media_player")
                    ),
                    vol.Optional(
                        CONF_PLAYBACK_BUFFER,
                        default=buffer_default,
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=MIN_PLAYBACK_BUFFER,
                            max=MAX_PLAYBACK_BUFFER,
                            step=0.5,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement="seconds",
                        )
                    ),
                    vol.Optional(
                        CONF_PRE_BUFFER,
                        default=pre_buffer_default,
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=MIN_PRE_BUFFER,
                            max=MAX_PRE_BUFFER,
                            step=0.5,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement="seconds",
                        )
                    ),
                    vol.Optional(
                        CONF_FOLLOW_UP_PREANNOUNCE,
                        default=preannounce_default,
                    ): selector.BooleanSelector(),
                    vol.Optional(
                        CONF_EMIT_PLAYBACK_EVENTS,
                        default=emit_events_default,
                    ): selector.BooleanSelector(),
                    vol.Optional(
                        CONF_FOLLOW_UP_ACTION,
                        default="",
                        description={"suggested_value": action_suggested},
                    ): selector.TextSelector(
                        selector.TextSelectorConfig(type=selector.TextSelectorType.TEXT)
                    ),
                }
            ),
            errors=errors,
        )

    async def async_step_volume_ducking(self, user_input=None):
        """Manage per-satellite, multi-player volume ducking rules."""
        if user_input is not None:
            action = user_input.get("action", "save")
            if action == "add":
                self._editing_ducking_key = None
                return await self.async_step_volume_ducking_rule()
            if action.startswith("edit:"):
                self._editing_ducking_key = action.removeprefix("edit:")
                return await self.async_step_volume_ducking_rule()
            if action.startswith("remove:"):
                target_key = action.removeprefix("remove:")
                self._ducking_rules = [
                    rule
                    for rule in self._ducking_rules
                    if rule.rule_key != target_key
                ]
                return await self.async_step_volume_ducking()
            data = dict(self._pending_options or {})
            data[CONF_VOLUME_DUCKING_RULES] = [
                rule.to_dict() for rule in self._ducking_rules
            ]
            return self.async_create_entry(title="", data=data)

        options: list[selector.SelectOptionDict] = [
            selector.SelectOptionDict(value="add", label="Add volume ducking rule")
        ]
        summary_lines: list[str] = []
        for rule in self._ducking_rules:
            scope = rule.satellite_entity_id or "All satellites"
            mode_label = (
                f"{rule.mode} {rule.volume_level}%"
                if rule.mode in (DUCKING_MODE_RELATIVE, DUCKING_MODE_ABSOLUTE)
                else rule.mode
            )
            fade_label = (
                f", fade: {rule.fade_duration:g}s" if rule.fade_duration > 0 else ""
            )
            summary_lines.append(
                f"- {scope} -> {rule.media_player_entity_id} "
                f"({mode_label}, {rule.active_states}, {rule.phase}, "
                f"restore: {rule.restore_delay:g}s{fade_label})"
            )
            options.append(
                selector.SelectOptionDict(
                    value=f"edit:{rule.rule_key}",
                    label=f"Edit {scope} -> {rule.media_player_entity_id}",
                )
            )
            options.append(
                selector.SelectOptionDict(
                    value=f"remove:{rule.rule_key}",
                    label=f"Remove {scope} -> {rule.media_player_entity_id}",
                )
            )
        options.append(
            selector.SelectOptionDict(value="save", label="Save and finish")
        )
        rules_summary = (
            "\n".join(summary_lines)
            if summary_lines
            else "No volume ducking rules configured."
        )
        return self.async_show_form(
            step_id="volume_ducking",
            data_schema=vol.Schema(
                {
                    vol.Required(
                        "action", default="save" if self._ducking_rules else "add"
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=options,
                            mode=selector.SelectSelectorMode.LIST,
                        )
                    )
                }
            ),
            description_placeholders={"rules_summary": rules_summary},
        )

    async def async_step_volume_ducking_rule(self, user_input=None):
        """Add or edit one per-satellite/global media player ducking rule."""
        editing_rule = next(
            (
                rule
                for rule in self._ducking_rules
                if self._editing_ducking_key
                and rule.rule_key == self._editing_ducking_key
            ),
            None,
        )
        if user_input is not None:
            new_rule = VolumeDuckingRule(
                media_player_entity_id=user_input[CONF_MEDIA_PLAYER_ENTITY_ID],
                satellite_entity_id=str(
                    user_input.get(CONF_SATELLITE_ENTITY_ID) or ""
                ).strip(),
                mode=user_input.get(CONF_DUCKING_MODE, DEFAULT_DUCKING_MODE),
                volume_level=int(
                    round(
                        float(user_input.get(CONF_DUCKING_VOLUME, DEFAULT_DUCKING_VOLUME))
                    )
                ),
                min_volume=int(
                    round(
                        float(
                            user_input.get(
                                CONF_DUCKING_MIN_VOLUME, DEFAULT_DUCKING_MIN_VOLUME
                            )
                        )
                    )
                ),
                active_states=user_input.get(
                    CONF_DUCKING_ACTIVE_STATES, DEFAULT_DUCKING_ACTIVE_STATES
                ),
                phase=user_input.get(CONF_DUCKING_PHASE, DEFAULT_DUCKING_PHASE),
                restore_delay=float(
                    user_input.get(
                        CONF_DUCKING_RESTORE_DELAY, DEFAULT_DUCKING_RESTORE_DELAY
                    )
                ),
                fade_duration=float(
                    user_input.get(
                        CONF_DUCKING_FADE_DURATION, DEFAULT_DUCKING_FADE_DURATION
                    )
                ),
            )
            excluded = {new_rule.rule_key}
            if self._editing_ducking_key:
                excluded.add(self._editing_ducking_key)
            self._ducking_rules = [
                rule for rule in self._ducking_rules if rule.rule_key not in excluded
            ]
            self._ducking_rules.append(new_rule)
            self._editing_ducking_key = None
            return await self.async_step_volume_ducking()

        satellite_suggested = editing_rule.satellite_entity_id if editing_rule else ""
        media_player_default = (
            editing_rule.media_player_entity_id if editing_rule else None
        )
        media_player_marker = (
            vol.Required(CONF_MEDIA_PLAYER_ENTITY_ID, default=media_player_default)
            if media_player_default
            else vol.Required(CONF_MEDIA_PLAYER_ENTITY_ID)
        )
        satellite_marker = (
            vol.Optional(
                CONF_SATELLITE_ENTITY_ID,
                description={"suggested_value": satellite_suggested},
            )
            if satellite_suggested
            else vol.Optional(CONF_SATELLITE_ENTITY_ID)
        )
        return self.async_show_form(
            step_id="volume_ducking_rule",
            data_schema=vol.Schema(
                {
                    satellite_marker: selector.EntitySelector(
                        selector.EntitySelectorConfig(domain="assist_satellite")
                    ),
                    media_player_marker: selector.EntitySelector(
                        selector.EntitySelectorConfig(domain="media_player")
                    ),
                    vol.Required(
                        CONF_DUCKING_MODE,
                        default=(
                            editing_rule.mode if editing_rule else DEFAULT_DUCKING_MODE
                        ),
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=[
                                selector.SelectOptionDict(
                                    value=DUCKING_MODE_RELATIVE,
                                    label="Relative (% of current volume)",
                                ),
                                selector.SelectOptionDict(
                                    value=DUCKING_MODE_ABSOLUTE,
                                    label="Absolute (target %, never louder)",
                                ),
                                selector.SelectOptionDict(
                                    value=DUCKING_MODE_MUTE,
                                    label="Mute",
                                ),
                                selector.SelectOptionDict(
                                    value=DUCKING_MODE_PAUSE,
                                    label="Pause and resume",
                                ),
                            ],
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_DUCKING_VOLUME,
                        default=(
                            editing_rule.volume_level
                            if editing_rule
                            else DEFAULT_DUCKING_VOLUME
                        ),
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=0,
                            max=100,
                            step=5,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement="%",
                        )
                    ),
                    vol.Optional(
                        CONF_DUCKING_MIN_VOLUME,
                        default=(
                            editing_rule.min_volume
                            if editing_rule
                            else DEFAULT_DUCKING_MIN_VOLUME
                        ),
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=0,
                            max=100,
                            step=5,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement="%",
                        )
                    ),
                    vol.Required(
                        CONF_DUCKING_ACTIVE_STATES,
                        default=(
                            editing_rule.active_states
                            if editing_rule
                            else DEFAULT_DUCKING_ACTIVE_STATES
                        ),
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=[
                                selector.SelectOptionDict(
                                    value=DUCKING_ACTIVE_PLAYING,
                                    label="Playing only",
                                ),
                                selector.SelectOptionDict(
                                    value=DUCKING_ACTIVE_PLAYING_OR_ON,
                                    label="Playing or on (TVs / AVRs)",
                                ),
                                selector.SelectOptionDict(
                                    value=DUCKING_ACTIVE_ALWAYS,
                                    label="Always (except off / unavailable)",
                                ),
                            ],
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Required(
                        CONF_DUCKING_PHASE,
                        default=(
                            editing_rule.phase
                            if editing_rule
                            else DEFAULT_DUCKING_PHASE
                        ),
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=[
                                selector.SelectOptionDict(
                                    value=DUCKING_PHASE_FULL_TURN,
                                    label="Full turn (listening + reply + follow-ups)",
                                ),
                                selector.SelectOptionDict(
                                    value=DUCKING_PHASE_LISTENING_ONLY,
                                    label="Listening only (restore before reply)",
                                ),
                            ],
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Optional(
                        CONF_DUCKING_RESTORE_DELAY,
                        default=(
                            editing_rule.restore_delay
                            if editing_rule
                            else DEFAULT_DUCKING_RESTORE_DELAY
                        ),
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=MIN_DUCKING_RESTORE_DELAY,
                            max=MAX_DUCKING_RESTORE_DELAY,
                            step=0.5,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement="seconds",
                        )
                    ),
                    vol.Optional(
                        CONF_DUCKING_FADE_DURATION,
                        default=(
                            editing_rule.fade_duration
                            if editing_rule
                            else DEFAULT_DUCKING_FADE_DURATION
                        ),
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=MIN_DUCKING_FADE_DURATION,
                            max=MAX_DUCKING_FADE_DURATION,
                            step=0.5,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement="seconds",
                        )
                    ),
                }
            ),
        )
