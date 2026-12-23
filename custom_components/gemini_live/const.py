"""Constants for the Gemini Live integration."""

DOMAIN = "gemini_live"

CONF_API_KEY = "api_key"
CONF_PROVIDER = "provider"
CONF_MODEL = "model"
CONF_VOICE = "voice"
CONF_SPEECH_LANGUAGE = "speech_language"
CONF_USE_EXTENDED_VOICES = "use_extended_voices"
CONF_SYSTEM_INSTRUCTION = "system_instruction"
CONF_OVERRIDE_DEFAULT_INSTRUCTIONS = "override_default_instructions"
CONF_DETAILED_LOGGING = "detailed_logging"
CONF_TRANSCRIBE_GEMINI = "transcribe_gemini"
CONF_TRANSCRIBE_GPT = "transcribe_gpt"
CONF_ENCOURAGE_WEB_SEARCH = "encourage_web_search"
CONF_SEARCH_GROUNDING = "search_grounding"
CONF_ENABLE_SOUND_RESPONSES = "enable_sound_responses"
CONF_ENABLE_SILENT_RESPONSES = "enable_silent_responses"
CONF_FOLLOW_UP_ONLY_AFTER_QUESTION = "follow_up_only_after_question"
CONF_THINKING_LEVEL = "thinking_level"
CONF_SUPPORT_BARGE_IN = "support_barge_in"
CONF_AFFECTIVE_DIALOG = "affective_dialog"
CONF_RESPONSE_TIMEOUT = "response_timeout"
CONF_EXTERNAL_SPEAKER_ROUTES = "external_speaker_routes"
CONF_CONFIGURE_EXTERNAL_SPEAKERS = "configure_external_speakers"
CONF_SATELLITE_ENTITY_ID = "satellite_entity_id"
CONF_MEDIA_PLAYER_ENTITY_ID = "media_player_entity_id"
CONF_PLAYBACK_BUFFER = "playback_buffer"
CONF_FOLLOW_UP_ACTION = "follow_up_action"
CONF_FOLLOW_UP_PREANNOUNCE = "follow_up_preannounce"
CONF_EMIT_PLAYBACK_EVENTS = "emit_playback_events"
CONF_PRE_BUFFER = "pre_buffer"
CONF_VOLUME_DUCKING_RULES = "volume_ducking_rules"
CONF_CONFIGURE_VOLUME_DUCKING = "configure_volume_ducking"
CONF_DUCKING_MODE = "mode"
CONF_DUCKING_VOLUME = "volume_level"
CONF_DUCKING_MIN_VOLUME = "min_volume"
CONF_DUCKING_ACTIVE_STATES = "active_states"
CONF_DUCKING_PHASE = "phase"
CONF_DUCKING_RESTORE_DELAY = "restore_delay"
CONF_DUCKING_FADE_DURATION = "fade_duration"
DUCKING_MODE_RELATIVE = "relative"
DUCKING_MODE_ABSOLUTE = "absolute"
DUCKING_MODE_MUTE = "mute"
DUCKING_MODE_PAUSE = "pause"
DUCKING_MODES = (
    DUCKING_MODE_RELATIVE,
    DUCKING_MODE_ABSOLUTE,
    DUCKING_MODE_MUTE,
    DUCKING_MODE_PAUSE,
)
DUCKING_ACTIVE_PLAYING = "playing"
DUCKING_ACTIVE_PLAYING_OR_ON = "playing_or_on"
DUCKING_ACTIVE_ALWAYS = "always"
DUCKING_ACTIVE_STATES = (
    DUCKING_ACTIVE_PLAYING,
    DUCKING_ACTIVE_PLAYING_OR_ON,
    DUCKING_ACTIVE_ALWAYS,
)
DUCKING_PHASE_FULL_TURN = "full_turn"
DUCKING_PHASE_LISTENING_ONLY = "listening_only"
DUCKING_PHASES = (DUCKING_PHASE_FULL_TURN, DUCKING_PHASE_LISTENING_ONLY)

DEFAULT_MODEL = "gemini-3.1-flash-live-preview"
DEFAULT_VOICE = "Puck"
DEFAULT_TRANSCRIBE_GEMINI = False
DEFAULT_TRANSCRIBE_GPT = False
DEFAULT_ENCOURAGE_WEB_SEARCH = False
DEFAULT_SEARCH_GROUNDING = False
DEFAULT_ENABLE_SOUND_RESPONSES = False
DEFAULT_ENABLE_SILENT_RESPONSES = False
DEFAULT_FOLLOW_UP_ONLY_AFTER_QUESTION = False
DEFAULT_OVERRIDE_DEFAULT_INSTRUCTIONS = False
DEFAULT_THINKING_LEVEL = "low"
DEFAULT_SUPPORT_BARGE_IN = False
DEFAULT_AFFECTIVE_DIALOG = False
DEFAULT_RESPONSE_TIMEOUT = 30
MIN_RESPONSE_TIMEOUT = 15
MAX_RESPONSE_TIMEOUT = 120
DEFAULT_PLAYBACK_BUFFER = 2.0
MIN_PLAYBACK_BUFFER = 0.0
MAX_PLAYBACK_BUFFER = 15.0
DEFAULT_PRE_BUFFER = 0.0
MIN_PRE_BUFFER = 0.0
MAX_PRE_BUFFER = 10.0
DEFAULT_EMIT_PLAYBACK_EVENTS = False
DEFAULT_DUCKING_MODE = DUCKING_MODE_RELATIVE
DEFAULT_DUCKING_VOLUME = 30
DEFAULT_DUCKING_MIN_VOLUME = 0
DEFAULT_DUCKING_ACTIVE_STATES = DUCKING_ACTIVE_PLAYING
DEFAULT_DUCKING_PHASE = DUCKING_PHASE_FULL_TURN
DEFAULT_DUCKING_RESTORE_DELAY = 0.5
MIN_DUCKING_RESTORE_DELAY = 0.0
MAX_DUCKING_RESTORE_DELAY = 10.0
DEFAULT_DUCKING_FADE_DURATION = 0.0
MIN_DUCKING_FADE_DURATION = 0.0
MAX_DUCKING_FADE_DURATION = 5.0
EVENT_EXTERNAL_SPEAKER_PLAYBACK_STARTED = "gemini_live_external_speaker_playback_started"
EVENT_EXTERNAL_SPEAKER_PLAYBACK_FINISHED = "gemini_live_external_speaker_playback_finished"
PROVIDER_GEMINI = "gemini"
PROVIDER_OPENAI = "openai"
PROVIDER_PERSONAPLEX = "personaplex"
PROVIDER_QWEN = "qwen"
PROVIDER_NOVA = "nova"
CONF_AWS_REGION = "aws_region"
CONF_AWS_ACCESS_KEY_ID = "aws_access_key_id"
CONF_AWS_SECRET_ACCESS_KEY = "aws_secret_access_key"
CONF_AWS_SESSION_TOKEN = "aws_session_token"
CONF_TRANSCRIBE_NOVA = "transcribe_nova"
NOVA_DEFAULT_MODEL = "amazon.nova-2-5-sonic"
NOVA_AVAILABLE_MODELS = [NOVA_DEFAULT_MODEL, "amazon.nova-2-sonic-v1:0"]
NOVA_REGIONS = ["us-east-1", "us-west-2", "eu-north-1", "ap-northeast-1"]
NOVA_DEFAULT_VOICE = "tiffany"
NOVA_AVAILABLE_VOICES = {
    "tiffany": "English (US, multilingual)",
    "matthew": "English (US, multilingual)",
    "amy": "English (UK)",
    "olivia": "English (Australia)",
    "kiara": "English (India) / Hindi",
    "arjun": "English (India) / Hindi",
    "ambre": "French",
    "florian": "French",
    "beatrice": "Italian",
    "lorenzo": "Italian",
    "tina": "German",
    "lennart": "German",
    "lupe": "Spanish (US)",
    "carlos": "Spanish (US)",
    "carolina": "Portuguese (Brazil)",
    "leo": "Portuguese (Brazil)",
}
NOVA_SUPPORTED_LANGUAGES = [
    "en", "en-US", "en-GB", "en-AU", "en-IN", "fr", "fr-FR", "it", "it-IT",
    "de", "de-DE", "es", "es-US", "pt", "pt-BR", "hi", "hi-IN",
]
CONF_TRANSCRIBE_QWEN = "transcribe_qwen"
QWEN_REALTIME_URL = "wss://maas.qwencloudapi.com/api-ws/v1/realtime"
QWEN_DEFAULT_MODEL = "qwen3.8-omni-flash-realtime"
QWEN_AVAILABLE_MODELS = [
    QWEN_DEFAULT_MODEL,
    "qwen3.5-omni-plus-realtime",
    "qwen3.5-omni-flash-realtime",
    "qwen3.5-omni-plus-realtime-2026-03-15",
    "qwen3.5-omni-flash-realtime-2026-03-15",
]
QWEN_SUPPORTED_LANGUAGES = [
    "en", "en-US", "zh", "fr", "de", "ru", "it", "es", "pt", "ja", "ko",
    "th", "id", "ar", "vi", "tr", "fi", "pl", "hi", "nl", "cs", "ur",
    "tl", "sv", "da", "he", "is", "ms", "no", "fa",
]
QWEN_DEFAULT_VOICE = "Tina"
QWEN_AVAILABLE_VOICES = [
    "Tina", "Cindy", "Serena", "Ryan", "Jennifer", "Katerina", "Aiden", "Mione",
]


PROVIDER_ELEVENLABS = "elevenlabs"
CONF_TRANSCRIBE_ELEVENLABS = "transcribe_elevenlabs"
CONF_ELEVENLABS_AGENT_ID = "elevenlabs_agent_id"
# The agent's LLM. ElevenLabs offers many more; these answered tool-calling
# smart-home turns in about two seconds in testing. Any other model ID from
# the ElevenLabs Agents documentation can be entered as a custom value.
ELEVENLABS_DEFAULT_MODEL = "gemini-3.1-flash-lite"
ELEVENLABS_AVAILABLE_MODELS = [
    ELEVENLABS_DEFAULT_MODEL,
    "claude-haiku-4-5",
    "gpt-4.1-mini",
]
# "Jessica", a premade multilingual voice available to every account.
ELEVENLABS_DEFAULT_VOICE = "cgSgspJ2msm6clMCkdW9"
# Languages of ElevenLabs' multilingual conversational TTS models.
ELEVENLABS_SUPPORTED_LANGUAGES = [
    "ar", "bg", "cs", "da", "de", "el", "en", "en-US", "es", "fi", "fil", "fr",
    "hi", "hr", "hu", "id", "it", "ja", "ko", "ms", "nl", "no", "pl", "pt",
    "ro", "ru", "sk", "sv", "ta", "tr", "uk", "vi", "zh",
]


def qwen_supports_tools(model: str | None) -> bool:
    """Only expose documented, function-calling Omni Realtime models."""
    return model in QWEN_AVAILABLE_MODELS


GEMINI_LIVE_TTS_PLACEHOLDER = "-- gemini live --"
GEMINI_LIVE_LISTEN_TOKEN_PREFIX = "-- gemini live listen --"
DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a helpful, concise voice assistant for the user's smart home, powered by Home Assistant. "
    "Use the available tools to control devices, check states, run scripts, and query sensors. "
    "Always call the appropriate tool when the user asks to control something or queries a device state. "
    "Keep responses short, friendly, and natural for voice synthesis. "
    "Avoid formatting like bullet points, lists, bolding, or markdown in your speech."
)
OPENAI_SYSTEM_INSTRUCTION = (
    f"{DEFAULT_SYSTEM_INSTRUCTION}\n\n"
    "Aim for a balanced, natural voice response: answer the user's question fully "
    "enough to be useful, then stop. Lead with the direct result or confirmation. "
    "Include necessary context, clarification, or a brief follow-up question, but "
    "avoid unnecessary background, repetition, and conversational filler. Give "
    "more detail when the user asks for it or when the task genuinely needs it."
)

ELEVENLABS_SYSTEM_INSTRUCTION = (
    f"{DEFAULT_SYSTEM_INSTRUCTION}\n\n"
    "Answer the request and stop. Do not end replies by offering further help "
    "or asking whether there is anything else, and do not ask follow-up "
    "questions unless you need information to complete the request."
)

GEMINI_LIVE_1_MODEL = "gemini-live-1"
GEMINI_4_LIVE_MODEL = "gemini-4-live"
EXTENDED_THINKING_MODEL = "gemini-3.8-live-extended-thinking"
AVAILABLE_MODELS = [
    GEMINI_LIVE_1_MODEL,
    GEMINI_4_LIVE_MODEL,
    "gemini-3.8-live",
    EXTENDED_THINKING_MODEL,
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
]

EXTENDED_VOICES_MODELS = {
    GEMINI_LIVE_1_MODEL,
    GEMINI_4_LIVE_MODEL,
}

MINIMAL_THINKING_MODELS = {
    GEMINI_LIVE_1_MODEL,
    GEMINI_4_LIVE_MODEL,
}

THINKING_LEVELS = ["low", "medium", "high"]
MINIMAL_THINKING_LEVEL = "minimal"
THINKING_LEVELS_WITH_MINIMAL = [MINIMAL_THINKING_LEVEL, *THINKING_LEVELS]

SPEECH_LANGUAGE_MODELS = {
    GEMINI_LIVE_1_MODEL,
    GEMINI_4_LIVE_MODEL,
    "gemini-3.8-live",
    EXTENDED_THINKING_MODEL,
}


def supports_thinking_level(model: str | None) -> bool:
    """Return whether a model exposes configurable background reasoning."""
    return model in MINIMAL_THINKING_MODELS or model == EXTENDED_THINKING_MODEL


# Model generations that expose the affective-dialog setting. Affective
# dialog lets the model read the tone and emotion in the user's voice and
# adapt its own speaking style to match. The Gemini 3.8 Live generation
# removed the feature from the API entirely: sending enable_affective_dialog
# to those models aborts the session with "Request contains an invalid
# argument" (websocket close 1007), and Gemini 3.1 Flash Live never
# supported it. Only the 2.5 native-audio generation accepts the field.
AFFECTIVE_DIALOG_MODELS = {
    "gemini-2.5-flash-native-audio-preview-12-2025",
}


def supports_affective_dialog(model: str | None) -> bool:
    """Return whether a model supports the affective-dialog setting."""
    if not model:
        return False
    return model in AFFECTIVE_DIALOG_MODELS


OPENAI_DEFAULT_MODEL = "gpt-realtime-2.1"
OPENAI_DEFAULT_VOICE = "marin"
OPENAI_AVAILABLE_MODELS = [
    "gpt-realtime-2.1",
    "gpt-realtime-2.1-mini",
    "gpt-realtime-2",
    "gpt-realtime-1.5",
]
OPENAI_AVAILABLE_VOICES_INFO: list[tuple[str, str]] = [
    ("marin", "Natural and expressive; recommended"),
    ("cedar", "Natural and expressive; recommended"),
    ("alloy", "Neutral and balanced"),
    ("ash", "Clear and conversational"),
    ("ballad", "Warm and expressive"),
    ("coral", "Friendly and bright"),
    ("echo", "Smooth and measured"),
    ("sage", "Calm and composed"),
    ("shimmer", "Bright and energetic"),
    ("verse", "Versatile and natural"),
]

PERSONAPLEX_DEFAULT_MODEL = "fal-ai/personaplex/realtime"
PERSONAPLEX_AVAILABLE_MODELS = [PERSONAPLEX_DEFAULT_MODEL]
PERSONAPLEX_DEFAULT_VOICE = "NATF2"
PERSONAPLEX_AVAILABLE_VOICES_INFO: list[tuple[str, str]] = [
    *((f"NATF{i}", "Natural female") for i in range(4)),
    *((f"NATM{i}", "Natural male") for i in range(4)),
    *((f"VARF{i}", "Variety female") for i in range(5)),
    *((f"VARM{i}", "Variety male") for i in range(5)),
]

# Languages supported by Gemini native audio models.
# Source: https://ai.google.dev/gemini-api/docs/speech-generation#supported-languages
# Regional English codes are also exposed for Home Assistant pipeline compatibility.
SUPPORTED_LANGUAGES = [
    "af",
    "am",
    "ar",
    "az",
    "be",
    "bg",
    "bn",
    "ca",
    "ceb",
    "cmn",
    "cs",
    "da",
    "de",
    "el",
    "en",
    "en-AU",
    "en-GB",
    "en-IE",
    "en-IN",
    "en-NG",
    "en-SG",
    "en-US",
    "es",
    "et",
    "eu",
    "fa",
    "fi",
    "fil",
    "fr",
    "gl",
    "gu",
    "he",
    "hi",
    "hr",
    "ht",
    "hu",
    "hy",
    "id",
    "is",
    "it",
    "ja",
    "jv",
    "ka",
    "kn",
    "ko",
    "kok",
    "la",
    "lb",
    "lo",
    "lt",
    "lv",
    "mai",
    "mg",
    "mk",
    "ml",
    "mn",
    "mr",
    "ms",
    "my",
    "nb",
    "ne",
    "nl",
    "nn",
    "or",
    "pa",
    "pl",
    "ps",
    "pt",
    "ro",
    "ru",
    "sd",
    "si",
    "sk",
    "sl",
    "sq",
    "sr",
    "sv",
    "sw",
    "ta",
    "te",
    "th",
    "tr",
    "uk",
    "ur",
    "vi",
]

# Full list of 30 prebuilt voices available for Gemini Live / TTS.
# Source: https://ai.google.dev/gemini-api/docs/speech-generation
# Format: (voice_name, gender, description)
AVAILABLE_VOICES_INFO: list[tuple[str, str, str]] = [
    # --- Female voices ---
    ("Zephyr", "female", "Bright and clear"),
    ("Kore", "female", "Strong and firm"),
    ("Leda", "female", "Youthful and energetic"),
    ("Aoede", "female", "Relaxed and natural"),
    ("Callirhoe", "female", "Friendly and easy-going"),
    ("Autonoe", "female", "Bright and cheerful"),
    ("Despina", "female", "Smooth and gentle"),
    ("Erinome", "female", "Clear and articulate"),
    ("Laomedeia", "female", "Positive and upbeat"),
    ("Achernar", "female", "Soft and warm"),
    ("Gacrux", "female", "Mature and steady"),
    ("Vindemiatrix", "female", "Gentle and delicate"),
    ("Sulafat", "female", "Warm and approachable"),
    # --- Male voices ---
    ("Puck", "male", "Upbeat and lively"),
    ("Charon", "male", "Calm and professional"),
    ("Fenrir", "male", "Passionate and energetic"),
    ("Orus", "male", "Calm and firm"),
    ("Enceladus", "male", "Soft and breathy"),
    ("Iapetus", "male", "Clear and clean"),
    ("Umbriel", "male", "Relaxed and easy-going"),
    ("Algieba", "male", "Smooth and flowing"),
    ("Algenib", "male", "Gravelly and textured"),
    ("Rasalgethi", "male", "Professional narrator"),
    ("Alnilam", "male", "Confident and firm"),
    ("Schedar", "male", "Even and steady"),
    ("Pulcherrima", "male", "Forward and enterprising"),
    ("Achird", "male", "Friendly and kind"),
    ("Zubenelgenubi", "male", "Casual and relaxed"),
    ("Sadachbia", "male", "Lively and vivid"),
    ("Sadaltager", "male", "Knowledgeable and learned"),
]

# Flat list of voice names for selectors (deduplicated, preserving order)
AVAILABLE_VOICES: list[str] = list(
    dict.fromkeys(name for name, _, _ in AVAILABLE_VOICES_INFO)
)

# Runtime objects stored under hass.data[DOMAIN][config_entry_id].
GEMINI_CLIENT_KEY = "gemini_client"
GEMINI_SESSION_MANAGER_KEY = "session_manager"
GEMINI_TURN_STORE_KEY = "turn_store"
GEMINI_TTS_ENTITY_ID_KEY = "tts_entity_id"
GEMINI_EXTERNAL_COORDINATOR_KEY = "external_speaker_coordinator"
GEMINI_DUCKING_MANAGER_KEY = "volume_ducking_manager"
ELEVENLABS_CACHE_KEY = "elevenlabs_cache"
ELEVENLABS_CACHE_SAVE_KEY = "elevenlabs_cache_save"
ELEVENLABS_CACHE_STORE_KEY = "elevenlabs_cache_store"
