"""Multi-player, per-satellite volume ducking for voice turns."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
import logging
import time
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .const import (
    CONF_DUCKING_ACTIVE_STATES,
    CONF_DUCKING_FADE_DURATION,
    CONF_DUCKING_MIN_VOLUME,
    CONF_DUCKING_MODE,
    CONF_DUCKING_PHASE,
    CONF_DUCKING_RESTORE_DELAY,
    CONF_DUCKING_VOLUME,
    CONF_MEDIA_PLAYER_ENTITY_ID,
    CONF_SATELLITE_ENTITY_ID,
    CONF_VOLUME_DUCKING_RULES,
    DEFAULT_DUCKING_ACTIVE_STATES,
    DEFAULT_DUCKING_FADE_DURATION,
    DEFAULT_DUCKING_MIN_VOLUME,
    DEFAULT_DUCKING_MODE,
    DEFAULT_DUCKING_PHASE,
    DEFAULT_DUCKING_RESTORE_DELAY,
    DEFAULT_DUCKING_VOLUME,
    DUCKING_ACTIVE_ALWAYS,
    DUCKING_ACTIVE_PLAYING,
    DUCKING_ACTIVE_PLAYING_OR_ON,
    DUCKING_ACTIVE_STATES,
    DUCKING_MODE_ABSOLUTE,
    DUCKING_MODE_MUTE,
    DUCKING_MODE_PAUSE,
    DUCKING_MODE_RELATIVE,
    DUCKING_MODES,
    DUCKING_PHASE_FULL_TURN,
    DUCKING_PHASE_LISTENING_ONLY,
    DUCKING_PHASES,
    MAX_DUCKING_FADE_DURATION,
    MAX_DUCKING_RESTORE_DELAY,
    MIN_DUCKING_FADE_DURATION,
    MIN_DUCKING_RESTORE_DELAY,
)

_LOGGER = logging.getLogger(__name__)
_INACTIVE_STATES = frozenset({"unavailable", "unknown", "off", "standby"})


def _clamp_int(value: Any, min_val: int, max_val: int, default: int) -> int:
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


def _clamp_float(value: Any, min_val: float, max_val: float, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(min_val, min(max_val, parsed))


@dataclass(frozen=True, slots=True)
class VolumeDuckingRule:
    """Volume ducking configuration for one media player (optionally per satellite)."""

    media_player_entity_id: str
    satellite_entity_id: str = ""
    mode: str = DEFAULT_DUCKING_MODE
    volume_level: int = DEFAULT_DUCKING_VOLUME
    min_volume: int = DEFAULT_DUCKING_MIN_VOLUME
    active_states: str = DEFAULT_DUCKING_ACTIVE_STATES
    phase: str = DEFAULT_DUCKING_PHASE
    restore_delay: float = DEFAULT_DUCKING_RESTORE_DELAY
    fade_duration: float = DEFAULT_DUCKING_FADE_DURATION

    @property
    def rule_key(self) -> str:
        """Return unique key scoping a media player rule per satellite."""
        return f"{self.satellite_entity_id or '*'}|{self.media_player_entity_id}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the rule for config entry storage."""
        return {
            CONF_SATELLITE_ENTITY_ID: self.satellite_entity_id,
            CONF_MEDIA_PLAYER_ENTITY_ID: self.media_player_entity_id,
            CONF_DUCKING_MODE: self.mode,
            CONF_DUCKING_VOLUME: self.volume_level,
            CONF_DUCKING_MIN_VOLUME: self.min_volume,
            CONF_DUCKING_ACTIVE_STATES: self.active_states,
            CONF_DUCKING_PHASE: self.phase,
            CONF_DUCKING_RESTORE_DELAY: self.restore_delay,
            CONF_DUCKING_FADE_DURATION: self.fade_duration,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VolumeDuckingRule | None:
        """Parse one stored ducking rule, returning None if invalid."""
        if not isinstance(data, Mapping):
            return None
        media_player_id = str(data.get(CONF_MEDIA_PLAYER_ENTITY_ID) or "").strip()
        if not media_player_id:
            return None
        satellite_id = str(data.get(CONF_SATELLITE_ENTITY_ID) or "").strip()
        mode = str(data.get(CONF_DUCKING_MODE) or DEFAULT_DUCKING_MODE)
        if mode not in DUCKING_MODES:
            mode = DEFAULT_DUCKING_MODE
        active_states = str(
            data.get(CONF_DUCKING_ACTIVE_STATES) or DEFAULT_DUCKING_ACTIVE_STATES
        )
        if active_states not in DUCKING_ACTIVE_STATES:
            active_states = DEFAULT_DUCKING_ACTIVE_STATES
        phase = str(data.get(CONF_DUCKING_PHASE) or DEFAULT_DUCKING_PHASE)
        if phase not in DUCKING_PHASES:
            phase = DEFAULT_DUCKING_PHASE
        return cls(
            media_player_entity_id=media_player_id,
            satellite_entity_id=satellite_id,
            mode=mode,
            volume_level=_clamp_int(
                data.get(CONF_DUCKING_VOLUME, DEFAULT_DUCKING_VOLUME),
                0,
                100,
                DEFAULT_DUCKING_VOLUME,
            ),
            min_volume=_clamp_int(
                data.get(CONF_DUCKING_MIN_VOLUME, DEFAULT_DUCKING_MIN_VOLUME),
                0,
                100,
                DEFAULT_DUCKING_MIN_VOLUME,
            ),
            active_states=active_states,
            phase=phase,
            restore_delay=_clamp_float(
                data.get(CONF_DUCKING_RESTORE_DELAY, DEFAULT_DUCKING_RESTORE_DELAY),
                MIN_DUCKING_RESTORE_DELAY,
                MAX_DUCKING_RESTORE_DELAY,
                DEFAULT_DUCKING_RESTORE_DELAY,
            ),
            fade_duration=_clamp_float(
                data.get(CONF_DUCKING_FADE_DURATION, DEFAULT_DUCKING_FADE_DURATION),
                MIN_DUCKING_FADE_DURATION,
                MAX_DUCKING_FADE_DURATION,
                DEFAULT_DUCKING_FADE_DURATION,
            ),
        )


def parse_volume_ducking_rules(raw: Any) -> list[VolumeDuckingRule]:
    """Parse and deduplicate ducking rules by rule_key (last entry wins)."""
    if not isinstance(raw, list):
        return []
    by_key: dict[str, VolumeDuckingRule] = {}
    for item in raw:
        rule = VolumeDuckingRule.from_dict(item)
        if rule is None:
            continue
        if rule.rule_key in by_key:
            del by_key[rule.rule_key]
        by_key[rule.rule_key] = rule
    return list(by_key.values())


def find_volume_ducking_rules(
    hass: HomeAssistant,
    config: Mapping[str, Any],
    satellite_id: str | None,
    device_id: str | None,
) -> list[VolumeDuckingRule]:
    """Resolve matching ducking rules for a voice turn (satellite overrides global)."""
    rules = parse_volume_ducking_rules(config.get(CONF_VOLUME_DUCKING_RULES))
    if not rules:
        return []

    ent_reg = None
    try:
        ent_reg = er.async_get(hass)
    except Exception:  # noqa: BLE001
        ent_reg = None

    by_media_player: dict[str, VolumeDuckingRule] = {}
    for rule in rules:
        if not rule.satellite_entity_id:
            by_media_player[rule.media_player_entity_id] = rule

    for rule in rules:
        if not rule.satellite_entity_id:
            continue
        matched = False
        if satellite_id and rule.satellite_entity_id == satellite_id:
            matched = True
        elif device_id and ent_reg is not None:
            ent_entry = ent_reg.async_get(rule.satellite_entity_id)
            if ent_entry is not None and ent_entry.device_id == device_id:
                matched = True
        if matched:
            by_media_player[rule.media_player_entity_id] = rule

    return list(by_media_player.values())


def _is_state_eligible(state_str: str, active_states: str) -> bool:
    """Return whether a media player state should be ducked."""
    lowered = state_str.lower()
    if lowered in _INACTIVE_STATES:
        return False
    if active_states == DUCKING_ACTIVE_PLAYING:
        return lowered == "playing"
    if active_states == DUCKING_ACTIVE_PLAYING_OR_ON:
        return lowered in ("playing", "on", "buffering")
    if active_states == DUCKING_ACTIVE_ALWAYS:
        return True
    return lowered == "playing"


@dataclass(slots=True)
class _DuckedPlayerState:
    """Original pre-duck snapshot and ref-counting state for one media player."""

    entity_id: str
    mode: str
    original_volume: float | None = None
    ducked_volume: float | None = None
    original_muted: bool | None = None
    was_paused_by_us: bool = False
    restore_delay: float = DEFAULT_DUCKING_RESTORE_DELAY
    fade_duration: float = DEFAULT_DUCKING_FADE_DURATION
    tokens: set[str] = field(default_factory=set)
    restore_task: asyncio.Task[Any] | None = None


class VolumeDuckingManager:
    """Manage ref-counted multi-player volume ducking across voice turns."""

    VOLUME_CHANGE_TOLERANCE = 0.025
    FADE_STEP_INTERVAL = 0.15
    FOLLOWUP_GRACE_TTL = 45.0
    SAFETY_RESTORE_TIMEOUT = 180.0
    TTS_FETCH_START_TIMEOUT = 15.0
    TTS_STREAM_FINISH_TIMEOUT = 180.0

    def __init__(self) -> None:
        """Initialize the manager."""
        self._hass: HomeAssistant | None = None
        self._players: dict[str, _DuckedPlayerState] = {}
        self._token_players: dict[str, set[str]] = {}
        self._token_phases: dict[str, dict[str, str]] = {}
        self._token_safety_timers: dict[str, asyncio.TimerHandle] = {}
        self._pending_followup_tokens: dict[str, tuple[str, asyncio.TimerHandle]] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._playback_tasks: dict[str, asyncio.Task[Any]] = {}

    def _spawn(self, hass: HomeAssistant, coro: Any, name: str) -> asyncio.Task[Any]:
        if hasattr(hass, "async_create_task"):
            task = hass.async_create_task(coro, name)
        else:
            task = asyncio.create_task(coro, name=name)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    def _cancel_safety_timer(self, conversation_id: str) -> None:
        if timer := self._token_safety_timers.pop(conversation_id, None):
            timer.cancel()

    def _schedule_safety_timer(
        self, hass: HomeAssistant, conversation_id: str
    ) -> None:
        self._cancel_safety_timer(conversation_id)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        def _on_timeout() -> None:
            self._token_safety_timers.pop(conversation_id, None)
            _LOGGER.warning(
                "Volume ducking safety timeout reached for conversation %s; restoring",
                conversation_id,
            )
            self.finish_turn(hass, conversation_id, immediate=True)

        self._token_safety_timers[conversation_id] = loop.call_later(
            self.SAFETY_RESTORE_TIMEOUT, _on_timeout
        )

    def _clear_pending_followup_for_conv(self, conversation_id: str) -> None:
        for dev_id, (conv_id, timer) in list(self._pending_followup_tokens.items()):
            if conv_id == conversation_id:
                self._pending_followup_tokens.pop(dev_id, None)
                timer.cancel()

    def has_active_players(self, conversation_id: str) -> bool:
        """Return whether a conversation currently holds any ducked players."""
        return bool(self._token_players.get(conversation_id))

    def start_turn(
        self,
        hass: HomeAssistant,
        config: Mapping[str, Any],
        *,
        conversation_id: str,
        satellite_id: str | None = None,
        device_id: str | None = None,
    ) -> str | None:
        """Start or continue ducking for a voice turn without blocking STT."""
        self._hass = hass

        # Cancel any prior playback release waiter for this conversation.
        if old_pb_task := self._playback_tasks.pop(conversation_id, None):
            if not old_pb_task.done():
                old_pb_task.cancel()

        rules = find_volume_ducking_rules(hass, config, satellite_id, device_id)

        adopted = False
        if device_id and (pending := self._pending_followup_tokens.pop(device_id, None)):
            old_conv_id, grace_timer = pending
            grace_timer.cancel()
            if old_conv_id != conversation_id:
                self._cancel_safety_timer(old_conv_id)
                if old_pb_task := self._playback_tasks.pop(old_conv_id, None):
                    if not old_pb_task.done():
                        old_pb_task.cancel()
                old_players = self._token_players.pop(old_conv_id, set())
                old_phases = self._token_phases.pop(old_conv_id, {})
                if old_players:
                    adopted = True
                    target_players = self._token_players.setdefault(
                        conversation_id, set()
                    )
                    target_phases = self._token_phases.setdefault(conversation_id, {})
                    target_players.update(old_players)
                    target_phases.update(old_phases)
                    for entity_id in old_players:
                        if state := self._players.get(entity_id):
                            state.tokens.discard(old_conv_id)
                            state.tokens.add(conversation_id)
                _LOGGER.debug(
                    "Adopted ducking state %s -> %s for device %s (%d players)",
                    old_conv_id,
                    conversation_id,
                    device_id,
                    len(old_players),
                )
            else:
                adopted = self.has_active_players(conversation_id)

        if not rules and not adopted:
            return None

        self._token_players.setdefault(conversation_id, set())
        phases = self._token_phases.setdefault(conversation_id, {})
        rules_to_apply: list[VolumeDuckingRule] = []
        held = self._token_players[conversation_id]
        for rule in rules:
            phases[rule.media_player_entity_id] = rule.phase
            if rule.media_player_entity_id not in held:
                rules_to_apply.append(rule)

        self._schedule_safety_timer(hass, conversation_id)

        if rules_to_apply:
            self._spawn(
                hass,
                self._async_apply_rules(hass, conversation_id, rules_to_apply),
                f"gemini_live volume duck start {conversation_id}",
            )
        return conversation_id

    def end_listening(self, hass: HomeAssistant, conversation_id: str) -> None:
        """Release players configured with phase='listening_only'."""
        phases = self._token_phases.get(conversation_id)
        if not phases:
            return
        to_release = [
            entity_id
            for entity_id, phase in list(phases.items())
            if phase == DUCKING_PHASE_LISTENING_ONLY
            and entity_id in self._token_players.get(conversation_id, ())
        ]
        if not to_release:
            return
        for entity_id in to_release:
            self._release_player(
                hass, conversation_id, entity_id, immediate=False
            )
            phases.pop(entity_id, None)
        if not self._token_players.get(conversation_id):
            self._token_players.pop(conversation_id, None)
            self._token_phases.pop(conversation_id, None)
            self._cancel_safety_timer(conversation_id)

    def hold_for_followup(
        self,
        hass: HomeAssistant,
        conversation_id: str,
        device_id: str | None,
        *,
        ttl: float = FOLLOWUP_GRACE_TTL,
    ) -> None:
        """Keep full_turn players ducked until the next follow-up turn arrives."""
        if not device_id or not self.has_active_players(conversation_id):
            self.finish_turn(hass, conversation_id)
            return
        if existing := self._pending_followup_tokens.pop(device_id, None):
            existing[1].cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.finish_turn(hass, conversation_id)
            return

        def _on_expire() -> None:
            current = self._pending_followup_tokens.get(device_id)
            if current is not None and current[0] == conversation_id:
                self._pending_followup_tokens.pop(device_id, None)
            _LOGGER.debug(
                "Volume ducking follow-up grace expired for %s (device=%s); restoring",
                conversation_id,
                device_id,
            )
            self.finish_turn(hass, conversation_id)

        timer = loop.call_later(ttl, _on_expire)
        self._pending_followup_tokens[device_id] = (conversation_id, timer)
        _LOGGER.debug(
            "Holding volume ducking for follow-up conversation %s (device=%s, ttl=%.1fs)",
            conversation_id,
            device_id,
            ttl,
        )

    def finish_turn(
        self,
        hass: HomeAssistant,
        conversation_id: str,
        *,
        immediate: bool = False,
    ) -> None:
        """Release all ducked players held by a conversation."""
        self._cancel_safety_timer(conversation_id)
        self._clear_pending_followup_for_conv(conversation_id)
        if pb_task := self._playback_tasks.pop(conversation_id, None):
            if pb_task is not asyncio.current_task() and not pb_task.done():
                pb_task.cancel()
        entities = list(self._token_players.pop(conversation_id, set()))
        self._token_phases.pop(conversation_id, None)
        for entity_id in entities:
            self._release_player(
                hass, conversation_id, entity_id, immediate=immediate
            )

    def schedule_release_after_playback(
        self,
        hass: HomeAssistant,
        *,
        conversation_id: str,
        tracker: Any,
        continue_conversation: bool,
        device_id: str | None,
        response_timeout: float,
    ) -> asyncio.Task[Any] | None:
        """Release or hold ducked players once onboard satellite TTS finishes."""
        if not self.has_active_players(conversation_id):
            return None
        if old_task := self._playback_tasks.pop(conversation_id, None):
            if not old_task.done():
                old_task.cancel()

        async def _wait_and_release() -> None:
            current = asyncio.current_task()
            try:
                await asyncio.wait_for(
                    tracker.started_event.wait(),
                    timeout=self.TTS_FETCH_START_TIMEOUT,
                )
                finish_timeout = max(
                    response_timeout * 2, self.TTS_STREAM_FINISH_TIMEOUT
                )
                await asyncio.wait_for(
                    tracker.finished_event.wait(),
                    timeout=finish_timeout,
                )
                elapsed = max(
                    0.0,
                    time.monotonic() - (tracker.started_at or time.monotonic()),
                )
                remaining = max(0.0, tracker.audio_duration_seconds - elapsed)
                if remaining > 0:
                    await asyncio.sleep(remaining)
                if continue_conversation:
                    self.hold_for_followup(hass, conversation_id, device_id)
                else:
                    self.finish_turn(hass, conversation_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug(
                    "Volume ducking playback waiter failed for %s: %s",
                    conversation_id,
                    exc,
                )
                self.finish_turn(hass, conversation_id)
            finally:
                if self._playback_tasks.get(conversation_id) is current:
                    self._playback_tasks.pop(conversation_id, None)

        task = self._spawn(
            hass,
            _wait_and_release(),
            f"gemini_live volume duck playback wait {conversation_id}",
        )
        self._playback_tasks[conversation_id] = task
        return task

    async def async_close_all(self, hass: HomeAssistant | None = None) -> None:
        """Cancel all timers/tasks and immediately restore every ducked player."""
        target_hass = hass or self._hass
        for timer in list(self._token_safety_timers.values()):
            timer.cancel()
        self._token_safety_timers.clear()
        for _conv_id, timer in list(self._pending_followup_tokens.values()):
            timer.cancel()
        self._pending_followup_tokens.clear()

        bg_tasks = list(self._bg_tasks)
        self._bg_tasks.clear()
        pb_tasks = list(self._playback_tasks.values())
        self._playback_tasks.clear()
        restore_tasks = [
            state.restore_task
            for state in self._players.values()
            if state.restore_task is not None and not state.restore_task.done()
        ]
        all_tasks = [*bg_tasks, *pb_tasks, *restore_tasks]
        for task in all_tasks:
            if not task.done():
                task.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)

        players_to_restore = list(self._players.items())
        self._players.clear()
        self._token_players.clear()
        self._token_phases.clear()

        if target_hass is not None and players_to_restore:
            await asyncio.gather(
                *(
                    self._async_restore_player(
                        target_hass, entity_id, state, immediate=True
                    )
                    for entity_id, state in players_to_restore
                ),
                return_exceptions=True,
            )

    async def _async_apply_rules(
        self,
        hass: HomeAssistant,
        conversation_id: str,
        rules: list[VolumeDuckingRule],
    ) -> None:
        await asyncio.gather(
            *(
                self._async_duck_player(hass, conversation_id, rule)
                for rule in rules
            ),
            return_exceptions=True,
        )

    async def _async_duck_player(
        self,
        hass: HomeAssistant,
        conversation_id: str,
        rule: VolumeDuckingRule,
    ) -> None:
        entity_id = rule.media_player_entity_id
        # Another active turn already ducked (or is about to restore) this player.
        if existing := self._players.get(entity_id):
            if existing.restore_task is not None and not existing.restore_task.done():
                existing.restore_task.cancel()
                existing.restore_task = None
            existing.tokens.add(conversation_id)
            self._token_players.setdefault(conversation_id, set()).add(entity_id)
            _LOGGER.debug(
                "Reusing existing duck state for %s (tokens=%d)",
                entity_id,
                len(existing.tokens),
            )
            return

        state_obj = hass.states.get(entity_id)
        if state_obj is None:
            _LOGGER.debug("Skipping ducking for %s: state unavailable", entity_id)
            return
        state_str = str(state_obj.state)
        if not _is_state_eligible(state_str, rule.active_states):
            _LOGGER.debug(
                "Skipping ducking for %s: state=%s not eligible for %s",
                entity_id,
                state_str,
                rule.active_states,
            )
            return

        attrs = getattr(state_obj, "attributes", {}) or {}
        if rule.mode in (DUCKING_MODE_RELATIVE, DUCKING_MODE_ABSOLUTE):
            raw_vol = attrs.get("volume_level")
            if raw_vol is None:
                _LOGGER.debug(
                    "Skipping volume ducking for %s: no volume_level attribute",
                    entity_id,
                )
                return
            current_vol = float(raw_vol)
            if rule.mode == DUCKING_MODE_RELATIVE:
                target_vol = max(
                    current_vol * (rule.volume_level / 100.0),
                    rule.min_volume / 100.0,
                )
            else:
                target_vol = rule.volume_level / 100.0
            target_vol = max(0.0, min(1.0, round(target_vol, 3)))
            if target_vol >= current_vol - 0.005:
                _LOGGER.debug(
                    "Skipping volume ducking for %s: current=%.3f already <= target=%.3f",
                    entity_id,
                    current_vol,
                    target_vol,
                )
                return
            player_state = _DuckedPlayerState(
                entity_id=entity_id,
                mode=rule.mode,
                original_volume=current_vol,
                ducked_volume=target_vol,
                restore_delay=rule.restore_delay,
                fade_duration=rule.fade_duration,
                tokens={conversation_id},
            )
            self._players[entity_id] = player_state
            self._token_players.setdefault(conversation_id, set()).add(entity_id)
            try:
                await self._async_set_volume(
                    hass, entity_id, current_vol, target_vol, rule.fade_duration
                )
                _LOGGER.debug(
                    "Ducked %s (%s): %.3f -> %.3f (fade=%.2fs)",
                    entity_id,
                    rule.mode,
                    current_vol,
                    target_vol,
                    rule.fade_duration,
                )
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Failed to duck volume on %s: %s", entity_id, exc)
                self._remove_failed_duck(entity_id, conversation_id, player_state)

        elif rule.mode == DUCKING_MODE_MUTE:
            if attrs.get("is_volume_muted") is True:
                _LOGGER.debug("Skipping mute ducking for %s: already muted", entity_id)
                return
            player_state = _DuckedPlayerState(
                entity_id=entity_id,
                mode=DUCKING_MODE_MUTE,
                original_muted=bool(attrs.get("is_volume_muted", False)),
                restore_delay=rule.restore_delay,
                fade_duration=rule.fade_duration,
                tokens={conversation_id},
            )
            self._players[entity_id] = player_state
            self._token_players.setdefault(conversation_id, set()).add(entity_id)
            try:
                await hass.services.async_call(
                    "media_player",
                    "volume_mute",
                    {"is_volume_muted": True},
                    target={"entity_id": entity_id},
                    blocking=False,
                )
                _LOGGER.debug("Ducked %s via mute", entity_id)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Failed to mute %s: %s", entity_id, exc)
                self._remove_failed_duck(entity_id, conversation_id, player_state)

        elif rule.mode == DUCKING_MODE_PAUSE:
            if state_str.lower() != "playing":
                _LOGGER.debug(
                    "Skipping pause ducking for %s: state=%s is not playing",
                    entity_id,
                    state_str,
                )
                return
            player_state = _DuckedPlayerState(
                entity_id=entity_id,
                mode=DUCKING_MODE_PAUSE,
                was_paused_by_us=True,
                restore_delay=rule.restore_delay,
                fade_duration=rule.fade_duration,
                tokens={conversation_id},
            )
            self._players[entity_id] = player_state
            self._token_players.setdefault(conversation_id, set()).add(entity_id)
            try:
                await hass.services.async_call(
                    "media_player",
                    "media_pause",
                    {},
                    target={"entity_id": entity_id},
                    blocking=False,
                )
                _LOGGER.debug("Ducked %s via pause", entity_id)
            except Exception as exc:  # noqa: BLE001
                _LOGGER.warning("Failed to pause %s: %s", entity_id, exc)
                self._remove_failed_duck(entity_id, conversation_id, player_state)

    def _remove_failed_duck(
        self, entity_id: str, conversation_id: str, player_state: _DuckedPlayerState
    ) -> None:
        player_state.tokens.discard(conversation_id)
        if held := self._token_players.get(conversation_id):
            held.discard(entity_id)
        if not player_state.tokens and self._players.get(entity_id) is player_state:
            self._players.pop(entity_id, None)

    def _release_player(
        self,
        hass: HomeAssistant,
        conversation_id: str,
        entity_id: str,
        *,
        immediate: bool,
    ) -> None:
        if held := self._token_players.get(conversation_id):
            held.discard(entity_id)
        player_state = self._players.get(entity_id)
        if player_state is None:
            return
        player_state.tokens.discard(conversation_id)
        if player_state.tokens:
            return
        if player_state.restore_task is not None and not player_state.restore_task.done():
            player_state.restore_task.cancel()

        delay = 0.0 if immediate else max(0.0, player_state.restore_delay)

        async def _delayed_restore() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                if player_state.tokens or self._players.get(entity_id) is not player_state:
                    return
                self._players.pop(entity_id, None)
                await self._async_restore_player(
                    hass, entity_id, player_state, immediate=immediate
                )
            except asyncio.CancelledError:
                raise

        player_state.restore_task = self._spawn(
            hass,
            _delayed_restore(),
            f"gemini_live volume restore {entity_id}",
        )

    async def _async_restore_player(
        self,
        hass: HomeAssistant,
        entity_id: str,
        player_state: _DuckedPlayerState,
        *,
        immediate: bool = False,
    ) -> None:
        state_obj = hass.states.get(entity_id)
        if state_obj is None or str(state_obj.state).lower() in (
            "unavailable",
            "unknown",
            "off",
        ):
            _LOGGER.debug(
                "Skipping restore for %s: state=%s",
                entity_id,
                None if state_obj is None else state_obj.state,
            )
            return

        attrs = getattr(state_obj, "attributes", {}) or {}
        try:
            if player_state.mode in (DUCKING_MODE_RELATIVE, DUCKING_MODE_ABSOLUTE):
                if (
                    player_state.original_volume is None
                    or player_state.ducked_volume is None
                ):
                    return
                raw_vol = attrs.get("volume_level")
                if raw_vol is None:
                    return
                current_vol = float(raw_vol)
                if (
                    abs(current_vol - player_state.ducked_volume)
                    > self.VOLUME_CHANGE_TOLERANCE
                ):
                    _LOGGER.debug(
                        "Skipping restore for %s: volume changed externally "
                        "(current=%.3f expected_ducked=%.3f)",
                        entity_id,
                        current_vol,
                        player_state.ducked_volume,
                    )
                    return
                fade = 0.0 if immediate else player_state.fade_duration
                await self._async_set_volume(
                    hass,
                    entity_id,
                    current_vol,
                    player_state.original_volume,
                    fade,
                )
                _LOGGER.debug(
                    "Restored %s volume: %.3f -> %.3f (fade=%.2fs)",
                    entity_id,
                    current_vol,
                    player_state.original_volume,
                    fade,
                )
            elif player_state.mode == DUCKING_MODE_MUTE:
                is_muted = attrs.get("is_volume_muted")
                if is_muted is False:
                    _LOGGER.debug(
                        "Skipping unmute restore for %s: already unmuted externally",
                        entity_id,
                    )
                    return
                await hass.services.async_call(
                    "media_player",
                    "volume_mute",
                    {"is_volume_muted": False},
                    target={"entity_id": entity_id},
                    blocking=False,
                )
                _LOGGER.debug("Restored %s via unmute", entity_id)
            elif player_state.mode == DUCKING_MODE_PAUSE:
                if not player_state.was_paused_by_us:
                    return
                if str(state_obj.state).lower() != "paused":
                    _LOGGER.debug(
                        "Skipping resume restore for %s: state=%s is not paused",
                        entity_id,
                        state_obj.state,
                    )
                    return
                await hass.services.async_call(
                    "media_player",
                    "media_play",
                    {},
                    target={"entity_id": entity_id},
                    blocking=False,
                )
                _LOGGER.debug("Restored %s via media_play", entity_id)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Failed to restore %s: %s", entity_id, exc)

    async def _async_set_volume(
        self,
        hass: HomeAssistant,
        entity_id: str,
        start_vol: float | None,
        target_vol: float,
        fade_duration: float,
    ) -> None:
        if fade_duration <= 0 or start_vol is None:
            await hass.services.async_call(
                "media_player",
                "volume_set",
                {"volume_level": round(target_vol, 3)},
                target={"entity_id": entity_id},
                blocking=False,
            )
            return

        steps = max(2, min(10, round(fade_duration / self.FADE_STEP_INTERVAL)))
        step_delay = fade_duration / steps
        for step in range(1, steps + 1):
            vol = start_vol + (target_vol - start_vol) * (step / steps)
            await hass.services.async_call(
                "media_player",
                "volume_set",
                {"volume_level": round(max(0.0, min(1.0, vol)), 3)},
                target={"entity_id": entity_id},
                blocking=False,
            )
            if step < steps:
                with suppress(asyncio.CancelledError):
                    await asyncio.sleep(step_delay)
                    continue
                raise
