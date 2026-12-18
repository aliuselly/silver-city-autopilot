"""The deterministic combat controller.

It receives HUD snapshots and a monotonic clock, and emits a small event stream.
All decisions are driven by visible state plus bounded retry intervals; there is
no character-name-specific rule. Inputs are non-blocking except short taps, so
F8/F9 polling stays responsive.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .boss_moves import choose_dodge_move, describe_observation
from .hud import PARTY_SLOTS, HudSnapshot
from .win32_input import InputBackend


@dataclass(frozen=True)
class ControllerConfig:
    charge_hold_s: float = 1.35
    charge_gap_s: float = 0.10
    followup_clicks: int = 2
    click_gap_s: float = 0.16
    # Default offense is a stream of short left clicks, not charged holds.
    # Charged-attack filler remains available as an explicit opt-in for
    # experiments (and keeps the synchronized-combat path testable).
    enable_charge_filler: bool = False
    light_attack_gap_s: float = 0.18
    e_tap_gap_s: float = 0.42
    e_retry_s: float = 0.60
    e_hold_every: int = 3
    e_hold_s: float = 0.55
    # Which active partners may use the held variant of E.  Empty = all
    # (legacy).  DPS audit evidence: only Morgane(2) showed a HP-drop gain
    # from held E; Alf(3)/Bentham(4)/Feys(1) held-E windows were below their
    # own tap/baseline rates.  The fast config restricts holds to (2,).
    e_hold_slots: tuple[int, ...] = ()
    # Character-specific consecutive E casts allowed by the tutorial chain
    # (e.g. Detective E -> skill -> skill, Bentham E -> E).  The E icon must
    # still be lit on every cast; once the chain budget is used up (or the
    # active slot changes/expires), the normal attack recovery gate returns.
    e_chain_by_slot: tuple[int, ...] = (1, 1, 1, 1)
    e_chain_window_s: float = 1.60
    # Character-specific output loop for Feys (current line-up slot 1).
    # Generic light-attack + E spam is wrong for her: E enters Shooting,
    # holding LMB converts 120 Languor into 120 Snooze (~6 s), one attack
    # then fires Stress Relief (team shield + 8% ATK for 50 s), and she
    # should be swapped out during that animation.  A second E while
    # Shooting fires her Signature Move and ends the state.
    # NOTE: keyed by slot because the current party is fixed; a future
    # character switch needs a real character-ID recognizer.
    feys_slot: int | None = None
    feys_hold_s: float = 6.3
    feys_stress_gap_s: float = 0.35
    feys_swap_retry_s: float = 0.45
    # E consumes the personal gauge above the active HP bar; ordinary LMB
    # attacks recover it. We cannot read every character's gauge shape, so
    # pace E with our own normal-hit count: after an E, require this many
    # ordinary left clicks (charge attacks do not count) before E is allowed.
    normal_attack_recover_clicks: int = 4
    guard_every_s: float = 8.5
    first_guard_after_s: float = 2.8
    guard_hold_s: float = 0.32
    q_retry_s: float = 1.0
    switch_retry_s: float = 0.85
    # A full reaction/Silverdrip gauge can stay visually full for seconds after
    # a joint switch (and an execution refills it).  Without a latch the bot
    # chain-switched every 0.85 s (fightL: 3 switches in 2.1 s, 5 in 4.8 s),
    # breaking each character's setup.  Switch once per fresh "gauge became
    # ready" edge and keep a minimum dwell between joint switches.
    joint_switch_latch: bool = True
    joint_switch_dwell_s: float = 2.0
    # The latch must never freeze the rotation forever.  If the reaction gauge
    # remains visually lit (fightN: after one switch at 28.9 s the bot stayed on
    # slot 1 for ~100 s because reaction_ready never showed False), release the
    # latch after this many seconds so joint switches resume at a bounded rate.
    joint_switch_latch_max_s: float = 6.5
    # Prefer high-DPS partners first (3=Alf 0.0195, 4=Bentham 0.0125,
    # 2=Morgane 0.0078, 1=Feys 0.0061 from the DPS audit); empty = numeric order.
    joint_switch_priority: tuple[int, ...] = ()
    # With rank-first priority, excluding active+last makes the rotation
    # alternate 3<->4 only (wolfC never used Morgane(2)).  Every Nth joint
    # switch (N>0) falls back to least-switched-first so everyone gets used.
    # 0 disables this (pure rank-first).
    joint_switch_full_rotation_every: int = 0
    # When the fast layer provides the real active portrait slot, confirm a
    # switch took effect before counting it / re-latching; a swallowed tap is
    # retried instead of silently corrupting the rotation state.
    joint_switch_confirm: bool = True
    switch_confirm_s: float = 0.45
    # Optional opening positioning: tap this slot once when the battle HUD is
    # first confirmed (e.g. 2 = Morgane first, matching the faster fightH start).
    opening_slot: int | None = None
    low_hp_retry_s: float = 0.50
    low_hp_grace_frames: int = 2
    # The HUD snapshot is ~5 Hz and is repeated to the fast loop, so frame
    # counts alone accept a single glitched snapshot as "low HP".  fightS had
    # two one-snapshot glitches (hp fill 1.0 -> 0.729 -> 1.0 and 1.0 -> 0.0 ->
    # 1.0 within 0.2 s; full-frame OCR stayed at max HP) that caused bogus
    # partner switches.  Require the low state to persist this long.
    low_hp_hold_s: float = 0.0
    # Suppress low-HP rotation briefly after a switch: the HP bar / HUD
    # snapshot can still show the outgoing partner for a frame, and an exact
    # HP OCR result for the incoming partner needs ~0.5 s.  Prevents instant
    # switch-out loops (live 20:51: 侦探 at 62% was switched in, misread as
    # "low", and rotated out after 0.9 s).
    switch_hp_grace_s: float = 0.0
    # P0 anti-thrash (live 22:50 督察的管制: 117 low-HP switches, many when the
    # whole party was below 50%).  Only rotate when the target is meaningfully
    # healthier; if nobody qualifies, stay and keep attacking.
    low_hp_switch_min_gain: float = 0.15
    low_hp_switch_target_floor: float = 0.45
    low_hp_rescue_below: float = 0.20
    low_hp_rescue_min_gain: float = 0.08
    # Unknown bench HP used only for the low-HP target comparison (was 1.0).
    low_hp_unknown_target_hp: float = 0.50
    # When every eligible partner is already healthy (>=70%), prefer the DPS
    # priority instead of raw max HP.  Live 滚石 run: two low-HP escapes went
    # to Morgane (1.0 HP) while Alf(3)/Bentham(4) sat at ~0.72/0.79, giving
    # the lowest-DPS slot 22 s of uptime and costing the kill.
    low_hp_healthy_floor: float = 0.70
    # Ignore per-slot HP updates right after a switch: the HP bar may still
    # show the outgoing partner for a few frames (live 22:50 .369↔1.0 flips).
    slot_hp_settle_s: float = 0.0
    slot_hp_after_tap_s: float = 0.0
    # Joint switches skip partners whose last known HP is below this, because
    # the low-HP rule throws them straight back out (长刀 02:50: 3 of 12 low-HP
    # switches came 1.1-1.5 s after such a joint switch).  0 disables.
    joint_switch_min_hp: float = 0.0
    confirm_frames: int = 2
    hud_confirm_frames: int = 2
    # Execution prompt is the single biggest free hit and a short timed window.
    # Retry quickly (0.7 s) while it is still visible; the old 1.4 s retry plus
    # the held-prompt gate below could miss the whole window.
    execute_cooldown_s: float = 0.70
    enable_telegraph_defense: bool = True
    # FightS had 16 false top-HUD "cross" triggers (Boss HP-bar projection) —
    # these are now vetoed in telegraph.py (yellow_top_hud_* config).  Keep
    # this switch for A/B: fightT showed that ignoring mid-arena golden
    # crosses was followed by real HP loss, so the fast config keeps the
    # short right-click response ON.  Red dodge is independent.
    enable_yellow_response: bool = True
    red_dodge_retry_s: float = 0.40
    after_red_dodge_gap_s: float = 0.20
    # Our own dodge budget approximates the visible stamina resource: never
    # chain more than 2 Shift responses in a 4 s window. Without this a
    # persistent false red cue drains stamina and then keeps Shift-spamming
    # forever because the exhausted gauge itself stays red.
    dodge_max_per_window: int = 2
    dodge_window_s: float = 4.0
    # A successful yellow parry reframes stamina in the game ("化解...恢复体力"),
    # so refund one dodge charge of our own stamina budget.  Without this a
    # parry followed by a red attack could be blocked by our conservative
    # approximation even though the real stamina pool was refilled.
    parry_stamina_refund: int = 1
    # A yellow cross that stays "visible" for seconds is not an attack wind-up.
    # The 02:50 recording showed the sunset/floor glare behind it (now rejected
    # in telegraph.py); this stays as a backstop.  After yellow_max_episode_s,
    # stop yellow defense until the cue is gone.
    yellow_max_episode_s: float = 1.5
    yellow_golden_suppress_s: float = 1.2
    # A cast ultimate puts the boss into a hittable recovery window; queued
    # yellow follow-up right-clicks must be cleared and yellow defense paused.
    after_q_yellow_suppress_s: float = 1.0
    # If stamina is exhausted when a fresh red cross appears, don't stand still:
    # still hold the chosen WASD direction for dodge_move_s (no Shift) to try to
    # leave the hitbox; only the invulnerability window is lost.
    blocked_red_move: bool = True
    yellow_guard_hold_s: float = 0.55
    yellow_guard_cooldown_s: float = 1.40
    # Public guides describe a timed parry (quick press), not a long hold.
    # Yellow attack crosses now trigger one short right-button tap per episode.
    yellow_parry_hold_s: float = 0.10
    # WolfA forensics: the golden cue precedes the actual delayed hit by
    # 0.4-1.3 s; the 0.10 s tap is over long before the hit lands.  Optional
    # scheduled follow-up parries (delays measured from the fresh yellow
    # cue), e.g. (0.45, 0.80).  Empty disables (legacy behaviour).
    yellow_followup_taps: tuple[float, ...] = ()
    yellow_followup_hold_s: float = 0.10
    # Only arm the dense follow-up window after the yellow cue has persisted
    # this long.  wolfA: hit-related cues were mostly the long ones (n>=6
    # frames ~0.25 s); 12 of 34 episodes were long.  Gating recovers ~half of
    # the follow-up hold time (wolfC spent 178 follow-up taps -> DPS dropped
    # ~15%).  0 = schedule immediately (legacy).
    yellow_followup_min_cue_s: float = 0.0
    # Only a fresh attack-cross episode may trigger defense.  While the same
    # cue persists (e.g. a long boss state), do not renew right-click / Shift;
    # re-arm only after it has been absent for this gap.
    cue_rearm_gap_s: float = 0.30
    enable_blue_response: bool = False
    # 2026-12-17 长刀专家: blue cross is interruptible.  When E is not
    # available, hold LMB for a heavy/charged attack; E (or Q, which pre-empts
    # at the top of the step) is tried first as an instant "stronger attack".
    blue_charge_hold_s: float = 1.0
    # 长刀 battle intro (first ~2.5s) is a cinematic with flashing blue/red
    # VFX and HUD flicker; do not treat it as an interruptible attack.
    blue_min_battle_age_s: float = 0.0
    # Our own ultimate close-up hides the HUD for ~3 s and is full of blue,
    # red and gold flares.  Ignore cues seen while the HUD is hidden for this
    # long after pressing Q.
    own_q_cinematic_s: float = 4.0
    own_q_hud_hide_s: float = 1.2
    # With the HUD still visible only the first moments after Q are suspect; a
    # swallowed Q must not blind the bot to a real blue attack.
    blue_after_q_ignore_s: float = 1.0
    advance_every_s: float = 2.20
    advance_hold_s: float = 0.22
    follow_extra_prompt: bool = True
    # fightQ spent 50 frames following the plain left-tap prompt at a 0.22 s
    # cadence (slower than the 0.14 s light-attack filler) and it owned the
    # frame, starving Q/E.  Default off: let the ordinary light-attack stream
    # deliver the same left click while high-value actions keep priority.
    follow_left_tap_prompt: bool = False
    prompt_click_gap_s: float = 0.22
    rotate_after_prompt_done: bool = True
    prompt_done_hold_s: float = 0.45
    # Dynamic prompt taxonomy: tap vs. hold (HOLD + LMB, gold combo circle with
    # double-down arrow), right-button prompts.  Holds are non-blocking state
    # machine holds (down/up) so an incoming telegraph, focus loss or F9 can
    # release them immediately.
    enable_prompt_actions: bool = True
    prompt_hold_min_s: float = 0.55
    prompt_hold_max_s: float = 1.20
    prompt_hold_retry_gap_s: float = 0.30
    # Public combat guides describe Synchronized Combat: swapping while a
    # Charged Attack is in flight leaves the outgoing partner on the field to
    # finish it while the incoming partner acts. Our reaction-gauge swap used
    # to wait for all holds to end, so it could never use this overlap.
    synchronize_charge_switch: bool = True
    sync_switch_min_hold_s: float = 0.20
    lock_target: bool = True
    lock_initial_delay_s: float = 0.0
    lock_retry_s: float = 1.20
    # The ring marker pulses/gets occluded for hundreds of ms in real fights.
    # A short grace made the controller re-press middle over and over (which
    # toggled the lock off); keep the last confirmed lock much more sticky.
    lock_loss_grace_s: float = 3.00
    # fightS pressed middle 28 times (27 "re-acquires") spending 6.8-7.4 s:
    # the lock marker was only visible 9.8% of the time and re-presses rarely
    # restored it, while middle-click is a toggle (risk of unlocking).
    # With this off, once the marker has been seen the controller trusts the
    # lock and never blind-toggles it again on marker loss (occlusion).
    lock_reacquire: bool = True
    # Multi-enemy: when the objective count shows an enemy defeated, give the
    # game a short moment to auto-target the next enemy (with its lock ring)
    # before forcing a middle-click re-lock.  Forcing instantly could toggle
    # OFF an auto-lock whose marker is temporarily hidden by VFX.
    enemy_down_relock_grace_s: float = 1.2
    lock_advance_s: float = 0.28
    after_execute_gap_s: float = 0.22
    # Do not re-press F on a lingering execute prompt (fightO: 4 F presses for
    # 2 prompt episodes at 3 fps).  Allow up to N presses per episode, then
    # require the prompt to stay dark for execute_rearm_dark_s before re-arming.
    execute_max_presses_per_episode: int = 2
    execute_rearm_dark_s: float = 0.30
    after_q_gap_s: float = 0.20
    # One Q per fresh "ready" edge.  fightM/N/O repeated Q while the button
    # stayed visually lit; re-arm only after the gauge has been dark long
    # enough to prove it was actually spent.
    q_rising_edge_latch: bool = True
    q_rearm_dark_s: float = 0.30
    # The real HUD snapshot refreshes at ~5 Hz while the fast loop repeats it
    # every frame, so ``confirm_frames`` alone cannot filter a one-snapshot
    # VFX flash.  Require the ready signal to stay true this long before Q is
    # considered available (fightR: every cast/cooldown VFX blip lasted
    # <=0.30 s, every genuine ready episode lasted >=8 s).  0 keeps the old
    # frame-count behaviour for callers that feed synthetic per-frame HUDs.
    q_ready_hold_s: float = 0.0
    # P0 2026-12-16 23:07 督察的管制: Q icon windows can last only one HUD
    # snapshot (~0.17s).  0 keeps the old behaviour (uses confirm_frames); the
    # live config sets 1 and a shorter q_ready_hold_s.
    q_confirm_frames: int = 0
    after_switch_gap_s: float = 0.16
    after_e_tap_gap_s: float = 0.12
    hud_occlusion_grace_s: float = 0.90
    hud_lost_grace_s: float = 8.0
    enable_jump: bool = True
    # The old blind "guard/dodge/jump every 8.5 s" beat is off by default now
    # that defense is driven by red/yellow attack telegraphs.
    enable_defense: bool = False
    # Red-flash dodge: hold a WASD direction from the Boss cross centre, then
    # Shift.  The direction is perpendicular/away from the Boss→player line;
    # release the direction after this short displacement window.
    directional_dodge: bool = True
    dodge_move_s: float = 0.26


@dataclass(frozen=True)
class ControllerEvent:
    kind: str
    message: str
    data: dict[str, Any] | None = None


@dataclass
class ControllerStatus:
    enabled: bool = False
    state: str = "OFF"
    detail: str = "待机"
    last_action: str = "—"
    last_action_at: float = 0.0


class CombatController:
    def __init__(
        self,
        backend: InputBackend,
        *,
        config: ControllerConfig | None = None,
        clock=None,
    ) -> None:
        self.backend = backend
        self.config = config or ControllerConfig()
        self._clock = clock
        self.enabled = False
        self.state = "OFF"
        self.detail = "待机"
        self.last_action = "—"
        self.last_action_at = 0.0
        self.has_seen_battle = False
        # Once a countdown timer is seen, this is the timed-dungeon mode: timer
        # disappearance at victory must still stop us even though the left-side
        # objective text can linger for a while.
        self._timer_seen_this_battle = False
        self._hud_missing_since: float | None = None
        self._events: deque[ControllerEvent] = deque()
        self._timer_streak = 0

        self._held_kind: str | None = None
        self._held_release_at = 0.0
        self._next_action_at = 0.0
        self._next_e_at = 0.0
        self._next_defense_at = 0.0
        self._next_cue_defense_at = 0.0
        self._dodge_times: deque[float] = deque()
        self._dodge_budget_blocked = False
        self._next_yellow_guard_at = 0.0
        self._cue_value: str | None = None
        self._cue_handled = False
        self._cue_missing_since: float | None = None
        self._parry_followups: deque[tuple[float, float]] = deque()
        self._yellow_cue_started_at: float | None = None
        self._yellow_followups_armed = False
        self._yellow_seen_s = 0.0
        self._yellow_last_seen_at: float | None = None
        # Last frame where a red attack cross was seen (cue or observation).
        # Used to stop flickering yellow follow-ups from firing during a red
        # dodge (live 20:11: 268.45 黄后补防 only 0.03s after attack_red).
        self._last_red_seen_at = -1e9
        self._slot_hp: dict[int, float] = {}
        self._active_slot_prev: int | None = None
        self._active_slot_since: float = -1e9
        self._prompt_started_at = 0.0
        self._prompt_active_sig = ""
        self._prompt_hold_done_sig = ""
        self._prompt_right_tap_sig = ""
        self._next_prompt_action_at = 0.0
        self._next_advance_at = 0.0
        self._next_prompt_click_at = 0.0
        self._prompt_visible_prev = False
        self._prompt_gone_since: float | None = None
        self._prompt_pending_rotation = False
        self._lock_attempted = False
        self._next_lock_at = 0.0
        self._lock_held = False
        self._lock_missing_since: float | None = None
        self._jump_at: float | None = None
        self._q_retry_at = 0.0
        self._last_q_at = -1e9
        self._last_switch_tap_at = -1e9
        self._q_handled = False
        self._q_dark_since: float | None = None
        self._q_ready_since: float | None = None
        self._switch_retry_at = 0.0
        self._last_joint_switch_at = -1e9
        self._reaction_latched = False
        self._pending_switch_target: int | None = None
        self._pending_switch_from: int | None = None
        self._pending_switch_at = 0.0
        self._opening_done = False
        self._hp_switch_retry_at = 0.0
        self._execute_until = 0.0
        self._execute_presses = 0
        self._execute_dark_since: float | None = None
        self._q_streak = 0
        self._low_hp_since: float | None = None
        self._reaction_streak = 0
        self._low_hp_streak = 0
        self._e_count = 0
        self._e_chain_left = 0
        self._e_chain_slot: int | None = None
        self._e_chain_until = 0.0
        self._normal_clicks_since_e = self.config.normal_attack_recover_clicks
        self._last_switch_target: int | None = None
        self._switch_counts: dict[int, int] = {}
        self._charge_count = 0
        self._clicks_left = 0
        self._dodge_move_key: str | None = None
        self._dodge_move_until = 0.0
        self._last_move_obs: str | None = None
        self._charge_started_at = 0.0
        self._feys_phase = "idle"
        self._feys_hold_until = 0.0
        self._feys_swap_retry_at = 0.0

    # ------------------------------------------------------------------ inputs
    def notify(self, kind: str, message: str) -> None:
        self._events.append(ControllerEvent(kind, message))
        self.last_action = message

    def drain_events(self) -> list[ControllerEvent]:
        items = list(self._events)
        self._events.clear()
        return items

    def _emit(self, kind: str, message: str, *, action: bool = False, data: dict[str, Any] | None = None) -> None:
        self._events.append(ControllerEvent(kind, message, data))
        if action:
            self.last_action = message
            if self._clock is not None:
                self.last_action_at = float(self._clock())

    def toggle(self, now: float, *, source: str = "F8") -> None:
        if self.enabled:
            self._stop(now, "OFF", "F8 手动关闭")
            return
        self.enabled = True
        self.state = "WAITING"
        self.detail = "等待战斗画面"
        self.has_seen_battle = False
        self._timer_seen_this_battle = False
        self._hud_missing_since = None
        self._timer_streak = 0
        self._held_kind = None
        self._jump_at = None
        self._lock_held = False
        self._lock_missing_since = None
        self._release_dodge_move()
        self._last_move_obs = None
        self._emit("toggle_on", f"{source}：自动战斗开启，等待战斗 HUD")

    def emergency_stop(self, now: float) -> None:
        self._stop(now, "EMERGENCY", "F9 急停：已释放全部按键/鼠标")
        self._emit("emergency_stop", "F9：急停")

    def _stop(self, now: float, state: str, detail: str) -> None:
        self.enabled = False
        self.state = state
        self.detail = detail
        self._hud_missing_since = None
        self._held_kind = None
        self._jump_at = None
        self._release_dodge_move()
        self.backend.release_all()
        self._emit("stop", detail)

    def _release_dodge_move(self) -> None:
        if self._dodge_move_key is not None:
            try:
                self.backend.key_up(self._dodge_move_key)
            except Exception:
                pass
        self._dodge_move_key = None
        self._dodge_move_until = 0.0

    def _maintain_dodge_move(self, now: float) -> None:
        if self._dodge_move_key is not None and now >= self._dodge_move_until:
            self._release_dodge_move()

    def _in_own_ultimate(self, now: float) -> bool:
        """True while our own Q close-up may be on screen.

        长刀 02:50 recording: every HUD_GAP followed our own Q, and 12 of the
        13 "blue interrupts" were pressed inside those close-ups (Morgane,
        Bentham and Detective ultimates contain a blue/white star flare).
        """
        if now - self._last_q_at >= self.config.own_q_cinematic_s:
            return False
        # The close-up hides the HUD almost at once (0.3-0.6 s measured).  A
        # HUD loss that starts later is ordinary VFX after a swallowed Q.
        hidden_since = self._hud_missing_since if self._hud_missing_since is not None else now
        return hidden_since - self._last_q_at < self.config.own_q_hud_hide_s

    def _gap_red_yellow_response(self, now: float, snapshot: HudSnapshot) -> bool:
        """Defend against red/yellow attacks while the HUD is briefly hidden.

        长刀 02:39 run: 4 attack_red + 2 attack_yellow snapshots happened in
        HUD_OCCLUDED with no action at all (e.g. 54.0, 213.8, 238.8, 239.7s),
        then the hits landed.  The telegraph is independent of the HUD bars,
        so a confirmed red/yellow cue must still be answered.  In HUD_GAP
        (cutscene) only immediate red is handled; yellow waits for the resume.
        """
        cfg = self.config
        if self._in_own_ultimate(now):
            return False
        cue = snapshot.attack_cue
        if cue == "red":
            if now - float(getattr(self, "_gap_red_last_at", -1e9)) < 0.32:
                return False
            if not self._dodge_budget_available(now):
                return False
            self._gap_red_last_at = now
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            self._jump_at = None
            info = choose_dodge_move((snapshot.telegraph_detail or {}).get("center"))
            if cfg.directional_dodge:
                self._release_dodge_move()
                try:
                    self.backend.key_down(info["key"])
                except Exception:
                    info = {"key": "", "label": "后撤"}
                if info.get("key"):
                    self._dodge_move_key = info["key"]
                    self._dodge_move_until = now + max(0.05, float(cfg.dodge_move_s))
                self._tap("shift", now)
                msg = (
                    f"红闪(HUD盲区) → {info['key']}+Shift {info['label']}闪避"
                    if info.get("key")
                    else "红闪(HUD盲区) → Shift 闪避"
                )
            else:
                self._tap("shift", now)
                msg = "红闪(HUD盲区) → Shift 闪避"
            self._dodge_times.append(now)
            self._next_action_at = max(self._next_action_at, now + cfg.after_red_dodge_gap_s)
            self._emit("action", msg, action=True)
            return True
        if cue == "yellow" and getattr(self, "state", None) != "HUD_GAP":
            if now - float(getattr(self, "_gap_yellow_last_at", -1e9)) < 0.55:
                return False
            if now < float(getattr(self, "_yellow_golden_until", -1e9)):
                return False
            self._gap_yellow_last_at = now
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            self._jump_at = None
            parry_s = max(0.05, cfg.yellow_parry_hold_s)
            self._begin_hold(now, "parry", parry_s)
            self._next_action_at = now + parry_s + 0.05
            self._emit("action", "黄闪(HUD盲区) → 右键短时化解", action=True)
            return True
        return False

    # ------------------------------------------------------------- main step
    def step(self, now: float, snapshot: HudSnapshot, foreground_ok: bool) -> None:
        if not self.enabled:
            return
        if not foreground_ok:
            self._stop(now, "FOCUS_LOST", "游戏失去前台焦点，已释放输入")
            self._emit("focus_lost", "游戏失去前台焦点，自动停手")
            return

        self._maintain_dodge_move(now)

        if snapshot.timer_visible:
            self._timer_seen_this_battle = True
        battle_now = snapshot.timer_visible if self._timer_seen_this_battle else snapshot.street_visible
        if battle_now:
            self._timer_streak += 1
        else:
            self._timer_streak = 0
        raw_visible = self._timer_streak >= self.config.hud_confirm_frames
        if not raw_visible:
            if not self.has_seen_battle:
                self.state = "WAITING"
                self.detail = "等待战斗画面"
                return
            self._gap_red_yellow_response(now, snapshot)
            if self._hud_missing_since is None:
                self._hud_missing_since = now
                self.state = "HUD_OCCLUDED"
                self.detail = "HUD 短暂遮挡，暂停新动作"
            missing_for = now - self._hud_missing_since
            # Short VFX occlusions (observed 0.2-0.8 s) must not abort a
            # charged hold. Once missing persists, release all held input and
            # enter the explicit HUD_GAP state. New actions stay blocked the
            # whole time.
            if missing_for >= self.config.hud_occlusion_grace_s:
                if self._held_kind is not None or self._jump_at is not None:
                    self._release_hold(now, interrupted=True)
                    self._jump_at = None
                if self.state != "HUD_GAP":
                    self.state = "HUD_GAP"
                    self.detail = "战斗 HUD 暂不可见（过场/暂停），输入已停止"
                    self._emit("hud_gap", "战斗 HUD 暂不可见，暂停输入")
            if missing_for >= self.config.hud_lost_grace_s:
                self._stop(now, "ENDED", "战斗 HUD 持续消失，已自动停手")
                self._emit("battle_end", "自动停手：战斗 HUD 持续消失")
            return

        if not self.has_seen_battle:
            self.has_seen_battle = True
            self._reset_combat(now)
            self.state = "ACTIVE"
            self.detail = "自动战斗中"
            self._emit("battle_start", "检测到战斗 HUD，开始自动战斗")
        elif self.state in ("HUD_OCCLUDED", "HUD_GAP"):
            was_gap = self.state == "HUD_GAP"
            self._hud_missing_since = None
            self.state = "ACTIVE"
            self.detail = "自动战斗中"
            if was_gap:
                self._emit("battle_resume", "战斗 HUD 返回，继续自动战斗")

        self._combat_step(now, snapshot)

    def _reset_combat(self, now: float) -> None:
        self._combat_started_at = now
        self._last_q_at = -1e9
        self._last_switch_tap_at = -1e9
        self._gap_red_last_at = -1e9
        self._gap_yellow_last_at = -1e9
        self._yellow_golden_until = -1e9
        self._hud_missing_since = None
        self._held_kind = None
        self._jump_at = None
        self._next_action_at = now + 0.05
        self._next_e_at = now + 0.15
        self._next_defense_at = now + self.config.first_guard_after_s
        self._next_cue_defense_at = 0.0
        self._dodge_times.clear()
        self._dodge_budget_blocked = False
        self._next_yellow_guard_at = 0.0
        self._cue_value = None
        self._cue_handled = False
        self._cue_missing_since = None
        self._parry_followups.clear()
        self._yellow_cue_started_at = None
        self._yellow_followups_armed = False
        self._yellow_seen_s = 0.0
        self._yellow_last_seen_at = None
        self._last_red_seen_at = -1e9
        self._slot_hp.clear()
        self._active_slot_prev = None
        self._active_slot_since = -1e9
        self._prompt_started_at = 0.0
        self._prompt_active_sig = ""
        self._prompt_hold_done_sig = ""
        self._prompt_right_tap_sig = ""
        self._next_prompt_action_at = 0.0
        self._next_advance_at = now + self.config.advance_every_s
        self._next_prompt_click_at = 0.0
        self._prompt_visible_prev = False
        self._prompt_gone_since = None
        self._prompt_pending_rotation = False
        self._lock_attempted = False
        self._next_lock_at = now + self.config.lock_initial_delay_s
        self._lock_held = False
        self._lock_missing_since = None
        self._q_retry_at = 0.0
        self._q_handled = False
        self._q_dark_since = None
        self._q_ready_since = None
        self._switch_retry_at = 0.0
        self._last_joint_switch_at = -1e9
        self._reaction_latched = False
        self._pending_switch_target = None
        self._pending_switch_from = None
        self._pending_switch_at = 0.0
        self._opening_done = False
        self._hp_switch_retry_at = 0.0
        self._execute_until = 0.0
        self._execute_presses = 0
        self._execute_dark_since = None
        self._q_streak = 0
        self._low_hp_since = None
        self._reaction_streak = 0
        self._low_hp_streak = 0
        self._e_count = 0
        self._e_chain_left = 0
        self._e_chain_slot = None
        self._e_chain_until = 0.0
        self._normal_clicks_since_e = self.config.normal_attack_recover_clicks
        self._last_switch_target = None
        self._switch_counts = {}
        self._charge_count = 0
        self._clicks_left = 0
        self._charge_started_at = 0.0
        self._feys_phase = "idle"
        self._feys_hold_until = 0.0
        self._feys_swap_retry_at = 0.0
        self._release_dodge_move()
        self._last_move_obs = None

    # ------------------------------------------------------------- primitives
    def _begin_hold(self, now: float, kind: str, duration: float) -> None:
        if kind == "charge":
            self.backend.mouse_down("left")
        elif kind == "guard":
            self.backend.mouse_down("right")
        elif kind == "parry":
            # Short timed 化解. No W movement: a parry is a timing input, not a
            # channel to hold while walking forward.
            self.backend.mouse_down("right")
        elif kind in ("prompt_lhold", "feys_hold"):
            self.backend.mouse_down("left")
        elif kind == "prompt_rhold":
            self.backend.mouse_down("right")
        elif kind == "reactive_guard":
            # Keep closing on the locked target while holding 化解 instead of
            # standing far away forever against a persistent yellow wind-up.
            self.backend.mouse_down("right")
            self.backend.key_down("w")
        elif kind == "advance":
            self.backend.key_down("w")
        elif kind == "e_hold":
            self.backend.key_down("e")
        else:
            raise ValueError(kind)
        self._held_kind = kind
        self._held_release_at = now + duration
        if kind == "charge":
            self._charge_started_at = now

    def _release_hold(self, now: float, *, interrupted: bool = False) -> None:
        kind = self._held_kind
        if kind is None:
            return
        if kind == "charge":
            self.backend.mouse_up("left")
            if not interrupted:
                self._clicks_left = self.config.followup_clicks
                self._next_action_at = max(self._next_action_at, now + self.config.charge_gap_s)
                # Public guides: charged attacks also fill the personal
                # resource. Count one recovery step instead of ignoring charge.
                self._normal_clicks_since_e = min(
                    self.config.normal_attack_recover_clicks, self._normal_clicks_since_e + 1
                )
        elif kind == "parry":
            self.backend.mouse_up("right")
            if not interrupted:
                self._next_action_at = max(self._next_action_at, now + 0.05)
        elif kind in ("prompt_lhold", "feys_hold"):
            self.backend.mouse_up("left")
            if not interrupted and kind == "prompt_lhold":
                # A completed held attack/charge is a normal resource-recovery
                # action too; count one step (conservative vs four light taps).
                self._normal_clicks_since_e = min(
                    self.config.normal_attack_recover_clicks, self._normal_clicks_since_e + 1
                )
                self._prompt_pending_rotation = True
                # The max-hold reservation was only to prevent other actions
                # while holding; once released early because the prompt
                # cleared, do not keep the old +1.2s reservation.
                self._next_action_at = min(self._next_action_at, now + 0.06) if self._next_action_at else now + 0.06
        elif kind == "prompt_rhold":
            self.backend.mouse_up("right")
            if not interrupted:
                self._next_action_at = min(self._next_action_at, now + 0.06) if self._next_action_at else now + 0.06
        elif kind in ("guard", "reactive_guard"):
            self.backend.mouse_up("right")
            if kind == "reactive_guard":
                self.backend.key_up("w")
            if not interrupted:
                self._next_action_at = max(self._next_action_at, now + 0.06)
        elif kind == "advance":
            self.backend.key_up("w")
            if not interrupted:
                self._next_action_at = max(self._next_action_at, now + 0.04)
        elif kind == "e_hold":
            self.backend.key_up("e")
            if not interrupted:
                self._next_e_at = now + self.config.e_retry_s
                self._next_action_at = max(self._next_action_at, now + 0.12)
        self._held_kind = None

    def _tap(self, key: str, now: float) -> None:
        self.backend.tap(key, hold=0.055)
        if key == "q":
            self._last_q_at = now
        elif key in ("1", "2", "3", "4"):
            self._last_switch_tap_at = now
        self._next_action_at = max(self._next_action_at, now + 0.065)

    def _alive_slots(self, snapshot: HudSnapshot) -> list[int]:
        return list(snapshot.alive_slots())

    def _choose_joint_target(self, snapshot: HudSnapshot) -> int | None:
        """Next partner for a joint switch, skipping known low-HP ones.

        Returns None (stay) when every bench partner is low but the active one
        is fine.  If the active one is low too, nobody is worth protecting and
        the normal rotation applies.
        """
        floor = self.config.joint_switch_min_hp
        active = snapshot.active_slot
        if floor <= 0 or active is None:
            return self._choose_next_alive(snapshot)
        unknown = self.config.low_hp_unknown_target_hp
        fit = [
            s
            for s in self._alive_slots(snapshot)
            if s != active and self._slot_hp.get(s, unknown) >= floor
        ]
        if fit:
            return self._choose_next_alive(snapshot, only=fit)
        if self._slot_hp.get(active, 1.0) >= floor:
            return None
        return self._choose_next_alive(snapshot)

    def _choose_next_alive(
        self, snapshot: HudSnapshot, *, only: list[int] | None = None
    ) -> int | None:
        alive = self._alive_slots(snapshot) if only is None else list(only)
        if not alive:
            return None
        # Rotate by least-used, with numeric-slot tie break. The old order was
        # the UI's clockwise order (1,4,3,2), so with only two or three swaps a
        # battle often never reached partner 2; that looked like a bias against
        # slot 2. Numeric tie-break gives 1→2→3→4 on an all-alive party and
        # still skips the immediate last target.
        active = snapshot.active_slot
        excluded: set[int] = set()
        if active is not None:
            excluded.add(active)
        if self._last_switch_target is not None:
            excluded.add(self._last_switch_target)
        candidates = [s for s in alive if s not in excluded]
        if not candidates:
            candidates = [s for s in alive if s != active] or alive
        priority = self.config.joint_switch_priority
        if priority:
            rank = {slot: idx for idx, slot in enumerate(priority)}
            # Prefer the measured high-DPS partners first (Alf 3 > Bentham 4
            # > Morgane 2 > Feys 1); switch counts only break ties.  The old
            # count-first key forced a full 4-way rotation: fightU spent
            # 13.3 s on Feys(1) + 10.9 s on Morgane(2) at ~0.002-0.005 HP/s
            # while Alf(3) (.020/s) sat on the bench, costing ~10-15 s.
            every = self.config.joint_switch_full_rotation_every
            total = sum(self._switch_counts.values())
            if every > 0 and total > 0 and (total % every) == (every - 1):
                # Periodic team-wide rotation: use the least-switched living
                # partner (priority only as tie-break) so Morgane's Q/buffs
                # and Feys' support are not starved by the 3<->4 loop.
                return min(
                    candidates,
                    key=lambda s: (self._switch_counts.get(s, 0), rank.get(s, 99), s),
                )
            return min(
                candidates,
                key=lambda s: (rank.get(s, 99), self._switch_counts.get(s, 0), s),
            )
        return min(candidates, key=lambda s: (self._switch_counts.get(s, 0), s))

    def _attack_window_busy(self, now: float) -> bool:
        """True while a cue/parry/dodge window is active or just resolved.

        长刀 02:17 run: three joint switches (168.1, 240.4, 278.2) landed
        right before large hits (-54%, -21%, -27% HP).  A switch tap/vulnerable
        swap while the boss is attacking loses far more than the few tenths of
        a second gained by forcing 奇袭 immediately.  Wait for the cue window
        (and its parry chain / dodge follow-through) to clear.
        """
        if self._cue_value is not None:
            return True
        if self._parry_followups:
            return True
        if (
            self._yellow_cue_started_at is not None
            and now - self._yellow_cue_started_at < 1.35
        ):
            return True
        if self._dodge_times and now - self._dodge_times[-1] < 0.75:
            return True
        return False

    def _commit_switch_target(self, slot: int) -> None:
        self._switch_counts[slot] = self._switch_counts.get(slot, 0) + 1
        self._last_switch_target = slot

    def _choose_low_hp_target(self, snapshot: HudSnapshot) -> int | None:
        """Pick a living teammate only when it is meaningfully healthier.

        P0 anti-thrash (live 2026-12-16 22:50 督察的管制·一阶): with the whole
        party at 16-50% HP, the old "highest last-known HP" rule rotated the
        active slot almost every second (117 low-HP switches; →侦探 62 times),
        wasting attack windows and contributing to two exhausted partners.

        Rules:
        * normal rotation: target HP >= `low_hp_switch_target_floor` (0.45)
          AND >= current HP + 0.15;
        * rescue rotation: if current HP < 0.20, a target that is at least
          0.08 healthier still qualifies even below 0.45;
        * otherwise return None (caller should stay and keep attacking).
        * Unknown bench HP is 0.50 (not 1.0); alive slots only.
        """
        alive = self._alive_slots(snapshot)
        active = snapshot.active_slot
        candidates = [s for s in alive if s != active] or list(alive)
        if not candidates:
            return None
        cfg = self.config
        raw_current = self._slot_hp.get(active) if active is not None else None
        if raw_current is None:
            raw_current = float(snapshot.metrics.hp_fill_left_fraction)
        current_hp = max(0.0, min(1.0, float(raw_current)))
        priority = self.config.joint_switch_priority
        rank = {slot: idx for idx, slot in enumerate(priority)}
        hp_of = {
            s: float(self._slot_hp.get(s, cfg.low_hp_unknown_target_hp))
            for s in candidates
        }
        eligible: list[int] = []
        for s in candidates:
            target_hp = hp_of[s]
            normal = (
                target_hp >= cfg.low_hp_switch_target_floor
                and target_hp >= current_hp + cfg.low_hp_switch_min_gain
            )
            rescue = (
                current_hp < cfg.low_hp_rescue_below
                and target_hp >= current_hp + cfg.low_hp_rescue_min_gain
            )
            if normal or rescue:
                eligible.append(s)
        if not eligible:
            return None
        healthy = [s for s in eligible if hp_of[s] >= cfg.low_hp_healthy_floor]
        if healthy:
            # All of these are safe (>=70%): spend the escape on the highest
            # DPS priority rather than blindly on the fullest bar.
            return min(
                healthy,
                key=lambda s: (rank.get(s, 99), -hp_of[s], s),
            )
        return max(
            eligible,
            key=lambda s: (
                hp_of[s],
                -rank.get(s, 99),
                -s,
            ),
        )

    def _pick_next_alive(self, snapshot: HudSnapshot) -> int | None:
        slot = self._choose_next_alive(snapshot)
        if slot is not None:
            self._commit_switch_target(slot)
        return slot

    def _update_active_switch(self, now: float, snapshot: HudSnapshot) -> None:
        """Confirm/deny a pending joint switch using the real active portrait ring."""
        actual = snapshot.active_slot
        if actual is None or self._pending_switch_target is None:
            return
        cfg = self.config
        target = self._pending_switch_target
        if actual == target and self._pending_switch_from != target:
            self._pending_switch_target = None
            self._pending_switch_from = None
            self._commit_switch_target(target)
            self._last_joint_switch_at = now
            self._switch_retry_at = now + cfg.switch_retry_s
            self._reaction_latched = True
            self._emit("event", f"切人确认：active={actual}（{target}号位）", data={"target": target})
        elif now - self._pending_switch_at >= cfg.switch_confirm_s:
            self._pending_switch_target = None
            self._pending_switch_from = None
            self._reaction_latched = False
            self._switch_retry_at = now + cfg.switch_retry_s
            # Do not let the dwell timer block the retry after a swallowed tap.
            self._last_joint_switch_at = now - cfg.joint_switch_dwell_s
            self._emit("event", f"切人未生效：active={actual}（目标{target}）→ 稍后重试", data={"target": target, "active": actual})

    def _urgent(self, now: float, snapshot: HudSnapshot, q_ready: bool, low_hp: bool) -> bool:
        if (
            snapshot.execute_prompt
            and now >= self._execute_until
            and self._execute_presses < self.config.execute_max_presses_per_episode
        ):
            return True
        if low_hp and self._low_hp_streak >= self.config.low_hp_grace_frames:
            return True
        if q_ready and now >= self._q_retry_at:
            return True
        # A ready shared entry gauge no longer cancels a charge up-front:
        # the synchronized-combat branch below switches *during* the hold
        # so the outgoing partner can finish the charged attack.
        return False

    # ---------------------------------------------------------- combat policy
    def _update_lock_state(self, now: float, snapshot: HudSnapshot) -> bool:
        """Use the visible ring marker to track lock-on with a short grace."""
        if snapshot.locked:
            self._lock_held = True
            self._lock_missing_since = None
            return True
        if self._lock_held:
            if self._lock_missing_since is None:
                self._lock_missing_since = now
            if now - self._lock_missing_since < self.config.lock_loss_grace_s:
                return True
            if not self.config.lock_reacquire:
                # Trust the initial lock; a missing marker is treated as VFX
                # occlusion rather than a reason to toggle middle again.
                return True
            self._lock_held = False
            self._lock_missing_since = None
        return False

    def _try_acquire_lock(self, now: float, lock_active: bool) -> bool:
        """Press middle only when the marker says we are NOT locked.

        Middle-click is a lock toggle. Blindly re-pressing it while locked
        (the previous rotation heuristic) can leave us unlocked and make the
        camera ignore nearby enemies.
        """
        cfg = self.config
        if not cfg.lock_target or lock_active:
            return False
        if self._held_kind not in (None, "reactive_guard"):
            return False
        if now < self._next_lock_at:
            return False
        already_tried = self._lock_attempted
        self._lock_attempted = True
        self.backend.click(button="middle", hold=0.055)
        self._next_lock_at = now + cfg.lock_retry_s
        self._next_action_at = max(self._next_action_at, now + 0.10)
        message = "鼠标中键补锁目标" if already_tried else "鼠标中键锁定目标"
        if self._held_kind is None and cfg.lock_advance_s > 0:
            self._begin_hold(now, "advance", cfg.lock_advance_s)
            self._next_advance_at = now + cfg.advance_every_s
            message += " → 前进接近"
        self._emit("action", message, action=True)
        return True

    def note_enemy_defeated(
        self,
        now: float,
        *,
        defeated: int | None = None,
        total: int | None = None,
    ) -> None:
        """Called when objective OCR reports progress (multi-enemy fights).

        The top HP bar only follows the locked enemy, so after a kill the next
        target must be re-acquired.  Wait a short grace for the game's own
        auto-target/lock ring; only then fall back to a middle-click re-lock.
        """
        cfg = self.config
        relock_at = now + max(0.0, float(cfg.enemy_down_relock_grace_s))
        self._next_lock_at = min(self._next_lock_at, relock_at)
        if self._lock_held:
            grace = max(0.0, float(cfg.lock_loss_grace_s) - float(cfg.enemy_down_relock_grace_s))
            self._lock_missing_since = now - grace
        count = ""
        if defeated is not None and total is not None:
            count = f" {int(defeated)}/{int(total)}"
        self._emit("event", f"击败计数更新{count} → 等待自动切目标 / 必要时补锁")

    def _dodge_budget_available(self, now: float) -> bool:
        window = self.config.dodge_window_s
        while self._dodge_times and now - self._dodge_times[0] >= window:
            self._dodge_times.popleft()
        return len(self._dodge_times) < self.config.dodge_max_per_window

    def _track_cue(self, now: float, cue: str | None) -> str | None:
        """Return the cue only for a fresh episode (rising edge + re-arm gap).

        A genuinely long attack warning or a boss state that remains lit across
        many frames must not cause infinite Shift/right-click repeats.  One
        response is committed per cue episode; the same cue becomes eligible
        again only after disappearing for ``cue_rearm_gap_s``.
        """

        if cue is None:
            if self._cue_value is None:
                return None
            if self._cue_missing_since is None:
                self._cue_missing_since = now
            if now - self._cue_missing_since >= self.config.cue_rearm_gap_s:
                self._cue_value = None
                self._cue_handled = False
                self._cue_missing_since = None
            return None
        if cue != self._cue_value:
            self._cue_value = cue
            self._cue_handled = False
            self._cue_missing_since = None
            return cue
        self._cue_missing_since = None
        return None if self._cue_handled else cue

    def _maintain_prompt_hold(self, now: float, snapshot: HudSnapshot) -> None:
        kind = self._held_kind
        still = snapshot.prompt_left_hold if kind == "prompt_lhold" else snapshot.prompt_right_hold
        elapsed = now - self._prompt_started_at
        release = (not still and elapsed >= self.config.prompt_hold_min_s) or elapsed >= self.config.prompt_hold_max_s
        if not release:
            return
        was_still = still
        self._release_hold(now, interrupted=False)
        self._prompt_hold_done_sig = self._prompt_active_sig
        self._next_prompt_action_at = now + (
            self.config.prompt_hold_retry_gap_s if was_still else 0.08
        )
        if was_still:
            self._emit("event", "长按操作提示达到保持上限，松开后重新观察")

    def _handle_prompts(self, now: float, snapshot: HudSnapshot) -> bool:
        """Follow the currently highlighted in-combat prompt (non-blocking).

        Returns True when prompt handling owns this frame (including cooldown
        frames while a prompt stays visible), so normal filler/advance/E/Q do
        not interfere with the combo step.
        """

        cfg = self.config
        if not cfg.enable_prompt_actions:
            return False
        # A bare right-button badge match is not enough evidence: replaying
        # fightM showed 22 spurious "右键短按" + 2 "长按右键" prompts from
        # cluster-ROI VFX matches with highlighted_combo=False (no gold combo
        # circle / arrow).  A real composite prompt has the highlighted combo
        # arrow; require it for right-button prompts so the bot stops doing
        # random defensive right-clicks before attacks.
        right_prompt_ok = bool(snapshot.highlighted_combo)
        active = bool(
            snapshot.prompt_left_hold
            or (snapshot.prompt_left_tap and cfg.follow_left_tap_prompt)
            or (snapshot.prompt_right_hold and right_prompt_ok)
            or (snapshot.prompt_right_tap and right_prompt_ok)
        )
        if not active:
            return False
        sig = snapshot.prompt_signature

        # 1) Right-button tap has priority; in the composite loop1 state the
        # shield/right prompt and the gold left-hold combo are both visible.
        if snapshot.prompt_right_tap and right_prompt_ok:
            if sig != self._prompt_right_tap_sig and now >= self._next_prompt_action_at:
                if self._held_kind is not None:
                    self._release_hold(now, interrupted=True)
                self.backend.click(button="right", hold=0.08)
                self._prompt_right_tap_sig = sig
                self._next_prompt_action_at = now + cfg.prompt_click_gap_s
                self._next_action_at = max(self._next_action_at, now + 0.08)
                self._emit("action", "跟随操作提示 → 右键短按", action=True)
                return True
            # This right-tap signature was already consumed.  Do not block a
            # timed hold's expiry (fightL: parry stayed held 4.19 s; fightM
            # 2.85 s; fightH 3.84 s) — let the outer timed-hold release run.
            if self._held_kind is not None and now >= self._held_release_at:
                return False
            if not snapshot.prompt_left_hold:
                # Consumed right-tap that lingers on screen must not own the
                # frame forever: fightH lost 4.42 s this way.  Fall through
                # to normal offense.
                return False

        # 2) Right-button hold (no validated screenshot yet; fail-closed support).
        if snapshot.prompt_right_hold and right_prompt_ok:
            if self._held_kind is None:
                self._begin_hold(now, "prompt_rhold", cfg.prompt_hold_max_s)
                self._prompt_started_at = now
                self._prompt_active_sig = sig
                self._next_action_at = now + cfg.prompt_hold_max_s + 0.05
                self._emit("action", "跟随操作提示 → 长按右键", action=True)
            elif self._held_kind != "prompt_rhold":
                self._release_hold(now, interrupted=True)
                self._begin_hold(now, "prompt_rhold", cfg.prompt_hold_max_s)
                self._prompt_started_at = now
                self._prompt_active_sig = sig
                self._emit("action", "跟随操作提示 → 长按右键", action=True)
            return True

        # 3) HOLD + LMB / gold combo circle with double-down arrow → hold LMB.
        if snapshot.prompt_left_hold:
            # One hold per prompt episode.  The old time gate re-engaged the
            # same signature 0.30 s after release (fightN: 30 episodes -> 59
            # holds, up to 5 per prompt; N spent 46% of wall-clock in holds).
            # Only a genuinely dark gap clears _prompt_hold_done_sig below.
            if self._prompt_hold_done_sig == sig:
                # Done holding this prompt episode.  It may stay lit for a
                # long time (fightT: 阿芙's HOLD prompt stayed visible 10.8 s
                # after the max hold and this branch returned True every
                # frame, freezing ALL output — light attacks, E, Q, advance,
                # switches — while the Boss was idle).  Release ownership of
                # the frame; the signature latch above still prevents a
                # second hold until the prompt has gone dark.
                return False
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            self._begin_hold(now, "prompt_lhold", cfg.prompt_hold_max_s)
            self._prompt_started_at = now
            self._prompt_active_sig = sig
            self._prompt_pending_rotation = True
            self._next_action_at = now + cfg.prompt_hold_max_s + 0.05
            self._emit("action", "跟随操作提示 → 长按左键", action=True)
            return True

        # 4) Plain LMB tap prompt.
        if snapshot.prompt_left_tap and cfg.follow_left_tap_prompt:
            if now >= self._next_prompt_action_at:
                if self._held_kind is not None:
                    self._release_hold(now, interrupted=True)
                self.backend.click(button="left", hold=0.055)
                self._normal_clicks_since_e = min(
                    cfg.normal_attack_recover_clicks, self._normal_clicks_since_e + 1
                )
                self._prompt_pending_rotation = True
                self._next_prompt_action_at = now + cfg.prompt_click_gap_s
                self._next_action_at = now + cfg.prompt_click_gap_s
                self._emit("action", "跟随操作提示 → 左键短按", action=True)
            return True
        return False

    def _arm_yellow_followups(self, origin: float, *, now: float | None = None) -> None:
        """Queue follow-up parry taps at origin + configured delays.

        When armed lazily (after the cue has persisted a minimum time), taps
        whose due time already passed are skipped; only future ones remain.
        """
        cfg = self.config
        self._yellow_followups_armed = True
        base = origin if now is None else now
        items = []
        for delay in cfg.yellow_followup_taps:
            d = float(delay)
            if d <= 0:
                continue
            due = origin + d
            if due > base - 0.02:
                items.append((due, max(0.05, float(cfg.yellow_followup_hold_s))))
        if items:
            self._parry_followups.extend(sorted(items))

    def _e_chain_continues(self, now: float, snapshot: HudSnapshot) -> bool:
        return (
            self._e_chain_left > 0
            and self._e_chain_slot in (1, 2, 3, 4)
            and snapshot.active_slot == self._e_chain_slot
            and now <= self._e_chain_until
        )

    def _note_e_cast(self, now: float, snapshot: HudSnapshot) -> None:
        """Consume one consecutive-E budget after a real E input is sent."""

        cfg = self.config
        continuing = self._e_chain_continues(now, snapshot)
        if continuing:
            self._e_chain_left = max(0, self._e_chain_left - 1)
        else:
            slot = snapshot.active_slot
            max_chain = 1
            if slot in (1, 2, 3, 4) and len(cfg.e_chain_by_slot) >= slot:
                max_chain = max(1, int(cfg.e_chain_by_slot[slot - 1]))
            self._e_chain_slot = slot if slot in (1, 2, 3, 4) else None
            self._e_chain_left = max(0, max_chain - 1)
        self._e_chain_until = now + max(0.05, float(cfg.e_chain_window_s))

    def _combat_step(self, now: float, snapshot: HudSnapshot) -> None:
        cfg = self.config
        self._maintain_dodge_move(now)
        if self._e_chain_left > 0 and (
            now > self._e_chain_until
            or (
                snapshot.active_slot in (1, 2, 3, 4)
                and self._e_chain_slot in (1, 2, 3, 4)
                and snapshot.active_slot != self._e_chain_slot
            )
        ):
            self._e_chain_left = 0
        self._update_active_switch(now, snapshot)
        # Realtime Boss move breakdown: emit once per observation episode.
        obs = snapshot.telegraph_observation
        if obs != self._last_move_obs:
            self._last_move_obs = obs
            if obs and obs != "none":
                info = describe_observation(
                    obs,
                    center=(snapshot.telegraph_detail or {}).get("center"),
                    confidence=snapshot.telegraph_confidence,
                    cue=snapshot.attack_cue,
                )
                self._emit("boss_move", f"Boss 招数：{info.get('name', obs)} → {info.get('short_action', '')}", data=info)
        if snapshot.q_ready:
            self._q_streak += 1
        else:
            self._q_streak = 0
        if snapshot.reaction_ready:
            self._reaction_streak += 1
        else:
            self._reaction_streak = 0
            self._reaction_latched = False
        if snapshot.execute_prompt:
            self._execute_dark_since = None
        else:
            if self._execute_dark_since is None:
                self._execute_dark_since = now
            if now - self._execute_dark_since >= cfg.execute_rearm_dark_s:
                self._execute_presses = 0
        if snapshot.hp_low:
            self._low_hp_streak += 1
            if self._low_hp_since is None:
                self._low_hp_since = now
        else:
            self._low_hp_streak = 0
            self._low_hp_since = None
        q_needed = cfg.q_confirm_frames if cfg.q_confirm_frames > 0 else cfg.confirm_frames
        q_ready = self._q_streak >= q_needed
        if q_ready:
            if self._q_ready_since is None:
                self._q_ready_since = now
        else:
            self._q_ready_since = None
        q_ready_solid = (
            q_ready
            and self._q_ready_since is not None
            and now - self._q_ready_since >= cfg.q_ready_hold_s
        )
        if snapshot.q_ready:
            # Also re-arm on the rising edge: with sparse/synthetic HUD steps
            # the loop may never observe a "still dark" frame after the gap.
            if (
                self._q_dark_since is not None
                and now - self._q_dark_since >= cfg.q_rearm_dark_s
            ):
                self._q_handled = False
            self._q_dark_since = None
        else:
            if self._q_dark_since is None:
                self._q_dark_since = now
            if now - self._q_dark_since >= cfg.q_rearm_dark_s:
                self._q_handled = False
        q_ready_edge = q_ready_solid and (
            not cfg.q_rising_edge_latch or not self._q_handled
        )
        reaction_ready = self._reaction_streak >= cfg.confirm_frames
        if snapshot.active_slot in (1, 2, 3, 4) and snapshot.active_slot != self._active_slot_prev:
            self._active_slot_prev = snapshot.active_slot
            self._active_slot_since = now
        low_hp = self._low_hp_streak >= cfg.low_hp_grace_frames and (
            self._low_hp_since is not None
            and now - self._low_hp_since >= cfg.low_hp_hold_s
            and now - self._active_slot_since >= cfg.switch_hp_grace_s
        )
        # Remember each partner's last seen HP-bar fraction so a low-HP
        # switch can prefer a genuinely healthier living teammate instead of
        # blindly following the DPS priority (wolfA switched 396->371 and
        # kept skipping the full-HP Morgane).  Ignore near-zero reads (bar
        # occluded/black frames).
        if snapshot.active_slot in (1, 2, 3, 4):
            frac = float(snapshot.metrics.hp_fill_left_fraction)
            # Wait for the HP bar to catch up after a switch before writing
            # slot HP memory (live 22:50: outgoing HP appeared under the
            # incoming slot for a frame and poisoned _slot_hp: .369↔1.0).
            # The bar also changes *before* the debounced active slot does, so
            # the incoming HP was stored under the outgoing partner (长刀
            # 149-156s: slot 1 remembered .76 instead of .39 and was picked as
            # a "healthy" escape).  Block writes after our own switch tap too.
            settled = (
                now - self._active_slot_since >= cfg.slot_hp_settle_s
                and now - self._last_switch_tap_at >= cfg.slot_hp_after_tap_s
            )
            if frac > 0.03 and settled:
                self._slot_hp[int(snapshot.active_slot)] = max(0.0, min(1.0, frac))
        hp_switch_target = (
            self._choose_low_hp_target(snapshot) if low_hp else None
        )
        lock_active = self._update_lock_state(now, snapshot)
        if snapshot.extra_prompt:
            self._prompt_visible_prev = True
            self._prompt_gone_since = None
        else:
            if self._prompt_visible_prev and self._prompt_gone_since is None:
                self._prompt_gone_since = now
            self._prompt_visible_prev = False
        if snapshot.attack_cue != "yellow":
            self._next_yellow_guard_at = 0.0
        # Red wins over yellow when the two cues overlap/flicker on adjacent
        # frames: clear queued parries and block yellow follow-ups for 0.35s.
        # Check the semantic *observation* too, not only the effective cue.
        red_seen_now = (
            snapshot.attack_cue == "red"
            or snapshot.telegraph_observation == "attack_red"
        )
        if red_seen_now:
            self._last_red_seen_at = now
            self._parry_followups.clear()
        recent_red = (now - self._last_red_seen_at) < 0.35
        # Telegraphed enemy attacks take priority over every offensive action.
        cue = snapshot.attack_cue if cfg.enable_telegraph_defense else None
        if cue != "red":
            self._dodge_budget_blocked = False
        fresh_cue = self._track_cue(now, cue)
        # Accumulate the time the yellow cue is visible inside the current
        # tracked episode.  Live cues flicker (1-2 missing frames), so the
        # continuous-duration timer never reached the threshold in wolfD
        # (zero follow-ups fired).  _cue_value only resets after
        # cue_rearm_gap_s of absence, so align the accumulation with it.
        if cue == "yellow":
            if self._yellow_last_seen_at is not None:
                delta = now - self._yellow_last_seen_at
                # Tolerate 1-2 missed detections (live 20:43: real yellow
                # crosses at 109.4/112.38s flickered; resetting on a single
                # missing frame meant the 0.20s gate never armed follow-ups
                # and HP dropped right after the short initial parry).
                if 0 < delta <= 0.35:
                    self._yellow_seen_s += delta
            self._yellow_last_seen_at = now
            if self._yellow_cue_started_at is None:
                self._yellow_cue_started_at = now
        elif (
            self._yellow_last_seen_at is not None
            and now - self._yellow_last_seen_at > 0.35
        ):
            self._yellow_last_seen_at = None
        if self._cue_value is None:
            self._yellow_seen_s = 0.0
            self._yellow_followups_armed = False
            self._yellow_cue_started_at = None
        # Long-lived golden "yellow cross" is usually the boss's vulnerable /
        # stagger glow, not an attack wind-up (长刀 02:39: 33.0-35.4s right
        # after slot-1 Q, and 37.1-38.1s, with no attack landing).  After
        # yellow_max_episode_s, stop yellow defense for a cooldown period so
        # the bot goes back to attacking instead of right-clicking at nothing.
        if (
            cue == "yellow"
            and self._yellow_cue_started_at is not None
            and now - self._yellow_cue_started_at > float(cfg.yellow_max_episode_s)
        ):
            self._yellow_golden_until = max(
                float(getattr(self, "_yellow_golden_until", -1e9)),
                now + float(cfg.yellow_golden_suppress_s),
            )
            self._parry_followups.clear()
            self._yellow_followups_armed = True
            self._cue_handled = True
        if cue == "yellow" and now < float(getattr(self, "_yellow_golden_until", -1e9)):
            fresh_cue = None
            self._parry_followups.clear()
            self._yellow_followups_armed = True
        if fresh_cue == "red":
            # Red cross = unblockable; dodge only, never right-click.
            self._parry_followups.clear()
            if not self._dodge_budget_available(now):
                self._cue_handled = True
                if not self._dodge_budget_blocked:
                    self._dodge_budget_blocked = True
                    self._emit("event", "体力管理：暂停连续闪避，恢复后再闪")
                if cfg.blocked_red_move:
                    info = choose_dodge_move((snapshot.telegraph_detail or {}).get("center"))
                    if info.get("key"):
                        if self._held_kind is not None:
                            self._release_hold(now, interrupted=True)
                        self._release_dodge_move()
                        try:
                            self.backend.key_down(info["key"])
                        except Exception:
                            pass
                        self._dodge_move_key = info["key"]
                        self._dodge_move_until = now + max(0.05, float(cfg.dodge_move_s))
                        self._next_action_at = max(self._next_action_at, now + 0.05)
                        self._emit("action", f"红闪体力不足 → {info['key']} 走位（不按 Shift）", action=True)
            else:
                if self._held_kind is not None:
                    self._release_hold(now, interrupted=True)
                self._jump_at = None
                self._next_action_at = now
                if cfg.directional_dodge:
                    info = choose_dodge_move((snapshot.telegraph_detail or {}).get("center"))
                    self._release_dodge_move()
                    try:
                        self.backend.key_down(info["key"])
                    except Exception:
                        info = {"key": "", "label": "后撤", "reason": "方向键发送失败，仅 Shift"}
                    if info.get("key"):
                        self._dodge_move_key = info["key"]
                        self._dodge_move_until = now + max(0.05, float(cfg.dodge_move_s))
                    self._tap("shift", now)
                    msg = (
                        f"红色攻击十字 → {info['key']}+Shift {info['label']}闪避"
                        if info.get("key")
                        else "红色攻击十字 → Shift 闪避"
                    )
                    self._emit(
                        "action",
                        msg,
                        action=True,
                        data={"move": info.get("key"), "center": info.get("boss_center"), "reason": info.get("reason")},
                    )
                else:
                    self._tap("shift", now)
                    msg = "红色攻击十字 → Shift 闪避"
                    self._emit("action", msg, action=True)
                self._dodge_times.append(now)
                self._cue_handled = True
                self._next_action_at = max(self._next_action_at, now + cfg.after_red_dodge_gap_s)
                return
        elif fresh_cue == "yellow" and recent_red:
            # A red flash was just seen; do not trade a dodge for a parry.
            self._cue_handled = True
            self._parry_followups.clear()
        elif fresh_cue == "yellow":
            self._cue_handled = True
            if cfg.enable_yellow_response:
                # Yellow attack cross = blockable, short timed parry (not a
                # long hold). Only one response per cue episode.
                if self._held_kind is not None:
                    self._release_hold(now, interrupted=True)
                self._jump_at = None
                parry_s = max(0.05, cfg.yellow_parry_hold_s)
                self._begin_hold(now, "parry", parry_s)
                self._next_action_at = now + parry_s + 0.05
                self._emit("action", "黄色攻击十字 → 右键短促化解", action=True)
                self._parry_followups.clear()
                self._yellow_cue_started_at = now
                self._yellow_followups_armed = False
                self._yellow_seen_s = 0.0
                self._yellow_last_seen_at = now
                if cfg.yellow_followup_min_cue_s <= 0:
                    self._arm_yellow_followups(now)
                if cfg.parry_stamina_refund > 0 and self._dodge_times:
                    for _ in range(cfg.parry_stamina_refund):
                        if self._dodge_times:
                            self._dodge_times.popleft()
                    self._dodge_budget_blocked = False
                return
            # Disabled: record the observation once, do not right-click and
            # do not interrupt an active long-left prompt hold.
            self._emit("event", "黄色提示（自动化解关闭，仅记录，不按右键）")
        elif fresh_cue == "blue":
            self._cue_handled = True
            if (
                cfg.enable_blue_response
                and now - float(getattr(self, "_combat_started_at", -1e9))
                >= cfg.blue_min_battle_age_s
                and now - self._last_q_at >= cfg.blue_after_q_ignore_s
            ):
                # Q has priority already: if a ready Q is handled below, let
                # the normal Q branch cast it instead of consuming the blue
                # response with E/charge.
                if not (q_ready_edge and now >= self._q_retry_at):
                    if self._held_kind is not None:
                        self._release_hold(now, interrupted=True)
                    self._jump_at = None
                    self._parry_followups.clear()
                    if snapshot.e_resource_ok:
                        # E skill = instant stronger attack.  Keep the same
                        # E accounting / hold rule as the normal E branch.
                        self._note_e_cast(now, snapshot)
                        hold_allowed = (
                            not cfg.e_hold_slots
                            or snapshot.active_slot in cfg.e_hold_slots
                        )
                        self._e_count += 1
                        self._normal_clicks_since_e = 0
                        if self._e_count % cfg.e_hold_every == 0 and hold_allowed:
                            self._begin_hold(now, "e_hold", cfg.e_hold_s)
                            self._next_action_at = now + cfg.e_hold_s + 0.10
                            self._emit(
                                "action", "蓝色强攻提示 → 长按 E 打断", action=True
                            )
                        else:
                            self._tap("e", now)
                            self._next_e_at = now + cfg.e_retry_s
                            self._next_action_at = now + cfg.after_e_tap_gap_s
                            self._emit(
                                "action", "蓝色强攻提示 → 技能 E 打断", action=True
                            )
                    else:
                        # Fallback: charged heavy attack (long-press LMB).
                        self._begin_hold(now, "charge", cfg.blue_charge_hold_s)
                        self._next_action_at = now + cfg.blue_charge_hold_s + 0.05
                        self._emit(
                            "action", "蓝色强攻提示 → 长按左键蓄力打断", action=True
                        )
                    return
            else:
                self._emit("event", "检测到蓝色强攻提示（仅记录：未启用，或处于开场/自己的 Q 演出）")

        # Delayed arming: only a yellow episode that stays visible for
        # yellow_followup_min_cue_s gets the dense follow-up parry window.
        if (
            cfg.enable_yellow_response
            and cue == "yellow"
            and not recent_red
            and self._yellow_cue_started_at is not None
            and not self._yellow_followups_armed
            and cfg.yellow_followup_min_cue_s > 0
            and self._yellow_seen_s >= cfg.yellow_followup_min_cue_s
        ):
            self._arm_yellow_followups(self._yellow_cue_started_at, now=now)

        # Delayed follow-up parries after a fresh yellow cue (wolfA: hits
        # land 0.45-1.3 s after the cue, long after the 0.10-0.18 s tap).
        # Stale entries (missed during a HUD gap) are dropped, not replayed
        # seconds later.  A newer yellow reschedules, a red clears them.
        while self._parry_followups and now - self._parry_followups[0][0] > 0.30:
            self._parry_followups.popleft()
        if recent_red:
            self._parry_followups.clear()
        if self._parry_followups and now >= self._parry_followups[0][0]:
            # A ready Q must not be starved by a long yellow follow-up chain.
            # Live P0 run 23:07: Q was solid from 127.15 to 128.25s during a
            # yellow barrage, but the follow-up parries + execute prompt
            # returned before the Q branch; no Q was cast.  After the initial
            # parry and 0.55s of follow-ups, let Q take the next due slot.
            if (
                q_ready_edge
                and now >= self._q_retry_at
                and not recent_red
                and self._yellow_cue_started_at is not None
                and now - self._yellow_cue_started_at >= 0.55
            ):
                self._parry_followups.clear()
                if self._held_kind is not None:
                    self._release_hold(now, interrupted=True)
                self._jump_at = None
                self._q_retry_at = now + cfg.q_retry_s
                if cfg.q_rising_edge_latch:
                    self._q_handled = True
                self._tap("q", now)
                self._next_action_at = now + cfg.after_q_gap_s
                self._emit("action", "绝技 Q", action=True)
                return
            _due, follow_hold = self._parry_followups.popleft()
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            self._jump_at = None
            self._begin_hold(now, "parry", follow_hold)
            self._next_action_at = now + follow_hold + 0.05
            self._emit("action", "黄后补防 → 右键短促化解", action=True)
            return

        # 1. Execution prompt — highest offensive priority, before prompt-hold
        # maintenance or any action gap.  It can appear during a 1.2 s HOLD;
        # waiting loses the whole free-execution window (fightJ 49.9-51.2 s).
        if (
            snapshot.execute_prompt
            and now >= self._execute_until
            and self._execute_presses < cfg.execute_max_presses_per_episode
        ):
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            self._release_dodge_move()
            self._execute_until = now + cfg.execute_cooldown_s
            self._execute_presses += 1
            self._tap("f", now)
            self._next_action_at = now + cfg.after_execute_gap_s
            self._emit("action", "处决提示 F", action=True)
            return

        # Opening positioning: one deliberate tap so the team starts on the
        # preferred axis character instead of whoever was left active.
        if (
            cfg.opening_slot in (1, 2, 3, 4)
            and not self._opening_done
            and snapshot.battle_visible
        ):
            self._opening_done = True
            if snapshot.active_slot == cfg.opening_slot:
                self._emit("event", f"开场定位：active已为{cfg.opening_slot}号位，无需切换")
                return
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            self._tap(str(cfg.opening_slot), now)
            self._next_action_at = now + cfg.after_switch_gap_s
            self._emit("action", f"开场定位 → {cfg.opening_slot}号位（按组合轴起手）", action=True)
            return

        # 1b. Ultimate Q gets the highest offensive priority.  fightQ only cast
        # Q twice because prompt/hold handling returned earlier on almost every
        # frame; a ready Q must pre-empt prompt following and prompt holds.
        if q_ready_edge and now >= self._q_retry_at:
            if self._held_kind is not None:
                self._release_hold(now, interrupted=True)
            # 长刀 02:39: after slot-1 Q the bot kept right-clicking yellow
            # follow-ups for ~1s while the boss sat in its post-ultimate
            # vulnerable state.  A Q cast (i-frames + boss recovery) clears
            # queued parries and suppresses yellow defense briefly.
            self._parry_followups.clear()
            self._yellow_followups_armed = True
            self._yellow_seen_s = 0.0
            self._yellow_golden_until = max(
                float(getattr(self, "_yellow_golden_until", -1e9)),
                now + float(cfg.after_q_yellow_suppress_s),
            )
            self._q_retry_at = now + cfg.q_retry_s
            if cfg.q_rising_edge_latch:
                self._q_handled = True
            self._tap("q", now)
            self._next_action_at = now + cfg.after_q_gap_s
            self._emit("action", "绝技 Q", action=True)
            return

        # 1c. Feys (slot 1) character loop.  Only when her active-portrait
        # ring is confirmed; a temporarily missing ring (None) keeps the
        # current phase instead of restarting her Shooting state.
        if cfg.feys_slot in (1, 2, 3, 4):
            if snapshot.active_slot is not None and snapshot.active_slot != cfg.feys_slot:
                self._feys_phase = "idle"
            elif snapshot.active_slot == cfg.feys_slot:
                if self._feys_phase == "idle":
                    self._feys_phase = "enter"
                if self._feys_phase == "enter":
                    if (
                        now >= self._next_action_at
                        and self._held_kind is None
                        and snapshot.e_resource_ok
                    ):
                        self._tap("e", now)
                        self._feys_hold_until = now + cfg.feys_hold_s
                        self._next_action_at = now + cfg.after_e_tap_gap_s
                        self._feys_phase = "hold"
                        self._emit("action", "菲斯：E 进入射击 → 长按左键蓄小憩", action=True)
                        return
                    if now >= self._next_action_at + 1.0:
                        # Safety: if E never lights up, fall back to generic
                        # behavior for this window instead of standing idle.
                        self._feys_phase = "done"
                    else:
                        return
                elif self._feys_phase == "hold":
                    if now < self._feys_hold_until:
                        if self._held_kind != "feys_hold":
                            if self._held_kind is not None:
                                self._release_hold(now, interrupted=True)
                            self._begin_hold(now, "feys_hold", self._feys_hold_until - now)
                            self._next_action_at = now + 0.05
                            self._emit("action", "菲斯：长按左键连续射击（蓄小憩）", action=True)
                        return
                    if self._held_kind == "feys_hold":
                        self._release_hold(now, interrupted=False)
                    self.backend.click(button="left", hold=0.055)
                    self._feys_phase = "swap"
                    self._feys_swap_retry_at = now + cfg.feys_stress_gap_s
                    self._next_action_at = now + cfg.feys_stress_gap_s
                    self._emit("action", "菲斯：小憩已满 → 释放压力（全队护盾 +8% 攻击）", action=True)
                    return
                elif self._feys_phase in ("swap", "swapping"):
                    if now >= self._feys_swap_retry_at:
                        target = self._choose_next_alive(snapshot)
                        if target is not None:
                            self._tap(str(target), now)
                            self._last_switch_target = target
                            self._switch_counts[target] = self._switch_counts.get(target, 0) + 1
                            self._feys_phase = "swapping"
                            self._feys_swap_retry_at = now + cfg.feys_swap_retry_s
                            self._next_action_at = now + cfg.after_switch_gap_s
                            self._emit("action", f"菲斯：释放压力后切走 → {target}", action=True)
                    return

        # 1d. Low-HP escape must not be trapped by a long prompt-hold chain.
        # User's app F8 run (20:25): Afu sat at low HP from 141.4s while
        # "跟随操作提示 → 长按左键" repeated from 141.7 to 148.0s; the low-HP
        # branch was below prompt handling, so the bot kept holding the combo
        # prompt for ~7s instead of rotating to a healthy partner.  When a
        # prompt/prompt-hold is visible and HP is low, release it and rotate
        # immediately (normal low-HP handling below covers non-prompt frames).
        if (
            low_hp
            and hp_switch_target is not None
            and len(self._alive_slots(snapshot)) >= 2
            and (
                self._held_kind in ("prompt_lhold", "prompt_rhold")
                or snapshot.prompt_left_hold
                or snapshot.prompt_right_hold
            )
        ):
            if self._held_kind in ("prompt_lhold", "prompt_rhold"):
                self._release_hold(now, interrupted=True)
            if now >= self._hp_switch_retry_at:
                target = hp_switch_target
                if target is not None:
                    self._tap(str(target), now)
                    self._hp_switch_retry_at = now + cfg.low_hp_retry_s
                    self._next_action_at = now + cfg.after_switch_gap_s
                    self._emit("action", f"低血切人 → {target}", action=True)
            return

        # While a prompt-hold is active, maintain the down/up state machine and
        # never issue advance/E/Q/filler/switch actions.
        if self._held_kind in ("prompt_lhold", "prompt_rhold"):
            self._maintain_prompt_hold(now, snapshot)
            return

        # Follow highlighted combo prompts before ordinary filler/lock/advance.
        if self._handle_prompts(now, snapshot):
            return

        # Forget prompt-episode memory after it has been dark for a moment.
        if (
            not snapshot.extra_prompt
            and self._prompt_gone_since is not None
            and now - self._prompt_gone_since >= cfg.prompt_hold_retry_gap_s
        ):
            self._prompt_hold_done_sig = ""
            self._prompt_right_tap_sig = ""
            self._prompt_active_sig = ""

        # Finish a timed hold.
        if self._held_kind is not None and now >= self._held_release_at:
            finished = self._held_kind
            self._release_hold(now, interrupted=False)
            if finished == "guard":
                self._next_action_at = now + 0.07
                # A short defensive beat: guard, dodge, then optionally hop.
                self._tap("shift", now)
                self._emit("action", "闪避 Shift", action=True)
                if cfg.enable_jump:
                    self._jump_at = now + 0.16
            elif finished == "reactive_guard":
                # Cue-driven 化解 ends quietly; no follow-up dodge/jump.
                pass
            elif finished == "parry":
                # One short parry per fresh attack-cross episode; quiet end.
                pass
            elif finished == "e_hold":
                self._emit("action", "长按 E（强化技能尝试）", action=True)

        # Drop-off the lock (target died, marker vanished, …): reacquire it as
        # soon as allowed. When locked, do not press middle again — it toggles.
        if self._try_acquire_lock(now, lock_active):
            return

        # Periodic short advance toward a locked target. This keeps the bot
        # pressing forward between attack rotations instead of standing out of
        # gun/melee range; it is skipped while any key is held.
        if (
            cfg.lock_target
            and lock_active
            and self._held_kind is None
            and now >= self._next_advance_at
        ):
            self._next_advance_at = now + cfg.advance_every_s
            self._begin_hold(now, "advance", cfg.advance_hold_s)
            self._next_action_at = max(self._next_action_at, now + cfg.advance_hold_s + 0.05)
            self._emit("action", "向前接近目标", action=True)
            return

        # If a long left-button charge is in progress, cancel it early only for
        # high-value prompts/skills or when the active partner is in danger.
        if self._held_kind == "charge" and self._urgent(now, snapshot, q_ready_edge, low_hp):
            self._release_hold(now, interrupted=True)
            self._next_action_at = now

        # Synchronized Combat: swap *while charging* when the shared entry
        # gauge is ready. Keep the left button held: the outgoing partner is
        # allowed to finish the charged attack, and the incoming partner gets
        # the Tactical Assault/ambush. Do not release or rebase the hold timer.
        if (
            cfg.synchronize_charge_switch
            and self._held_kind == "charge"
            and reaction_ready
            and now - self._charge_started_at >= cfg.sync_switch_min_hold_s
            and now >= self._switch_retry_at
            and len(self._alive_slots(snapshot)) >= 2
        ):
            target = self._pick_next_alive(snapshot)
            if target is not None:
                self._switch_retry_at = now + cfg.switch_retry_s
                self._tap(str(target), now)
                self._emit("action", f"协同战斗：蓄力中换人 → {target}", action=True)
                return

        # Release the queued short hop from the defensive beat.
        if self._jump_at is not None and now >= self._jump_at and self._held_kind is None:
            self._jump_at = None
            if not self._urgent(now, snapshot, q_ready_edge, low_hp):
                self._tap("space", now)
                self._emit("action", "跳跃 Space", action=True)
                self._next_action_at = now + 0.09
                return

        if self._held_kind is not None or now < self._next_action_at:
            return

        # A followed prompt sequence going dark is a generic proxy for the
        # current character's personal resource being spent. Rotate to another
        # living partner (do not hard-code any character's kit or gauge shape).
        if (
            cfg.rotate_after_prompt_done
            and self._prompt_pending_rotation
            and not snapshot.extra_prompt
            and self._prompt_gone_since is not None
            and now - self._prompt_gone_since >= cfg.prompt_done_hold_s
            and now >= self._switch_retry_at
        ):
            target = self._pick_next_alive(snapshot) if len(self._alive_slots(snapshot)) >= 2 else None
            self._prompt_pending_rotation = False
            if target is not None:
                self._switch_retry_at = now + cfg.switch_retry_s
                self._tap(str(target), now)
                self._next_action_at = max(self._next_action_at, now + cfg.after_switch_gap_s)
                self._emit("action", f"操作提示结束 → 换人 → {target}", action=True)
                return

        # The game draws one or more pulsing prompt circles at bottom-right
        # when the current character can use a special follow-up. We do not
        # need to know the character's kit or the big icon: the small badge
        # says mouse-left, so follow the prompt with a short LMB click.
        if (
            cfg.follow_extra_prompt
            and snapshot.extra_prompt
            and now >= self._next_prompt_click_at
        ):
            self._next_prompt_click_at = now + cfg.prompt_click_gap_s
            self.backend.click(button="left", hold=0.055)
            self._prompt_pending_rotation = True
            self._normal_clicks_since_e = min(
                cfg.normal_attack_recover_clicks, self._normal_clicks_since_e + 1
            )
            self._next_action_at = now + cfg.prompt_click_gap_s
            self._emit("action", "跟随操作提示 → 左键", action=True)
            return

        # 2. Active partner at low health: rotate to a living partner.
        if low_hp and now >= self._hp_switch_retry_at:
            alive = self._alive_slots(snapshot)
            if snapshot.hp_dead and len(alive) <= 1:
                self._stop(now, "DEFEATED", "出战搭档倒下且无可用搭档，自动停手")
                self._emit("battle_end", "出战搭档倒下且无可用搭档")
                return
            # Only rotate to a meaningfully healthier living teammate (see
            # _choose_low_hp_target).  If nobody qualifies, fall through and
            # keep attacking: rotating between several low partners every
            # second wasted 117 switches in the 22:50 督察的管制 run.
            target = hp_switch_target
            if target is not None and len(alive) >= 1:
                self._tap(str(target), now)
                self._hp_switch_retry_at = now + cfg.low_hp_retry_s
                self._next_action_at = now + cfg.after_switch_gap_s
                self._emit("action", f"低血切人 → {target}", action=True)
                return
        if (
            low_hp
            and hp_switch_target is not None
            and len(self._alive_slots(snapshot)) >= 2
        ):
            # A low-HP switch tap may be swallowed during a boss cut-in /
            # animation; retry it on a strict cadence without letting the
            # joint-switch branch fire in between.  Live app F8 run (20:11):
            # low_hp→1 at 287.6 was followed by joint→4 at 287.8 and then
            # low_hp→1 five times, thrashing the active slot for ~3 s.
            # Defense/Q (above) still run; only competing switch/E/filler
            # actions are held until the retry window.
            return

        # 4. Shared reaction furnace is full: switch to trigger 奇袭技 (the
        # game's team-combination / "联合技能" action).
        latch_released_by_time = (
            now - self._last_joint_switch_at >= cfg.joint_switch_latch_max_s
        )
        joint_switch_ready = reaction_ready and (
            not cfg.joint_switch_latch
            or not self._reaction_latched
            or latch_released_by_time
        )
        if (
            joint_switch_ready
            and not self._attack_window_busy(now)
            and now >= self._switch_retry_at
            and now >= self._last_joint_switch_at + cfg.joint_switch_dwell_s
            and len(self._alive_slots(snapshot)) >= 2
        ):
            target = self._choose_joint_target(snapshot)
            if target is not None:
                self._switch_retry_at = now + cfg.switch_retry_s
                self._last_joint_switch_at = now
                self._reaction_latched = True
                self._tap(str(target), now)
                self._next_action_at = now + cfg.after_switch_gap_s
                if cfg.joint_switch_confirm and snapshot.active_slot is not None:
                    self._pending_switch_target = target
                    self._pending_switch_from = snapshot.active_slot
                    self._pending_switch_at = now
                    self._emit("action", f"联合技：反应釜就绪，切人 → {target}（校验中）", action=True)
                else:
                    self._commit_switch_target(target)
                    self._emit("action", f"联合技：反应釜就绪，切人 → {target}", action=True)
                return

        # 5. Skill E spends the personal gauge above the HP bar. Never chain it
        # blindly: after each E, first perform short normal LMB attacks (the
        # generic recovery action) before E becomes eligible again. Every Nth
        # attempt is held to cover prompts that want a long-press.
        if (
            snapshot.e_resource_ok
            and now >= self._next_e_at
            and (
                self._normal_clicks_since_e >= cfg.normal_attack_recover_clicks
                or self._e_chain_continues(now, snapshot)
            )
        ):
            self._e_count += 1
            self._note_e_cast(now, snapshot)
            self._normal_clicks_since_e = 0
            hold_allowed = not cfg.e_hold_slots or snapshot.active_slot in cfg.e_hold_slots
            if self._e_count % cfg.e_hold_every == 0 and hold_allowed:
                self._begin_hold(now, "e_hold", cfg.e_hold_s)
                self._next_action_at = now + cfg.e_hold_s + 0.10
                self._emit("action", "技能 E 长按", action=True)
            else:
                self._tap("e", now)
                self._next_e_at = now + cfg.e_retry_s
                self._next_action_at = now + cfg.after_e_tap_gap_s
                self._emit("action", "技能 E", action=True)
            return

        # 6. Periodic short defense beat. This is deliberately generic: hold
        # guard briefly, then dodge and hop. It never runs during HUD gaps.
        if cfg.enable_defense and now >= self._next_defense_at:
            self._next_defense_at = now + cfg.guard_every_s
            self._begin_hold(now, "guard", cfg.guard_hold_s)
            self._next_action_at = now + cfg.guard_hold_s + 0.05
            self._emit("action", "化解右键（防御）", action=True)
            return

        # After a charged attack, weave in a couple of quick light attacks
        # before charging again. This mirrors the observed manual loop that
        # mixed a long hold with short clicks.
        if self._clicks_left > 0:
            self.backend.click()
            self._clicks_left -= 1
            self._normal_clicks_since_e = min(
                cfg.normal_attack_recover_clicks, self._normal_clicks_since_e + 1
            )
            self._next_action_at = now + cfg.click_gap_s
            self._emit("action", "普攻左键", action=True)
            return

        # 7. Filler: default is a fast stream of light left clicks. The user
        # wants lively basic attacks, not a 1.35 s charge every rotation.
        if cfg.enable_charge_filler:
            duration = cfg.charge_hold_s + (0.06 if self._charge_count % 3 == 1 else 0.0)
            self._charge_count += 1
            self._begin_hold(now, "charge", duration)
            self._next_action_at = now + duration + 0.05
            self._emit("action", "长按左键（蓄力攻击）", action=True)
            return
        self.backend.click()
        self._normal_clicks_since_e = min(
            cfg.normal_attack_recover_clicks, self._normal_clicks_since_e + 1
        )
        self._next_action_at = now + cfg.light_attack_gap_s
        self._emit("action", "轻点左键（普通攻击）", action=True)

    # ---------------------------------------------------------------- status
    def status_line(self, now: float, snapshot: HudSnapshot | None = None) -> str:
        if not self.enabled:
            return f"AUTO:OFF  {self.detail}"
        if self.state == "WAITING":
            return "AUTO:ON  等待战斗 HUD（F8 关闭 / F9 急停）"
        if self.state == "HUD_OCCLUDED":
            return "AUTO:ON  HUD 短暂遮挡，暂停新动作，等待恢复…"
        if self.state == "HUD_GAP":
            return f"AUTO:ON  HUD 暂不可见，输入已停 · {self.detail}"
        if snapshot is not None and self.state == "ACTIVE":
            gauge = "就绪" if snapshot.reaction_ready else "蓄能"
            q = "就绪" if snapshot.q_ready else "冷却/未满"
            e_charge = f"{self._normal_clicks_since_e}/{self.config.normal_attack_recover_clicks}"
            hp = "低!" if snapshot.hp_low else "正常"
            alive = sum(snapshot.alive)
            cue = {"red": "红十字!", "yellow": "黄十字!"}.get(snapshot.attack_cue or "", "")
            if not cue:
                if snapshot.telegraph_observation == "boss_yellow_armor":
                    cue = "霸体·忽略"
                elif snapshot.telegraph_observation == "red_aura":
                    cue = "气息·忽略"
                else:
                    cue = "—"
            lock = "已锁" if snapshot.locked else "未锁"
            prompt = ""
            if snapshot.prompt_right_tap:
                prompt = "  提示:右键短按"
            elif snapshot.prompt_right_hold:
                prompt = "  提示:长按右键"
            elif snapshot.prompt_left_hold:
                prompt = "  提示:长按左键"
            elif snapshot.prompt_left_tap:
                prompt = "  提示:左键短按"
            return f"AUTO:ON  [战斗]  反应釜:{gauge}  Q:{q}  E回能:{e_charge}  HP:{hp}  预警:{cue}  锁:{lock}  搭档:{alive}/4{prompt}  上一手:{self.last_action}"
        return f"AUTO:ON  {self.state} · {self.detail}"
