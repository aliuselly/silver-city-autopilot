"""Background live controller for the desktop UI.

The UI never sends synthetic input from the GUI thread.  This worker owns the
same safe loop as the CLI: F8 arms/disarms only while SilverPalace is in the
foreground, F9 globally releases everything, focus loss stops input and every
exit path calls ``release_all``.

2026-12-16 P0 rewrite: the old F8 path was single-threaded (mss grab + full
HUD/prompt analysis on every frame, capped at 10 fps).  In real user logs that
gave roughly 7-8 decisions per second; it also never computed ``active_slot``
or E readiness, so low-HP switching couldn't know who was on the field and
spammed the same target.  This worker now mirrors the fast CLI:
  * DXGI (dxcam) capture with a mss fallback;
  * a slow HUD thread for prompts/HP/alive/Q (~5 Hz);
  * a fast loop for telegraph, active-slot ring, E gate and controller.step;
  * character-ID driven slot traits (``party_strategy``).
"""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from PySide6.QtCore import QThread, Signal

import cv2
import numpy as np

from ..active_slot import read_active_slot
from ..boss_moves import describe_observation
from ..boss_status import parse_objective_count, read_boss_status, read_e_button_ready
from ..capture import ScreenCapture
from ..controller import CombatController, ControllerConfig
from ..hud import HudReader, q_icon_is_background
from ..ocr import RapidOcrEngine
from ..party_strategy import (
    RUNTIME_SPECIFIC_MIN,
    PartyTactics,
    RuntimePartyTracker,
    derive_party_tactics,
)
from ..stability import LivenessDebounce, StableSlot
from ..story_skip import StorySkipPilot, detect_story_skip_button
from ..telegraph import TelegraphConfig, analyze_telegraph
from ..win32_input import (
    HotkeyPoller,
    InputBackend,
    cursor_position,
    enable_dpi_awareness,
    find_window_by_title,
    foreground_window,
    is_window,
    move_cursor,
    window_rect,
)

TARGET_FPS = 30.0
HUD_EVERY_S = 0.18
PARTY_RECHECK_EVERY_S = 1.8
STORY_SKIP_PROBE_EVERY_S = 0.16
# Live fast-loop telegraph: 960px working copy (~15 ms instead of 27 ms at
# 1280) and blue-cue enabled.  Our own ultimates also contain blue crosses
# (02:50 recording), so the controller ignores blue right after a Q.
LIVE_TELEGRAPH_CONFIG = TelegraphConfig(work_width=960, enable_blue_cue=True)
# Effective low-HP threshold for the exact (OCR-resolved) HP number.  The
# pixel reader cannot tell 37-64% apart (digits cover the fill edge), and the
# old conservative "treat 37-64% as low" rotated the 62%-HP Detective out
# after 0.9s.  With OCR we can use a real 50% threshold: keep the carry in at
# 62%, rotate when actually below half.
LOW_HP_FRACTION = 0.50
# OCR is only requested while the pixel reader sees 34-66%.  Digits far outside
# that band are a misread ("11/2035" at 69.4 s triggered a bogus escape).
HP_OCR_PLAUSIBLE = (0.25, 0.75)


def _live_config(settings: dict[str, Any], tactics: PartyTactics) -> ControllerConfig:
    """Tuned live configuration, with slot traits resolved from party IDs."""
    return ControllerConfig(
        light_attack_gap_s=0.14,
        advance_every_s=1.8,
        # 滚石炮火 01:02 run: E was lit in 93% of ACTIVE snapshots, yet the
        # 4-hit recovery gate limited E to 72 (Feys) / 46 (Afu) / 11 (Bentham)
        # casts.  Try 3-hit recovery to spend the lit E more often; the
        # e_resource_ok gate still prevents empty casts.
        normal_attack_recover_clicks=3,
        e_retry_s=0.55,
        # (0,) means "no slot": empty tuple in ControllerConfig means ALL slots.
        e_hold_slots=tactics.e_hold_slots,
        e_chain_by_slot=tactics.e_chain_by_slot,
        # Morgane's E is a continuous channel (触碰真实): every E on her slot
        # must be a hold, not only every third global E.  With e_hold_slots set
        # to her slot, every=1 holds only when active_slot is hers; all other
        # characters still fall through to a tap.
        e_hold_every=1,
        feys_slot=tactics.feys_slot,
        enable_defense=False,
        enable_telegraph_defense=bool(settings.get("enable_telegraph", True)),
        enable_yellow_response=True,
        enable_prompt_actions=bool(settings.get("follow_prompts", True)),
        follow_extra_prompt=False,
        follow_left_tap_prompt=False,
        rotate_after_prompt_done=False,
        prompt_hold_min_s=float(settings.get("prompt_hold_min_s", 0.55)),
        prompt_hold_max_s=float(settings.get("prompt_hold_max_s", 0.90)),
        # 02:17 run: 0.32s retry only spammed the same low-HP taps (7x →4 in
        # 2 s, 5x →2) while the game refused the switch during animations;
        # low switches 10→16 and DPS fell.  Back to the 02:00 proven 1.0s.
        low_hp_retry_s=1.0,
        low_hp_hold_s=0.60,
        switch_hp_grace_s=0.80,
        slot_hp_settle_s=0.35,
        slot_hp_after_tap_s=1.0,
        joint_switch_min_hp=LOW_HP_FRACTION,
        lock_reacquire=False,
        directional_dodge=bool(settings.get("directional_dodge", True)),
        dodge_move_s=float(settings.get("dodge_move_s", 0.26)),
        after_red_dodge_gap_s=0.20,
        cue_rearm_gap_s=0.15,
        # The tuned wolfJ preset used 0.18 s; the user's old 0.14 s setting
        # shortened guard too much.  Still allow a longer explicit setting.
        yellow_parry_hold_s=max(0.18, float(settings.get("yellow_parry_hold_s", 0.18))),
        # 02:17 run: trimming follow-ups to 5 taps / 0.24s min cue let late
        # hits land (e.g. 177.36, 278.57) and cut parry-stamina refunds, so
        # red dodges ran out ("红闪体力不足" 24x) and HP drops rose.  Restore
        # the 02:00 clear-proven 8-tap / 0.20s chain; optimize timing instead.
        yellow_followup_taps=(0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20),
        yellow_followup_hold_s=0.13,
        # 0.20s accumulated-visible gate.  The controller now tolerates 1-2
        # missed yellow frames (see _yellow_seen_s), so real flickering
        # attacks (109.4/112.38s in the 20:43 run) still arm follow-ups without
        # doing 8 follow-up holds for every 1-2 frame flash (20:51 run: 202
        # follow-ups, DPS fell from ~0.40 to ~0.25 %/s and boss stayed ~24%).
        yellow_followup_min_cue_s=0.20,
        parry_stamina_refund=1,
        # 长刀 02:39: 18 red attacks were refused by our own 2-per-4s dodge
        # budget ("红闪体力不足 → 走位") and then hit.  The real stamina pool
        # is partly refunded by yellow parries; allow 6 per 4s instead of 2
        # so the bot actually dodges when a red cross is confirmed.
        dodge_max_per_window=6,
        blocked_red_move=True,
        joint_switch_latch=True,
        joint_switch_dwell_s=2.0,
        joint_switch_latch_max_s=6.5,
        opening_slot=tactics.opening_slot,
        joint_switch_priority=tactics.priority,
        joint_switch_full_rotation_every=4,
        joint_switch_confirm=True,
        switch_confirm_s=0.45,
        execute_max_presses_per_episode=2,
        execute_rearm_dark_s=0.30,
        q_rising_edge_latch=False,
        q_confirm_frames=1,
        q_retry_s=1.0,
        q_rearm_dark_s=0.30,
        # 02:17 run: 0.0s hold turned every one-snapshot Q flicker into a tap:
        # 28 Q vs 14, long Q-cutscene/HUD_GAP chains (82.8-85.2, 106.5-109.9,
        # 166.0-167.8 ...) and boss HP barely moved.  Restore 0.10s; the
        # single-snapshot windows at 127.3/205.5 are accepted as a small cost.
        q_ready_hold_s=0.10,
        # Blue cross = interrupt with a stronger attack (长刀 tutorial).  The
        # cue is already calibrated on all 1340 recorded frames; E first,
        # charged-LMB fallback, Q pre-empts at the top of the step.
        enable_blue_response=True,
        # 02:39 run: first 2.5s is an intro cinematic with blue/red VFX and
        # HUD flicker; gap-blue fired 12 E taps + a charge at 13.3-15.9s.
        # Ignore blue cues until the fight has really started.
        blue_min_battle_age_s=2.5,
    )


class LiveWorker(QThread):
    update = Signal(dict)
    event = Signal(str)
    failed = Signal(str)
    finished_clean = Signal()

    def __init__(
        self,
        hwnd: int,
        log_dir: Path,
        settings: dict[str, Any] | None = None,
        *,
        party_ids: Sequence[str | None] | None = None,
        party_provider: Callable[[], Sequence[str | None]] | None = None,
        fps: float = TARGET_FPS,
        auto_arm: bool = False,
        party_names_provider: Callable[[Sequence[str | None]], Sequence[str | None]] | None = None,
        party_observer: Any | None = None,
        story_skip_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.hwnd = int(hwnd)
        self.log_dir = Path(log_dir)
        self.settings = dict(settings or {})
        self.party_ids = list(party_ids or [])
        # Re-read the recognised party whenever F8 arms a new run, so changing
        # lineup + clicking "一键识别" does not require restarting the worker.
        self.party_provider = party_provider
        self.party_names_provider = party_names_provider
        # AnalysisService-like object.  During one-click continuous standby it
        # re-checks the lower-left wheel off the 30fps loop; a changed or
        # unconfirmed (<90%) slot falls back to generic tactics.
        self.party_observer = party_observer
        # 30 fps is the loop target; actual rate is reported in the summary.
        self.fps = max(8.0, min(30.0, float(fps)))
        # One-click home flow: arm without F8; while idle, watch the game
        # foreground for a battle HUD and start every subsequent battle
        # automatically.  Battle end / HUD loss / focus loss return to standby;
        # F9, the stop button / close window, or the game window closing ends
        # this persistent session.
        self.auto_arm = bool(auto_arm)
        # Live story-skip preference (default persisted by the store).  The UI
        # toggles this directly while the worker is running; False must stop
        # further story clicks immediately.
        self.story_skip_enabled = bool(story_skip_enabled)
        self._story_skip_clicks = 0
        self._battle_starts = 0
        # Forensic replay frames are a DEVELOPMENT aid only: the shipped app
        # leaves them OFF by default (no screenshot sequence, no evidence JPGs).
        # During tuning run the app with env SILVER_RECORD_FRAMES=1 (or set
        # settings.record_battle_frames=true) to save ~4-5 fps 960x540 JPEGs
        # under data/evidence/runs/ (keep last 3 runs) for frame-by-frame
        # diagnosis.  Logs (small JSONL) are still written in normal use.
        env_record = os.environ.get("SILVER_RECORD_FRAMES")
        if env_record is None:
            self.record_frames = bool(self.settings.get("record_battle_frames", False))
        else:
            self.record_frames = env_record.strip().lower() in ("1", "true", "yes", "on")
        self._stop = threading.Event()
        self._log_file = None
        self.session_start = time.monotonic()
        self.actions: Counter[str] = Counter()
        self.last_frame = None
        self.move_history: deque[dict[str, Any]] = deque(maxlen=10)
        self._last_obs: str | None = None

    def set_story_skip_enabled(self, enabled: bool) -> None:
        """Thread-safe preference update from the one-click checkbox."""

        self.story_skip_enabled = bool(enabled)

    def _tactics_for(self, ids: Sequence[str | None]) -> PartyTactics:
        names: Sequence[str | None] | None = None
        if self.party_names_provider is not None:
            try:
                names = self.party_names_provider(list(ids))
            except Exception:
                names = None
        return derive_party_tactics(ids, names=names)

    def stop(self) -> None:
        self._stop.set()

    def _write(self, record: dict[str, Any]) -> None:
        if self._log_file is None:
            return
        record.setdefault("wall_time", datetime.now().astimezone().isoformat(timespec="milliseconds"))
        self._log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._log_file.flush()

    def run(self) -> None:  # noqa: C901
        enable_dpi_awareness()
        screen: ScreenCapture | None = None
        cam = None
        backend: InputBackend | None = None
        hud_t: threading.Thread | None = None
        stop_hud = threading.Event()
        inbox: queue.Queue = queue.Queue(maxsize=1)
        evidence_dir = self.log_dir.parent / "evidence"
        enabled_loops = 0
        enabled_wall = 0.0
        worst_loop = 0.0
        prof = {
            "capture": 0.0,
            "telegraph": 0.0,
            "fast_hud": 0.0,
            "controller": 0.0,
            "total": 0.0,
        }
        prof_n = 0
        hud_errors: list[str] = []
        tactics: PartyTactics | None = None
        rec_queue: queue.Queue = queue.Queue(maxsize=16)
        rec_stop = threading.Event()
        rec_thread: threading.Thread | None = None
        rec_stats = {"written": 0, "dropped": 0, "errors": 0}
        run_dir: Path | None = None
        boss_min_hp: float | None = None
        enemy_total = 0
        enemy_defeated = 0
        obj_last_defeated = 0
        hp_queue: queue.Queue = queue.Queue(maxsize=2)
        hp_stop = threading.Event()
        hp_thread: threading.Thread | None = None
        party_queue: queue.Queue = queue.Queue(maxsize=1)
        party_stop = threading.Event()
        party_thread: threading.Thread | None = None
        story_pilot = StorySkipPilot()
        story_probe_at = 0.0
        terminal_reason = "stopped"
        shared: dict[str, Any] | None = None
        try:
            hwnd = find_window_by_title("SilverPalace") or 0
            if not hwnd:
                self.failed.emit("找不到 SilverPalace 游戏窗口；请先打开游戏。")
                return
            self.hwnd = hwnd
            screen = ScreenCapture()
            rect = window_rect(hwnd)
            width, height = rect[2] - rect[0], rect[3] - rect[1]
            full_primary = rect[0] == 0 and rect[1] == 0 and width == screen.width and height == screen.height
            if not full_primary:
                self.failed.emit(
                    f"游戏窗口不是占满主屏的无边框全屏（{width}x{height} @ {rect[0]},{rect[1]}；主屏 {screen.width}x{screen.height}）。未发送任何输入。"
                )
                return

            tactics = self._tactics_for(self.party_ids)
            cfg = _live_config(self.settings, tactics)
            reader = HudReader(
                screen.width,
                screen.height,
                prompt_cache_s=0.30,
                telegraph_config=LIVE_TELEGRAPH_CONFIG,
            )
            backend = InputBackend()
            controller = CombatController(backend, config=cfg, clock=time.monotonic)
            # P0 de-bounce for noisy VFX frames (督察的管制 22:50 run): a grey
            # portrait / active ring / HP bar can flicker for a single HUD
            # snapshot; raw readings stay in the log, decisions use stable ones.
            alive_debounce = LivenessDebounce(4, confirm_dead=3, confirm_alive=2)
            active_debounce = StableSlot(confirm_frames=3)
            last_hud_seq = 0
            poller = HotkeyPoller()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            log_path = self.log_dir / f"ui-run-{datetime.now().strftime('%Y%m%d-%H%M%S')}.jsonl"
            self._log_file = log_path.open("a", encoding="utf-8")
            self.session_start = time.monotonic()

            if self.record_frames:
                runs_root = evidence_dir / "runs"
                runs_root.mkdir(parents=True, exist_ok=True)
    # Keep only the 3 newest recorded debug runs so disk use stays bounded
    # (~50-70 MB per battle at ~4-5 fps 960x540 JPEG q65).
                old_runs = sorted(
                    (p for p in runs_root.glob("run-*") if p.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for stale in old_runs[3:]:
                    try:
                        shutil.rmtree(stale)
                    except Exception:
                        pass
                run_dir = runs_root / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                run_dir.mkdir(parents=True, exist_ok=True)

                def frame_writer() -> None:
                    idx = 0
                    while not rec_stop.is_set():
                        try:
                            item = rec_queue.get(timeout=0.2)
                        except queue.Empty:
                            continue
                        if item is None:
                            break
                        rec_t, small = item
                        try:
                            ok, buf = cv2.imencode(
                ".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 65]
                            )
                            if ok:
                                (run_dir / f"{idx:05d}_{rec_t:07.2f}s.jpg").write_bytes(
                                    buf.tobytes()
                                )
                                idx += 1
                                rec_stats["written"] += 1
                        except Exception:
                            rec_stats["errors"] += 1

                rec_thread = threading.Thread(
                    target=frame_writer, daemon=True, name="ui-frame-writer"
                )
                rec_thread.start()

            # Prefer DXGI capture: mss costs ~45 ms/frame at 2560x1440, dxcam
            # with a 120 Hz stream costs ~7-18 ms and never blocks the fast loop
            # behind the slow prompt/HP analysis.
            frame = None
            try:
                import dxcam  # type: ignore

                cam = dxcam.create(output_color="BGR")
                # 60 Hz is plenty for a 30 Hz decision loop; the old 120 Hz
                # DXGI stream doubled background frame churn for no benefit.
                cam.start(target_fps=60, video_mode=True)
                for _ in range(120):
                    frame = cam.get_latest_frame()
                    if frame is not None:
                        break
                    time.sleep(0.01)
                if frame is None:
                    raise RuntimeError("dxcam produced no frame")
            except Exception as exc:
                if cam is not None:
                    try:
                        cam.stop()
                    except Exception:
                        pass
                cam = None
                frame = screen.grab()
                self._write(
                    {
                        "t": 0.0,
                        "kind": "event",
                        "event": "capture_fallback",
                        "message": f"DXGI 不可用，回退 mss：{type(exc).__name__}",
                        "data": None,
                        "auto": False,
                        "state": "OFF",
                    }
                )

            initial = reader.analyze(frame)
            shared: dict[str, Any] = {
                "snap": initial,
                "hud_at": time.monotonic(),
                "seq": 0,
            }
            def hud_worker() -> None:
                while not stop_hud.is_set():
                    try:
                        f = inbox.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if f is None:
                        break
                    try:
                        snap = reader.analyze(f)
                        shared["snap"] = snap
                        shared["hud_at"] = time.monotonic()
                        shared["seq"] = int(shared["seq"]) + 1
                        try:
                            shared["boss"] = read_boss_status(f)
                        except Exception:
                            shared["boss"] = None
                    except Exception as exc:  # keep defensive loop alive
                        hud_errors.append(f"{type(exc).__name__}: {exc}")

            hud_t = threading.Thread(target=hud_worker, daemon=True, name="ui-hud-slow")
            hud_t.start()

            # Exact HP digits for the 37-64% band the pixel reader cannot
            # disambiguate.  Runs in its own thread (only on ambiguous frames,
            # ~2 Hz), so it never stalls the fast defense loop.  Falls back to
            # the conservative pixel low flag if OCR is unavailable/slow.
            def hp_ocr_worker() -> None:
                engine = RapidOcrEngine()
                # Warm up the ONNX session before the battle starts (the first
                # call loads models; doing it lazily during a low-HP moment
                # added ~1s latency in the 21:02 run).
                try:
                    engine.recognize_line(np.zeros((48, 240, 3), dtype=np.uint8))
                except Exception:
                    pass
                while not hp_stop.is_set():
                    try:
                        item = hp_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    if isinstance(item, tuple) and item and item[0] == "obj":
                        # Multi-enemy objective line ("击败所有敌人：x/3") on the
                        # same warm rec-only engine; keeps a separate ONNX
                        # session from being loaded.
                        _, obj_crop, obj_at = item
                        try:
                            parsed = parse_objective_count(engine.recognize_line(obj_crop))
                            if parsed is not None:
                                shared["objective"] = {
                                    "defeated": parsed[0],
                                    "total": parsed[1],
                                    "at": obj_at,
                                }
                        except Exception:
                            pass
                        continue
                    _, crop, slot, captured_at = item
                    try:
                        # Rec-only on a tight crop: ~11-15ms vs 0.55-1.0s for
                        # the full detect+recognise path.
                        text = engine.recognize_line(crop)
                        compact = text.replace(" ", "")
                        match = re.search(r"(\d{2,5})/(\d{2,5})", compact)
                        cur = mx = None
                        if match:
                            cur, mx = int(match.group(1)), int(match.group(2))
                        else:
                            # Rec-only sometimes drops the slash ("14772339").
                            # Split an even-length digit run in half and accept
                            # only if cur <= max (e.g. 1477/2339).
                            digits = re.sub(r"\D", "", compact)
                            if len(digits) in (6, 8, 10):
                                half = len(digits) // 2
                                a, b = int(digits[:half]), int(digits[half:])
                                if 0 < a <= b:
                                    cur, mx = a, b
                        if (
                            cur is not None
                            and mx is not None
                            and 0 < cur <= mx
                            and HP_OCR_PLAUSIBLE[0] <= cur / float(mx) <= HP_OCR_PLAUSIBLE[1]
                        ):
                            shared["hp_ocr"] = {
                                "frac": max(0.0, min(1.0, cur / float(mx))),
                                "cur": cur,
                                "max": mx,
                                "slot": slot,
                                "at": captured_at,
                            }
                    except Exception:
                        pass

            hp_thread = threading.Thread(
                target=hp_ocr_worker, daemon=True, name="ui-hp-ocr"
            )
            hp_thread.start()

            # Runtime party re-check runs in its own thread on downscaled
            # frames only while the player is in standby (never in the 30fps
            # combat loop).  Hough + template matching takes ~0.7-1.0s, so it
            # must not block capture/defense.
            def party_scan_worker() -> None:
                tracker = RuntimePartyTracker(
                    self.party_ids, min_confidence=RUNTIME_SPECIFIC_MIN
                )
                while not party_stop.is_set():
                    try:
                        item = party_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    try:
                        rec = self.party_observer.identify_party_frame(item)
                        snap_rt = tracker.observe(rec)
                        snap_rt["seq"] = int(shared.get("party_scan_seq", 0)) + 1
                        shared["party_scan_seq"] = snap_rt["seq"]
                        shared["runtime_party"] = snap_rt
                    except Exception as exc:
                        shared["party_scan_error"] = f"{type(exc).__name__}: {exc}"

            if self.auto_arm and self.party_observer is not None:
                party_thread = threading.Thread(
                    target=party_scan_worker, daemon=True, name="ui-party-recheck"
                )
                party_thread.start()

            self._write(
                {
                    "t": 0.0,
                    "kind": "session_start",
                    "mode": "ui two-tier fast30",
                    "fps_target": self.fps,
                    "auto_arm": self.auto_arm,
                    "continuous": self.auto_arm,
                    "story_skip_enabled": self.story_skip_enabled,
                    "runtime_specific_min": RUNTIME_SPECIFIC_MIN,
                    "party_ids": list(tactics.party_ids),
                    "tactics": tactics.summary(),
                    "config": {
                        "opening_slot": cfg.opening_slot,
                        "joint_switch_priority": list(cfg.joint_switch_priority),
                        "e_hold_slots": list(cfg.e_hold_slots),
                        "e_chain_by_slot": list(cfg.e_chain_by_slot),
                        "feys_slot": cfg.feys_slot,
                        "yellow_parry_hold_s": cfg.yellow_parry_hold_s,
                        "yellow_followup_taps": list(cfg.yellow_followup_taps),
                        "low_hp_hold_s": cfg.low_hp_hold_s,
                        "q_rising_edge_latch": cfg.q_rising_edge_latch,
                        "q_ready_hold_s": cfg.q_ready_hold_s,
                        "q_retry_s": cfg.q_retry_s,
                        "lock_reacquire": cfg.lock_reacquire,
                        "follow_extra_prompt": cfg.follow_extra_prompt,
                        "rotate_after_prompt_done": cfg.rotate_after_prompt_done,
                    },
                    "record_frames": self.record_frames,
                    "record_dir": str(run_dir) if run_dir is not None else "",
                }
            )
            self.update.emit(
                {
                    "worker": "live",
                    "connected": True,
                    "enabled": False,
                    "state": "OFF",
                    "auto_arm": self.auto_arm,
                    "story_skip_enabled": self.story_skip_enabled,
                    "status_line": (
                        "一键已就绪：切回游戏并进入战斗，检测到 HUD 自动开打；结束后继续待命 · F9 停止"
                        if self.auto_arm
                        else "F8 开启/关闭自动战斗 · F9 急停（游戏必须在前台）"
                    ),
                    "last_action": "—",
                    "log_path": str(log_path),
                    "party_ids": list(tactics.party_ids),
                    "tactics": tactics.summary(),
                }
            )
            self.event.emit(f"实时策略：{tactics.summary()}")

            interval = 1.0 / self.fps
            red_delay_s = 0.12
            red_short_pulse_s = 0.06
            red_start: float | None = None
            red_last = 0.0
            red_count = 0
            red_passed = False
            red_pulse_until = 0.0
            yellow_start: float | None = None
            yellow_last = 0.0
            yellow_count = 0
            last_state_log = 0.0
            last_hud = 0.0
            last_ui = 0.0
            last_snap = 0.0
            last_rec = 0.0
            last_hp_ocr_req = 0.0
            last_obj_ocr_req = 0.0
            last_auto_probe = 0.0
            last_party_probe = 0.0
            last_runtime_party_seq = 0
            last_window_check = 0.0
            auto_arm_not_before = 0.0
            story_enabled_prev = self.story_skip_enabled
            battle_active_since: float | None = None
            next_t = time.monotonic()

            while not self._stop.is_set() and not self.isInterruptionRequested():
                loop_now = time.monotonic()
                if loop_now - last_window_check >= 0.5:
                    last_window_check = loop_now
                    if not is_window(hwnd):
                        terminal_reason = "game_closed"
                        controller._stop(loop_now, "OFF", "游戏窗口已关闭，已释放全部输入")
                        for event in controller.drain_events():
                            self._handle_event(event, controller, evidence_dir, now=loop_now)
                        break
                toggle, emergency = poller.poll()
                if emergency:
                    controller.emergency_stop(loop_now)
                    terminal_reason = "emergency_stop"
                    for event in controller.drain_events():
                        self._handle_event(event, controller, evidence_dir, now=loop_now)
                    break
                elif toggle and self.auto_arm:
                    # In persistent one-click mode F9 / the Stop button own the
                    # session; F8 must not silently cancel the auto-arm watcher.
                    pass
                elif toggle:
                    if controller.enabled:
                        controller.toggle(loop_now)
                    elif foreground_window() == hwnd:
                        if self.party_provider is not None:
                            try:
                                fresh = list(self.party_provider())
                            except Exception:
                                fresh = []
                            if fresh and fresh != list(tactics.party_ids):
                                tactics = self._tactics_for(fresh)
                                controller.config = _live_config(self.settings, tactics)
                                self._write(
                                    {
                                        "t": round(loop_now - self.session_start, 3),
                                        "kind": "event",
                                        "event": "party_update",
                                        "message": tactics.summary(),
                                        "data": {"party_ids": list(tactics.party_ids)},
                                        "auto": False,
                                        "state": controller.state,
                                    }
                                )
                                self.event.emit(f"当前队伍已更新：{tactics.summary()}")
                        controller.toggle(loop_now)
                    else:
                        self.event.emit("F8 被忽略：游戏不在前台。请先切回游戏窗口。")
                for event in controller.drain_events():
                    self._handle_event(event, controller, evidence_dir, now=time.monotonic())

                # One-click persistent auto-arm: while idle, feed the HUD
                # thread probe frames only when the game is foreground.  Each
                # new battle HUD re-arms the controller; after ENDED /
                # FOCUS_LOST the watcher stays alive and waits again.  No
                # inputs are sent outside a real battle.  During standby the
                # lower-left wheel is re-checked off-thread (90% confidence
                # gate) so changed characters fall back to generic tactics.
                if not controller.enabled and self.auto_arm:
                    fg_now = foreground_window()
                    if fg_now != hwnd:
                        # Never arm on a stale snapshot from before focus loss.
                        shared["hud_at"] = 0.0
                        last_auto_probe = 0.0
                    elif loop_now - last_auto_probe >= 0.18:
                        last_auto_probe = loop_now
                        probe_frame = None
                        try:
                            probe_frame = (
                                cam.get_latest_frame() if cam is not None else screen.grab()
                            )
                        except Exception:
                            probe_frame = None
                        if probe_frame is not None:
                            self.last_frame = probe_frame
                            try:
                                if inbox.full():
                                    inbox.get_nowait()
                                inbox.put_nowait(probe_frame.copy())
                            except Exception:
                                pass
                            if (
                                party_thread is not None
                                and party_thread.is_alive()
                                and loop_now - last_party_probe >= PARTY_RECHECK_EVERY_S
                            ):
                                last_party_probe = loop_now
                                try:
                                    small_party = cv2.resize(
                                        probe_frame[..., :3],
                                        (1280, 720),
                                        interpolation=cv2.INTER_AREA,
                                    )
                                    if party_queue.full():
                                        party_queue.get_nowait()
                                    party_queue.put_nowait(small_party)
                                except Exception:
                                    pass
                    probe = shared.get("snap")
                    if (
                        probe is not None
                        and loop_now - float(shared.get("hud_at", 0.0)) <= 1.2
                        and probe.battle_visible
                        and fg_now == hwnd
                        and loop_now >= auto_arm_not_before
                    ):
                        controller.toggle(loop_now, source="一键作战")
                        self._write(
                            {
                                "t": round(loop_now - self.session_start, 3),
                                "kind": "event",
                                "event": "auto_arm",
                                "message": "检测到战斗 HUD：一键自动开战",
                                "auto": True,
                                "state": controller.state,
                            }
                        )
                        self.event.emit("检测到战斗 HUD：一键自动开战")

                # Apply a completed off-thread wheel re-check.  This can arrive
                # while the first battle is starting, so apply it at any time.
                seq_rt = int(shared.get("party_scan_seq", 0))
                if seq_rt != last_runtime_party_seq:
                    last_runtime_party_seq = seq_rt
                    rt = shared.get("runtime_party") or {}
                    if rt:
                        old_ids = list(tactics.party_ids)
                        tactics = self._tactics_for(rt.get("runtime_ids") or [])
                        controller.config = _live_config(self.settings, tactics)
                        controller._e_chain_left = 0
                        generic = [int(s) for s in rt.get("generic_slots", [])]
                        if rt.get("changed") or old_ids != list(tactics.party_ids):
                            generic_text = "、".join(
                                f"{s}号位" for s in generic
                            ) or "无"
                            message = (
                                f"战前复核：通用槽位 {generic_text} · {tactics.summary()}"
                            )
                            self._write(
                                {
                                    "t": round(loop_now - self.session_start, 3),
                                    "kind": "event",
                                    "event": "party_auto_recheck",
                                    "message": message,
                                    "data": {
                                        "runtime_ids": list(tactics.party_ids),
                                        "generic_slots": generic,
                                        "reasons": list(rt.get("reasons") or []),
                                        "confidence": list(rt.get("confidence") or []),
                                        "min_confidence": RUNTIME_SPECIFIC_MIN,
                                    },
                                    "auto": True,
                                    "state": controller.state,
                                }
                            )
                            self.event.emit(message)

                steps_enabled = controller.enabled
                snap = None
                if controller.enabled:
                    t0 = time.monotonic()
                    try:
                        if cam is not None:
                            f = cam.get_latest_frame()
                            if f is None:
                                time.sleep(0.002)
                                continue
                            frame = f
                        else:
                            frame = screen.grab()
                    except Exception as exc:
                        self.event.emit(f"抓帧异常：{type(exc).__name__}: {exc}")
                        time.sleep(0.02)
                        continue
                    self.last_frame = frame
                    t_cap = time.monotonic()
                    tele = analyze_telegraph(frame, LIVE_TELEGRAPH_CONFIG)
                    t_tele = time.monotonic()
                    now = time.monotonic()
                    boss_snap = shared.get("boss") or {}
                    hp_fill = boss_snap.get("hp_fill")
                    boss_fill_now = hp_fill
                    raw_cue = tele.cue
                    if raw_cue == "red":
                        if red_start is None:
                            red_start = now
                            red_count = 0
                            red_passed = False
                            red_pulse_until = 0.0
                        red_count += 1
                        red_last = now
                        if not red_passed and (now - red_start) >= red_delay_s:
                            red_passed = True
                        red_ok = red_passed
                    else:
                        if red_start is not None:
                            if not red_passed:
                                red_passed = True
                                red_pulse_until = now + max(0.033, red_short_pulse_s)
                            red_ok = now < red_pulse_until
                            if now - red_last > 0.35:
                                red_start = None
                                red_count = 0
                                red_passed = False
                                red_pulse_until = 0.0
                        else:
                            red_ok = False
                    if raw_cue == "yellow":
                        if yellow_start is None:
                            yellow_start = now
                            yellow_count = 0
                        yellow_count += 1
                        yellow_last = now
                        yellow_ok = yellow_count >= 1
                    else:
                        yellow_ok = False
                        if yellow_start is not None and now - yellow_last > 0.20:
                            yellow_start = None
                            yellow_count = 0
                    # Blue cross = interruptible strong-attack prompt (长刀
                    # 教学).  No hold-down delay: as soon as the calibrated
                    # blue cross is present, pass "blue" to the controller.
                    blue_ok = raw_cue == "blue"
                    effective_cue = (
                        "red"
                        if red_ok
                        else ("yellow" if yellow_ok else ("blue" if blue_ok else None))
                    )

                    # E skill button brightness: castable only when the icon is
                    # lit.  Without this the UI path pressed E on cooldown.
                    e_ready = read_e_button_ready(frame)
                    act = read_active_slot(frame)
                    act_slot = active_debounce.update(act["slot"])
                    t_fast = time.monotonic()
                    # Slow HUD snapshot from the dedicated thread; the fast
                    # fields are overlaid every loop (30 Hz) so defense/active
                    # state never waits for prompt matching.
                    snap = shared["snap"]
                    if snap is not None:
                        seq_now = int(shared.get("seq", 0))
                        if seq_now != last_hud_seq:
                            last_hud_seq = seq_now
                            alive_now = alive_debounce.update(
                                snap.alive,
                                visible=bool(snap.timer_visible or snap.street_visible),
                            )
                        else:
                            alive_now = alive_debounce.alive
                        q_warm = (
                            tactics.q_warm[act_slot - 1] if act_slot in (1, 2, 3, 4) else None
                        )
                        fast = dataclasses.replace(
                            snap,
                            q_ready=snap.q_ready
                            and not q_icon_is_background(snap.metrics, q_warm),
                            alive=alive_now,
                            attack_cue=effective_cue,
                            telegraph_observation=tele.observation,
                            telegraph_confidence=tele.confidence,
                            telegraph_detail=tele.to_dict(),
                            e_resource_ok=e_ready,
                            active_slot=act_slot,
                        )
                        raw_hp = float(fast.metrics.hp_fill_left_fraction)
                        hp_ocr = shared.get("hp_ocr")
                        if (
                            hp_ocr
                            and fast.active_slot == hp_ocr.get("slot")
                            and now - float(hp_ocr.get("at", 0.0)) <= 1.6
                        ):
                            frac = float(hp_ocr["frac"])
                            fast = dataclasses.replace(
                                fast,
                                hp_low=frac < LOW_HP_FRACTION,
                                hp_dead=frac < 0.01,
                                metrics=dataclasses.replace(
                                    fast.metrics, hp_fill_left_fraction=frac
                                ),
                            )
                        # Pixel reader cannot separate 37-64% (HP digits cover
                        # the fill edge).  Ask OCR for exact digits while in
                        # that band; the result is only applied to the slot
                        # that was active when the crop was captured.
                        if (
                            0.34 <= raw_hp <= 0.66
                            and fast.active_slot in (1, 2, 3, 4)
                            and now - last_hp_ocr_req >= 0.45
                        ):
                            last_hp_ocr_req = now
                            try:
                                if hp_queue.full():
                                    hp_queue.get_nowait()
                                hp_queue.put_nowait(
                                    ("hp",
                                        frame[1325:1380, 1180:1420].copy(),
                                        fast.active_slot,
                                        now,
                                    )
                                )
                            except Exception:
                                pass
                        # Multi-enemy progress: read "击败所有敌人：x/3" about
                        # once per second on the same warm OCR thread.  The top
                        # HP bar follows only the locked target, so the count is
                        # what lets us re-lock after a kill and report progress.
                        if (
                            (fast.timer_visible or fast.street_visible)
                            and now - last_obj_ocr_req >= 1.0
                        ):
                            last_obj_ocr_req = now
                            try:
                                if hp_queue.full():
                                    hp_queue.get_nowait()
                                hp_queue.put_nowait(
                                    ("obj", frame[345:390, 50:450].copy(), now)
                                )
                            except Exception:
                                pass
                        if tele.observation != self._last_obs:
                            self._last_obs = tele.observation
                            if tele.observation and tele.observation != "none":
                                info = describe_observation(
                                    tele.observation,
                                    center=(tele.to_dict() or {}).get("center"),
                                    confidence=tele.confidence,
                                    cue=effective_cue,
                                )
                                rec: dict[str, Any] = {
                                    "t": round(now - self.session_start, 2),
                                    "observation": tele.observation,
                                    "name": info.get("name", tele.observation),
                                    "action": info.get("short_action", ""),
                                    "tone": info.get("tone", "muted"),
                                    "center": info.get("center"),
                                }
                                if tele.observation == "attack_red":
                                    rec["dodge"] = info.get("dodge")
                                self.move_history.append(rec)
                        controller.step(now, fast, foreground_window() == hwnd)
                        t_ctrl = time.monotonic()
                        # Track the boss minimum only during a genuine ACTIVE
                        # fight, after the initial bar animation settles.  The
                        # 22:50 summary reported 0.6% because HUD_GAP/occluded
                        # frames read the absent bar as near zero.
                        if controller.state == "ACTIVE":
                            if battle_active_since is None:
                                battle_active_since = now
                                enemy_total = 0
                                enemy_defeated = 0
                                obj_last_defeated = 0
                            if (
                                now - battle_active_since >= 1.2
                                and isinstance(boss_fill_now, (int, float))
                                and 0.005 < float(boss_fill_now) <= 1.01
                            ):
                                boss_min_hp = (
                                    float(boss_fill_now)
                                    if boss_min_hp is None
                                    else min(boss_min_hp, float(boss_fill_now))
                                )
                            obj = shared.get("objective")
                            if obj and now - float(obj.get("at", 0.0)) <= 2.5:
                                ocr_total = int(obj.get("total", 0))
                                ocr_defeated = int(obj.get("defeated", 0))
                                if 1 <= ocr_total <= 8 and 0 <= ocr_defeated <= ocr_total:
                                    enemy_total = ocr_total
                                    enemy_defeated = ocr_defeated
                                    if ocr_total > 1:
                                        if enemy_defeated > obj_last_defeated:
                                            obj_last_defeated = enemy_defeated
                                            controller.note_enemy_defeated(
                                                now,
                                                defeated=enemy_defeated,
                                                total=enemy_total,
                                            )
                                            self._write(
                                                {
                                                    "t": round(now - self.session_start, 3),
                                                    "kind": "event",
                                                    "event": "enemy_down",
                                                    "message": f"击败敌人 {enemy_defeated}/{enemy_total}",
                                                    "auto": True,
                                                    "state": controller.state,
                                                }
                                            )
                                            self.event.emit(
                                                f"击败敌人 {enemy_defeated}/{enemy_total} → 等待自动切目标 / 必要时补锁"
                                            )
                                    else:
                                        # Single-target fight: clear any
                                        # transient multi-enemy misread.
                                        obj_last_defeated = 0
                        elif controller.state in (
                            "ENDED",
                            "OFF",
                            "FOCUS_LOST",
                            "EMERGENCY",
                        ):
                            battle_active_since = None
                        for event in controller.drain_events():
                            self._handle_event(event, controller, evidence_dir, now=now)
                        if now - last_snap >= 0.25:
                            last_snap = now
                            self._write(
                                {
                                    "t": round(now - self.session_start, 3),
                                    "kind": "snapshot",
                                    "state": controller.state,
                                    "auto": controller.enabled,
                                    "attack_cue": effective_cue,
                                    "observation": tele.observation,
                                    "prompt_left_hold": fast.prompt_left_hold,
                                    "prompt_left_tap": fast.prompt_left_tap,
                                    "prompt_right_tap": fast.prompt_right_tap,
                                    "prompt_right_hold": fast.prompt_right_hold,
                                    "prompt_signature": fast.prompt_signature,
                                    "locked": fast.locked,
                                    "hp_low": fast.hp_low,
                                    "timer_visible": fast.timer_visible,
                                    "hp": round(float(fast.metrics.hp_fill_left_fraction), 3),
                                    "alive": list(fast.alive),
                                    "alive_raw": list(snap.alive),
                                    "active": fast.active_slot,
                                    "active_raw": act.get("slot"),
                                    "active_margin": act.get("margin"),
                                    "e_ready": bool(e_ready),
                                    "q_ready": bool(fast.q_ready),
                                    "q_ready_raw": bool(snap.q_ready),
                                    "q_hue": round(float(snap.metrics.q_hue)),
                                    "held": str(getattr(controller, "_held_kind", None) or ""),
                                    "last_action": controller.last_action,
                                    "slot_hp": {
                                        str(k): round(float(v), 2)
                                        for k, v in getattr(controller, "_slot_hp", {}).items()
                                    },
                                    "boss_hp": boss_snap.get("hp_fill"),
                                    "boss_stun": boss_snap.get("stun_fill"),
                                    "enemy_defeated": enemy_defeated,
                                    "enemy_total": enemy_total,
                                    "hp_ocr": {
                                        "cur": hp_ocr.get("cur"),
                                        "max": hp_ocr.get("max"),
                                    }
                                    if hp_ocr and fast.active_slot == hp_ocr.get("slot")
                                    else None,
                                }
                            )
                        enabled_loops += 1
                        worst_loop = max(worst_loop, time.monotonic() - t0)
                        prof["capture"] += max(0.0, t_cap - t0)
                        prof["telegraph"] += max(0.0, t_tele - t_cap)
                        prof["fast_hud"] += max(0.0, t_fast - t_tele)
                        prof["controller"] += max(0.0, t_ctrl - t_fast)
                        prof["total"] += time.monotonic() - t0
                        prof_n += 1
                        if now - last_hud >= HUD_EVERY_S:
                            last_hud = now
                            try:
                                if inbox.full():
                                    inbox.get_nowait()
                                inbox.put_nowait(frame.copy())
                            except Exception:
                                pass
                        if (
                            self.record_frames
                            and run_dir is not None
                            and now - last_rec >= 0.22
                        ):
                            last_rec = now
                            try:
                                small = cv2.resize(
                                    frame, (960, 540), interpolation=cv2.INTER_AREA
                                )
                                try:
                                    rec_queue.put_nowait(
                                        (round(now - self.session_start, 2), small)
                                    )
                                except queue.Full:
                                    rec_stats["dropped"] += 1
                            except Exception:
                                rec_stats["errors"] += 1

                if self.auto_arm and steps_enabled and not controller.enabled:
                    # The controller stopped on its own (battle ended, HUD lost
                    # or focus lost).  Keep the worker alive, drop stale HUD
                    # snapshots and wait a short beat before the next probe.
                    auto_arm_not_before = time.monotonic() + 0.65
                    last_auto_probe = 0.0
                    last_party_probe = 0.0
                    shared["hud_at"] = 0.0
                    story_pilot.reset()

                if controller.enabled:
                    enabled_wall += max(0.0, time.monotonic() - t0)

                # Optional story skipping is live-toggled from the one-click
                # checkbox.  It never runs inside an ACTIVE battle; the story
                # overlay has its own skip icon away from all combat inputs.
                if self.story_skip_enabled != story_enabled_prev:
                    story_enabled_prev = self.story_skip_enabled
                    story_pilot.reset()
                    self._write(
                        {
                            "t": round(loop_now - self.session_start, 3),
                            "kind": "event",
                            "event": "story_skip_toggle",
                            "message": (
                                "剧情跳过：已启用（实时）"
                                if story_enabled_prev
                                else "剧情跳过：已禁用（实时停止点击）"
                            ),
                            "data": {"enabled": bool(story_enabled_prev)},
                            "auto": True,
                            "state": controller.state,
                        }
                    )
                    self.event.emit(
                        "剧情跳过：已启用（实时）"
                        if story_enabled_prev
                        else "剧情跳过：已禁用（实时停止点击）"
                    )
                story_now = time.monotonic()
                story_allowed = (
                    self.auto_arm
                    and self.story_skip_enabled
                    and controller.state != "ACTIVE"
                    and getattr(controller, "_held_kind", None) is None
                    and foreground_window() == hwnd
                    and self.last_frame is not None
                )
                if story_allowed and story_now - story_probe_at >= STORY_SKIP_PROBE_EVERY_S:
                    story_probe_at = story_now
                    try:
                        button = detect_story_skip_button(self.last_frame)
                        decision = story_pilot.update(story_now, button)
                    except Exception:
                        decision = None
                    if decision is not None:
                        try:
                            old_cursor = cursor_position()
                            backend.click(
                                decision.x,
                                decision.y,
                                button="left",
                                hold=0.045,
                            )
                            try:
                                move_cursor(*old_cursor)
                            except Exception:
                                pass
                            self._story_skip_clicks += 1
                            self.actions[decision.message] += 1
                            self._write(
                                {
                                    "t": round(story_now - self.session_start, 3),
                                    "kind": "event",
                                    "event": "story_skip",
                                    "message": decision.message,
                                    "data": {
                                        "kind": decision.kind,
                                        "x": decision.x,
                                        "y": decision.y,
                                        "score": decision.score,
                                    },
                                    "auto": True,
                                    "state": controller.state,
                                }
                            )
                            self.event.emit(
                                f"[{story_now - self.session_start:6.2f}s] {decision.message}"
                            )
                        except Exception as exc:
                            self.event.emit(
                                f"剧情跳过点击失败：{type(exc).__name__}: {exc}"
                            )
                elif not story_allowed:
                    story_pilot.reset()

                now_ui = time.monotonic()
                if now_ui - last_ui >= 0.12:
                    last_ui = now_ui
                    prompt_label = ""
                    live_snap = snap if snap is not None else shared.get("snap")
                    if live_snap is not None:
                        if live_snap.prompt_left_hold:
                            prompt_label = "长按左键"
                        elif live_snap.prompt_right_hold:
                            prompt_label = "长按右键"
                        elif live_snap.prompt_right_tap:
                            prompt_label = "右键短按"
                        elif live_snap.prompt_left_tap:
                            prompt_label = "左键短按"
                    self.update.emit(
                        {
                            "worker": "live",
                            "connected": True,
                            "enabled": controller.enabled,
                            "state": controller.state,
                            "auto_arm": self.auto_arm,
                            "story_skip_enabled": self.story_skip_enabled,
                            "story_skip_clicks": self._story_skip_clicks,
                            "status_line": controller.status_line(now_ui, snap),
                            "last_action": controller.last_action,
                            "attack_cue": snap.attack_cue if snap is not None else None,
                            "observation": snap.telegraph_observation if snap is not None else "none",
                            "prompt_label": prompt_label,
                            "hp_low": bool(snap.hp_low) if snap is not None else False,
                            "locked": bool(snap.locked) if snap is not None else False,
                            "timer_visible": bool(snap.timer_visible) if snap is not None else False,
                            "log_path": str(log_path),
                            "moves": list(self.move_history)[-8:],
                            "party_ids": list(tactics.party_ids),
                            "generic_slots": [
                                i + 1
                                for i, cid in enumerate(tactics.party_ids)
                                if not cid
                            ],
                            "tactics": tactics.summary(),
                            "party_reasons": (
                                list((shared.get("runtime_party") or {}).get("reasons") or [])
                            ),
                        }
                    )
                if not controller.enabled:
                    self._stop.wait(0.03)
                    next_t = time.monotonic()
                else:
                    next_t += interval
                    now2 = time.monotonic()
                    if next_t > now2:
                        time.sleep(min(0.01, next_t - now2))
                    elif now2 - next_t > 0.12:
                        next_t = now2

            if terminal_reason == "stopped":
                # While-loop exit without an emergency key: user pressed Stop,
                # closed the window, or Qt requested interruption.  Release and
                # report it like an explicit stop.
                terminal_reason = "manual_stop"
                try:
                    controller._stop(
                        time.monotonic(),
                        "OFF",
                        "用户手动停止：已释放全部输入",
                    )
                    for event in controller.drain_events():
                        self._handle_event(
                            event, controller, evidence_dir, now=time.monotonic()
                        )
                except Exception:
                    pass

            self.update.emit(
                {
                    "worker": "live",
                    "connected": False,
                    "enabled": False,
                    "state": controller.state,
                    "status_line": "后台助手已停止，所有输入已释放",
                    "last_action": controller.last_action,
                }
            )
        except Exception as exc:
            self.failed.emit(f"后台助手出错：{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}")
        finally:
            party_stop.set()
            try:
                party_queue.put_nowait(None)
            except Exception:
                pass
            if party_thread is not None and party_thread.is_alive():
                party_thread.join(timeout=1.5)
            stop_hud.set()
            hp_stop.set()
            try:
                hp_queue.put_nowait(None)
            except Exception:
                pass
            if hp_thread is not None and hp_thread.is_alive():
                hp_thread.join(timeout=1.5)
            rec_stop.set()
            try:
                rec_queue.put_nowait(None)
            except Exception:
                pass
            if rec_thread is not None and rec_thread.is_alive():
                rec_thread.join(timeout=1.5)
            try:
                inbox.put_nowait(None)
            except Exception:
                pass
            if hud_t is not None and hud_t.is_alive():
                hud_t.join(timeout=1.0)
            if backend is not None:
                try:
                    backend.release_all()
                except Exception:
                    pass
            if cam is not None:
                try:
                    cam.stop()
                except Exception:
                    pass
            if screen is not None:
                try:
                    screen.close()
                except Exception:
                    pass
            if self._log_file is not None:
                try:
                    self._write(
                        {
                            "t": round(time.monotonic() - self.session_start, 3),
                            "kind": "summary",
                            "mode": "ui two-tier fast30",
                            "fps_target": self.fps,
                            "continuous": self.auto_arm,
                            "terminal_reason": terminal_reason,
                            "battle_starts": self._battle_starts,
                            "story_skip_enabled": self.story_skip_enabled,
                            "story_skip_clicks": self._story_skip_clicks,
                            "enabled_loops": enabled_loops,
                            "enabled_seconds": round(enabled_wall, 2),
                            "effective_fps": round(enabled_loops / max(0.001, enabled_wall), 1),
                            "worst_loop_s": round(worst_loop, 3),
                            "loop_profile_ms": {
                                key: round(1000.0 * value / max(1, prof_n), 2)
                                for key, value in prof.items()
                            },
                            "hud_errors": hud_errors[:5],
                            "party_ids": list(tactics.party_ids) if tactics else [],
                            "tactics": tactics.summary() if tactics else "",
                            "runtime_party": shared.get("runtime_party") if shared else None,
                            "boss_min_hp": round(boss_min_hp, 3) if boss_min_hp is not None else None,
                            "enemy_defeated": enemy_defeated,
                            "enemy_total": enemy_total,
                            "record_dir": str(run_dir) if run_dir is not None else "",
                            "recorded_frames": rec_stats,
                            "actions": dict(sorted(self.actions.items(), key=lambda item: (-item[1], item[0]))),
                        }
                    )
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None
            self.finished_clean.emit()

    def _handle_event(self, event, controller: CombatController, evidence_dir: Path, *, now: float) -> None:
        t = now - self.session_start
        if event.kind == "battle_start":
            self._battle_starts += 1
        self._write(
            {
                "t": round(t, 3),
                "kind": "event",
                "event": event.kind,
                "message": event.message,
                "data": event.data,
                "auto": controller.enabled,
                "state": controller.state,
            }
        )
        if event.kind == "action":
            self.actions[event.message] += 1
        self.event.emit(f"[{t:6.2f}s] {event.message}")
        if (
            self.record_frames
            and event.kind in ("hud_gap", "battle_end")
            and self.last_frame is not None
        ):
            try:
                import cv2

                evidence_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(evidence_dir / f"{t:07.2f}-{event.kind}.jpg"), self.last_frame)
            except Exception:
                pass
