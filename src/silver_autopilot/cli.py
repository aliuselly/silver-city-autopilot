"""Command line entry point for Silver City Autopilot."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import cv2

from .capture import ScreenCapture
from .controller import CombatController, ControllerConfig, ControllerEvent
from .hud import HudReader, HudSnapshot
from .overlay import StatusOverlay
from .win32_input import (
    HotkeyPoller,
    InputBackend,
    enable_dpi_awareness,
    find_window_by_title,
    focus_window,
    foreground_window,
    window_rect,
)


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _configure_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class SessionLog:
    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = log_dir / f"run-{stamp}.jsonl"
        self._file: TextIO = self.path.open("a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        record.setdefault("wall_time", _now_iso())
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def _snapshot_record(snapshot: HudSnapshot, t: float) -> dict[str, Any]:
    metrics = snapshot.metrics
    return {
        "t": round(t, 3),
        "kind": "snapshot",
        "timer_visible": snapshot.timer_visible,
        "street_visible": snapshot.street_visible,
        "battle_visible": snapshot.battle_visible,
        "locked": snapshot.locked,
        "extra_prompt": snapshot.extra_prompt,
        "reaction_ready": snapshot.reaction_ready,
        "q_ready": snapshot.q_ready,
        "hp_low": snapshot.hp_low,
        "hp_dead": snapshot.hp_dead,
        "execute_prompt": snapshot.execute_prompt,
        "attack_cue": snapshot.attack_cue,
        "telegraph_observation": snapshot.telegraph_observation,
        "telegraph_confidence": round(snapshot.telegraph_confidence, 3),
        "prompt_left_hold": snapshot.prompt_left_hold,
        "prompt_left_tap": snapshot.prompt_left_tap,
        "prompt_right_tap": snapshot.prompt_right_tap,
        "prompt_right_hold": snapshot.prompt_right_hold,
        "highlighted_combo": snapshot.highlighted_combo,
        "prompt_signature": snapshot.prompt_signature,
        "alive": list(snapshot.alive),
        "timer_bright": round(metrics.timer_bright_fraction, 4),
        "timer_dark": round(metrics.timer_dark_fraction, 4),
        "timer_digit_count": metrics.timer_digit_count,
        "timer_digit_span": metrics.timer_digit_span,
        "reaction_gold": round(metrics.reaction_gold_fraction, 4),
        "q_inner": round(metrics.q_inner_fraction, 4),
        "q_ring": round(metrics.q_ring_fraction, 4),
        "hp_white_left": round(metrics.hp_white_left_fraction, 4),
        "hp_fill_left": round(metrics.hp_fill_left_fraction, 4),
        "execute_score": round(metrics.execute_score, 4),
        "red_energy": round(metrics.red_energy, 3),
        "yellow_energy": round(metrics.yellow_energy, 3),
        "objective_score": round(metrics.objective_score, 3),
        "lock_score": round(metrics.lock_score, 3),
        "prompt_score": round(metrics.prompt_score, 3),
        "portrait_saturation": [round(x, 1) for x in metrics.portrait_saturation],
    }


def _tone(controller: CombatController) -> str:
    if controller.state == "EMERGENCY":
        return "emergency"
    if not controller.enabled:
        if controller.state in ("ENDED", "DEFEATED"):
            return "ended"
        if controller.state in ("FOCUS_LOST", "ERROR"):
            return "warn"
        return "off"
    if controller.state in ("HUD_GAP", "HUD_OCCLUDED"):
        return "warn"
    if controller.state == "WAITING":
        return "waiting"
    return "active"


def run(args: argparse.Namespace) -> int:
    _configure_stdout()
    enable_dpi_awareness()

    hwnd = args.hwnd or find_window_by_title("SilverPalace")
    if not hwnd:
        print("找不到 SilverPalace 游戏窗口。请先打开游戏；或用 --hwnd 指定窗口句柄。", file=sys.stderr)
        return 2

    log_dir = args.log_dir or (Path.cwd() / "logs")
    log = SessionLog(log_dir)
    backend = InputBackend()
    controller = CombatController(backend, config=ControllerConfig(), clock=time.monotonic)
    overlay: StatusOverlay | None = None
    screen: ScreenCapture | None = None
    actions: Counter[str] = Counter()
    session_start = time.monotonic()
    last_snapshot_at = 0.0
    last_console_status_at = 0.0
    last_overlay_at = 0.0
    last_frame = None
    evidence_dir: Path | None = args.evidence_dir
    finish_after_battle = False
    exit_code = 0

    def console(line: str) -> None:
        print(line, flush=True)

    def write_event(now: float, event: ControllerEvent) -> None:
        nonlocal last_overlay_at, finish_after_battle
        t = now - session_start
        log.write(
            {
                "t": round(t, 3),
                "kind": "event",
                "event": event.kind,
                "message": event.message,
                "auto": controller.enabled,
                "state": controller.state,
            }
        )
        console(f"[{t:7.2f}s] {event.message}")
        if evidence_dir is not None and last_frame is not None and event.kind in ("hud_gap", "battle_end"):
            evidence_dir.mkdir(parents=True, exist_ok=True)
            evidence_path = evidence_dir / f"{t:07.2f}-{event.kind}.jpg"
            cv2.imwrite(str(evidence_path), last_frame)
        if event.kind == "action":
            actions[event.message] += 1
        if args.exit_after_battle and event.kind == "battle_end":
            finish_after_battle = True
        last_overlay_at = 0.0
        _refresh_overlay(now, force=True)

    def _refresh_overlay(now: float, *, force: bool = False) -> None:
        nonlocal last_overlay_at
        if overlay is None:
            return
        if not force and now - last_overlay_at < 0.085:
            return
        last_overlay_at = now
        line = controller.status_line(now, last_snapshot)
        if not controller.enabled and controller.state == "WAITING":
            line = "AUTO:ON  等待战斗 HUD（F8 关闭）"
        overlay.set(line, _tone(controller))

    last_snapshot: HudSnapshot | None = None

    try:
        screen = ScreenCapture()
        rect = window_rect(hwnd)
        width, height = rect[2] - rect[0], rect[3] - rect[1]
        full_primary = rect[0] == 0 and rect[1] == 0 and width == screen.width and height == screen.height
        if not full_primary:
            console(
                f"窗口不是占满主屏的无边框全屏：窗口 {width}x{height} @ {rect[0]},{rect[1]}；"
                f"主屏 {screen.width}x{screen.height}。未发送任何输入，也未修改画面设置。"
            )
            return 2
        reader = HudReader(screen.width, screen.height)
        game_had_focus = foreground_window() == hwnd
        overlay = StatusOverlay(screen.width, screen.height, enabled=not args.no_overlay)
        if overlay.available:
            # Creating a Tk window can briefly activate it; return focus to the
            # game only if the game owned the foreground just before creation.
            if game_had_focus and foreground_window() != hwnd:
                focus_window(hwnd)

        console("Silver City Autopilot · 战斗内辅助")
        console(f"窗口 hwnd={hwnd}  主屏 {screen.width}x{screen.height}  管理员={_is_admin()}")
        console(f"日志 {log.path}")
        console("F8 开启/关闭 · F9 急停（释放全部输入）· Ctrl+C 退出")
        if not _is_admin():
            console("提示：当前进程不是管理员；游戏若为高完整性进程，Windows 可能拦截模拟输入。")
        console("边界：仅屏幕识别 + 标准键鼠输入；不改游戏设置、不改配队、不读内存。")
        if not args.no_overlay and overlay is not None and not overlay.available:
            console("提示：状态浮窗不可用，已回退到控制台与日志状态提示。")
        _refresh_overlay(time.monotonic(), force=True)

        poller = HotkeyPoller()
        next_frame_at = time.monotonic()
        frame_interval = 1.0 / max(1.0, args.fps)
        last_state_log_at = 0.0
        while True:
            loop_now = time.monotonic()
            if args.duration and loop_now - session_start >= args.duration:
                console(f"达到 --duration {args.duration:g}s，退出。")
                break
            if finish_after_battle:
                console("战斗已结束并自动停手，按 --exit-after-battle 退出。")
                break

            if not controller.enabled:
                # While idle only hotkeys matter; sleep briefly so an idle
                # helper uses negligible CPU and still reacts quickly to F8.
                next_frame_at = 0.0

            toggle, stop = poller.poll()
            if stop:
                controller.emergency_stop(loop_now)
            elif toggle:
                if controller.enabled:
                    controller.toggle(loop_now)
                elif foreground_window() == hwnd:
                    controller.toggle(loop_now)
                else:
                    msg = "F8 被忽略：游戏不在前台。请先切回游戏窗口。"
                    log.write({"t": round(loop_now - session_start, 3), "kind": "event", "event": "warn", "message": msg})
                    console(msg)
                    _refresh_overlay(loop_now, force=True)

            for event in controller.drain_events():
                write_event(time.monotonic(), event)

            if controller.enabled:
                if next_frame_at and loop_now < next_frame_at:
                    time.sleep(min(0.008, max(0.0, next_frame_at - loop_now)))
                    toggle2, stop2 = poller.poll()
                    if stop2:
                        controller.emergency_stop(time.monotonic())
                        for event in controller.drain_events():
                            write_event(time.monotonic(), event)
                        continue
                    if toggle2:
                        controller.toggle(time.monotonic())
                        for event in controller.drain_events():
                            write_event(time.monotonic(), event)
                        continue
                    if controller.enabled:
                        continue

                frame_started = time.monotonic()
                frame = screen.grab()
                last_frame = frame
                snapshot = reader.analyze(frame)
                now = time.monotonic()
                last_snapshot = snapshot
                foreground_ok = foreground_window() == hwnd
                controller.step(now, snapshot, foreground_ok)
                for event in controller.drain_events():
                    write_event(now, event)

                if now - last_state_log_at >= 0.25:
                    last_state_log_at = now
                    record = _snapshot_record(snapshot, now - session_start)
                    record["auto"] = controller.enabled
                    record["state"] = controller.state
                    log.write(record)

                if now - last_console_status_at >= 1.0 and controller.enabled:
                    last_console_status_at = now
                    console(f"[{now - session_start:7.2f}s] {controller.status_line(now, snapshot)}")

                _refresh_overlay(time.monotonic())
                if controller.enabled:
                    next_frame_at = frame_started + frame_interval
                else:
                    next_frame_at = 0.0
            else:
                _refresh_overlay(time.monotonic())
                time.sleep(0.010)

    except KeyboardInterrupt:
        console("\n收到 Ctrl+C，正在释放全部输入并退出…")
    except Exception as exc:
        exit_code = 1
        console(f"运行出错：{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        try:
            backend.release_all()
        except Exception:
            pass
        if screen is not None:
            try:
                screen.close()
            except Exception:
                pass
        summary = dict(sorted(actions.items(), key=lambda item: (-item[1], item[0])))
        log.write({"t": round(time.monotonic() - session_start, 3), "kind": "summary", "actions": summary})
        log.close()
        if overlay is not None:
            overlay.close()
        if summary:
            console("动作计数：" + "，".join(f"{name}×{count}" for name, count in summary.items()))
        console(f"日志已保存：{log.path}")
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
    return exit_code


def diagnose(args: argparse.Namespace) -> int:
    _configure_stdout()
    enable_dpi_awareness()
    if args.image:
        frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"无法读取图片：{args.image}", file=sys.stderr)
            return 2
    else:
        if not args.hwnd and foreground_window() == 0:
            print("没有可捕获的桌面。", file=sys.stderr)
            return 2
        with ScreenCapture() as screen:
            frame = screen.grab()
    reader = HudReader(frame.shape[1], frame.shape[0])
    started = time.perf_counter()
    snapshot = reader.analyze(frame)
    elapsed_ms = (time.perf_counter() - started) * 1000
    metrics = snapshot.metrics
    payload = {
        "frame": f"{frame.shape[1]}x{frame.shape[0]}",
        "analyze_ms": round(elapsed_ms, 2),
        "timer_visible": snapshot.timer_visible,
        "street_visible": snapshot.street_visible,
        "battle_visible": snapshot.battle_visible,
        "locked": snapshot.locked,
        "extra_prompt": snapshot.extra_prompt,
        "reaction_ready": snapshot.reaction_ready,
        "q_ready": snapshot.q_ready,
        "hp_low": snapshot.hp_low,
        "hp_dead": snapshot.hp_dead,
        "execute_prompt": snapshot.execute_prompt,
        "attack_cue": snapshot.attack_cue,
        "telegraph_observation": snapshot.telegraph_observation,
        "telegraph_confidence": round(snapshot.telegraph_confidence, 3),
        "telegraph": snapshot.telegraph_detail,
        "prompts": snapshot.prompt_detail,
        "alive_slots": snapshot.alive_slots(),
        "metrics": {
            "timer_bright_fraction": round(metrics.timer_bright_fraction, 4),
            "timer_dark_fraction": round(metrics.timer_dark_fraction, 4),
            "timer_gray_std": round(metrics.timer_gray_std, 2),
            "timer_digit_count": metrics.timer_digit_count,
            "timer_digit_span": metrics.timer_digit_span,
            "reaction_gold_fraction": round(metrics.reaction_gold_fraction, 4),
            "reaction_saturation": round(metrics.reaction_saturation, 2),
            "q_inner_fraction": round(metrics.q_inner_fraction, 4),
            "q_ring_fraction": round(metrics.q_ring_fraction, 4),
            "hp_white_left_fraction": round(metrics.hp_white_left_fraction, 4),
            "hp_fill_left_fraction": round(metrics.hp_fill_left_fraction, 4),
            "hp_red_left_fraction": round(metrics.hp_red_left_fraction, 4),
            "portrait_saturation": [round(x, 2) for x in metrics.portrait_saturation],
            "execute_score": round(metrics.execute_score, 4),
            "red_energy": round(metrics.red_energy, 3),
            "yellow_energy": round(metrics.yellow_energy, 3),
            "objective_score": round(metrics.objective_score, 3),
            "lock_score": round(metrics.lock_score, 3),
            "prompt_score": round(metrics.prompt_score, 3),
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="silver-autopilot", description="白银之城外部视觉自动战斗（战斗内）")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="启动自动战斗（默认命令）")
    run_parser.add_argument("--hwnd", type=lambda value: int(value, 0), default=None)
    run_parser.add_argument("--duration", type=float, default=None, help="最长运行秒数；默认不限")
    run_parser.add_argument("--fps", type=float, default=20.0, help="HUD 分析帧率上限，默认 20")
    run_parser.add_argument("--no-overlay", action="store_true", help="不创建顶部状态浮窗，仅控制台/日志")
    run_parser.add_argument("--log-dir", type=Path, default=None, help="日志目录，默认 ./logs")
    run_parser.add_argument("--evidence-dir", type=Path, default=None, help="可选：保存 HUD 消失瞬间的本地截图")
    run_parser.add_argument("--exit-after-battle", action="store_true", help="一场战斗自动结束后退出")
    run_parser.set_defaults(func=run)

    diag = sub.add_parser("diagnose", help="只读分析一帧 HUD，不发送输入")
    diag.add_argument("--image", type=Path, default=None)
    diag.add_argument("--hwnd", type=lambda value: int(value, 0), default=None)
    diag.set_defaults(func=diagnose)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Convenience: `uv run silver-autopilot --duration 30` means `run ...`.
    if raw and raw[0] not in ("run", "diagnose", "-h", "--help"):
        raw = ["run", *raw]
    parser = build_parser()
    args = parser.parse_args(raw)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
