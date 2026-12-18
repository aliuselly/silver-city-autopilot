"""Desktop entry point for Silver Tactics (Silver City Autopilot UI)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _self_test() -> int:
    """Headless packaged-build smoke test (also runnable from source).

    Writes only to ``<portable data>/selftest.json`` and exercises bundled
    assets, RapidOCR, portrait matching and the planner.  Useful for verifying
    a frozen build without interacting with the desktop.
    """

    from .analysis import AnalysisService
    from .app_paths import AppPaths
    from .combos import build_combo_guide
    from .knowledge import CharacterLibrary, asset_dir
    from .planner import build_plan, plan_to_markdown
    from .store import AppStore

    paths = AppPaths.discover()
    paths.ensure()
    store = AppStore(paths)
    library = CharacterLibrary(paths)
    service = AnalysisService(library)
    out: dict = {"ok": False, "frozen": bool(getattr(sys, "frozen", False)), "root": str(paths.root), "data": str(paths.data)}
    try:
        boss = service.analyze_path(asset_dir("samples", "boss_golden_cross.jpg"))
        out["boss"] = {
            "scene": boss.get("scene"),
            "observation": (boss.get("telegraph") or {}).get("observation"),
            "cue": (boss.get("telegraph") or {}).get("cue"),
            "party": [p.get("name") for p in boss.get("party", [])],
        }
        tutorial = service.analyze_path(asset_dir("samples", "feisi_tutorial.jpg"))
        out["tutorial"] = {
            "scene": tutorial.get("scene"),
            "character": (tutorial.get("tutorial") or {}).get("character_id"),
            "steps": len((tutorial.get("tutorial") or {}).get("steps", [])),
        }
        plan = build_plan(store.party_ids(), library, scenario="boss")
        expected_names = [
            (library.get(cid) or {}).get("name", "空位") if cid else "空位"
            for cid in store.party_ids()
        ]
        out["planner"] = {
            "title": plan.get("title"),
            "confidence": plan.get("confidence"),
            "slots": [s.get("name") for s in plan.get("slots", [])],
            "markdown_chars": len(plan_to_markdown(plan)),
        }
        combo_guide = build_combo_guide(store.party_ids(), library, scenario="boss")
        out["combos"] = {
            "recommended_id": combo_guide.get("recommended_id"),
            "plan_count": len(combo_guide.get("team_plans", [])),
            "characters": [c.get("name") for c in combo_guide.get("character_cards", [])],
            "advice_count": len(combo_guide.get("dsh_advice", [])),
        }
        out["expected_party_names"] = expected_names
        out["story_skip_assets"] = all(
            asset_dir("story", filename).is_file()
            for filename in ("skip_button.png", "skip_confirm.png")
        )
        out["ok"] = bool(
            out["boss"].get("observation") == "attack_yellow"
            and out["boss"].get("cue") == "yellow"
            and out["boss"].get("party") == ["菲斯", "摩戈", "阿芙", "边沁"]
            and out["tutorial"].get("character") == "feisi"
            and out["tutorial"].get("steps", 0) >= 2
            and out["planner"].get("slots") == expected_names
            and out["combos"].get("recommended_id") == "A"
            and out["combos"].get("plan_count") == 4
            and out["combos"].get("characters") == expected_names
            and out["story_skip_assets"]
        )
    except Exception as exc:
        import traceback

        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
    target = paths.data / "selftest.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0 if out["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--self-test" in raw_args:
        return _self_test()
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
    except Exception as exc:  # shown in console for dev; exe is windowed
        print(f"缺少桌面依赖（请运行 uv sync --group ui）：{exc}", file=sys.stderr)
        return 2
    from .analysis import AnalysisService
    from .app_paths import AppPaths
    from .knowledge import CharacterLibrary
    from .store import AppStore
    from .ui import theme as T
    from .ui.main_window import MainWindow

    app = QApplication([sys.argv[0], *raw_args])
    app.setApplicationName("Silver Tactics")
    app.setApplicationDisplayName("白银战术台")
    app.setOrganizationName("SilverCityAutopilot")
    T.apply_theme(app)
    paths = AppPaths.discover()
    paths.ensure()
    store = AppStore(paths)
    library = CharacterLibrary(paths)
    service = AnalysisService(library)
    window = MainWindow(paths, store, library, service)
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
