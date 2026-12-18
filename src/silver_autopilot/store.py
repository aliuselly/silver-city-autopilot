"""Portable JSON state, uploads, analysis records and saved plans."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .app_paths import AppPaths


DEFAULT_STATE: dict[str, Any] = {
    "parties": {"1": "feisi", "2": "moge", "3": "afu", "4": "bianqin"},
    "scenario": "boss",
    "settings": {
        "telegraph_mode": "semantic",
        "suppress_boss_states": True,
        "follow_prompts": True,
        "prompt_hold_s": 0.75,
        "yellow_parry_hold_s": 0.14,
        "blue_cue_action": "off",
        # One-click persistent session default: auto-skip story scenes.  The
        # home checkbox toggles this live; missing in old state => enabled.
        "auto_skip_story": True,
        # Development-only replay frames; shipped app records no screenshots.
        "record_battle_frames": False,
    },
    "last_analysis_id": None,
    "last_plan_id": None,
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_slug(text: str, fallback: str = "upload") -> str:
    text = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", Path(text).stem, flags=re.UNICODE).strip("-. ")
    return (text or fallback)[:48]


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class AppStore:
    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths
        self.paths.ensure()
        self.state: dict[str, Any] = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        loaded = _read_json(self.paths.state_file, {})
        state = json.loads(json.dumps(DEFAULT_STATE))
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if key == "parties" and isinstance(value, dict):
                    state["parties"].update(value)
                elif key == "settings" and isinstance(value, dict):
                    state["settings"].update(value)
                else:
                    state[key] = value
        return state

    def save_state(self) -> None:
        self.state["updated_at"] = _now()
        _write_json(self.paths.state_file, self.state)

    def update_state(self, **changes: Any) -> None:
        self.state.update(changes)
        self.save_state()

    def party_ids(self) -> list[str | None]:
        parties = self.state.get("parties", {})
        return [parties.get(str(slot)) for slot in (1, 2, 3, 4)]

    def set_party(self, slot: int, character_id: str | None) -> None:
        if slot not in (1, 2, 3, 4):
            raise ValueError("slot must be 1..4")
        parties = self.state.setdefault("parties", {})
        if character_id:
            parties[str(slot)] = character_id
        else:
            parties.pop(str(slot), None)
        self.save_state()

    def set_party_ids(self, ids: list[str | None]) -> None:
        if len(ids) != 4:
            raise ValueError("party must contain four slots")
        self.state["parties"] = {str(i + 1): cid for i, cid in enumerate(ids) if cid}
        self.save_state()

    # ----------------------------------------------------------------- uploads
    def save_upload(self, source: str | Path) -> Path:
        """Copy a user-selected image into ``data/uploads``.

        If the file is already inside the uploads folder it is reused as-is.
        The function never writes next to the original selection.
        """

        src = Path(source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(str(src))
        try:
            src.relative_to(self.paths.uploads.resolve())
            return src
        except ValueError:
            pass
        digest = src.read_bytes()[:65536]
        import hashlib

        short = hashlib.sha256(digest).hexdigest()[:8]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest = self.paths.uploads / f"{stamp}-{short}-{_safe_slug(src.name)}{src.suffix.lower() or '.png'}"
        shutil.copy2(src, dest)
        return dest

    def import_bundled_sample(self, name: str) -> Path | None:
        """Copy one of the bundled sanitized demo images into uploads."""

        from .knowledge import asset_dir

        safe = Path(name).name
        candidate = asset_dir("samples", safe)
        if not candidate.is_file():
            return None
        try:
            return self.save_upload(candidate)
        except OSError:
            return None

    # ---------------------------------------------------------------- analysis
    def save_analysis(self, record: dict[str, Any]) -> dict[str, Any]:
        analysis_id = record.get("id") or f"an-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        record = dict(record)
        record["id"] = analysis_id
        record["saved_at"] = _now()
        _write_json(self.paths.analyses / f"{analysis_id}.json", record)
        self.state["last_analysis_id"] = analysis_id
        self.save_state()
        return record

    def list_analyses(self, limit: int = 20) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.paths.analyses.glob("an-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            data = _read_json(path, {})
            if isinstance(data, dict) and data.get("id"):
                rows.append(data)
        return rows

    def load_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", analysis_id or ""):
            return None
        data = _read_json(self.paths.analyses / f"{analysis_id}.json", None)
        return data if isinstance(data, dict) else None

    # ------------------------------------------------------------------- plans
    def save_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        plan_id = plan.get("id") or f"plan-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5]}"
        plan = dict(plan)
        plan["id"] = plan_id
        plan["saved_at"] = _now()
        _write_json(self.paths.plans / f"{plan_id}.json", plan)
        self.state["last_plan_id"] = plan_id
        self.save_state()
        return plan

    def list_plans(self, limit: int = 20) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.paths.plans.glob("plan-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
            data = _read_json(path, {})
            if isinstance(data, dict) and data.get("id"):
                rows.append(data)
        return rows

    def export_path(self, stem: str, suffix: str = ".md") -> Path:
        safe = _safe_slug(stem, "export")
        return self.paths.exports / f"{safe}{suffix}"

    def write_export(self, stem: str, content: str, suffix: str = ".md") -> Path:
        path = self.export_path(stem, suffix)
        path.write_text(content, encoding="utf-8")
        return path
