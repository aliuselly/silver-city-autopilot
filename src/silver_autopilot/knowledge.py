"""Bundled knowledge base + user edits for characters and guides.

The built-in data is packaged with the application.  Uploads and edits are
stored in the portable ``data/`` folder only; they never overwrite bundled
files.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from datetime import datetime
from importlib.resources import files
from pathlib import Path
from typing import Any

from .app_paths import AppPaths


def asset_dir(*parts: str) -> Path:
    """Return a filesystem path inside the bundled ``assets`` tree.

    ``importlib.resources`` works for a normal install and for a PyInstaller
    onedir build (where assets are collected under ``silver_autopilot/assets``).
    """

    path = Path(str(files("silver_autopilot").joinpath("assets")))
    return path.joinpath(*parts)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def builtin_characters() -> list[dict[str, Any]]:
    return copy.deepcopy(_load_json(asset_dir("knowledge", "characters.json"))["characters"])


def builtin_sources() -> list[dict[str, Any]]:
    return copy.deepcopy(_load_json(asset_dir("knowledge", "sources.json"))["sources"])


def builtin_principles() -> dict[str, Any]:
    return copy.deepcopy(_load_json(asset_dir("knowledge", "principles.json")))


def _clean_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize editable character steps while preserving rich metadata."""

    cleaned: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(steps, start=1):
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("title", "")).strip()
        detail = str(raw.get("detail", "")).strip()
        if not title and not detail:
            continue
        key = re.sub(r"\s+", "", f"{title}|{detail}").lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            {
                "order": index,
                "title": title or f"步骤 {index}",
                "input": str(raw.get("input", "")).strip(),
                "detail": detail,
                "tags": [str(tag) for tag in raw.get("tags", []) if str(tag).strip()],
                "source_id": str(raw.get("source_id", "user_upload")),
                "confidence": str(raw.get("confidence", "medium")),
                "origin": str(raw.get("origin", "")),
            }
        )
    return cleaned


@dataclass
class CharacterLibrary:
    """Merge immutable bundled cards with editable portable user overrides."""

    paths: AppPaths
    _builtin: list[dict[str, Any]] | None = None
    _overrides: dict[str, dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self._builtin = builtin_characters()
        raw: dict[str, Any] = {}
        if self.paths.user_characters_file.exists():
            try:
                raw = json.loads(self.paths.user_characters_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = {}
        self._overrides = raw.get("overrides", {}) if isinstance(raw, dict) else {}
        if not isinstance(self._overrides, dict):
            self._overrides = {}

    def reload(self) -> None:
        self.__post_init__()

    def reload_builtin(self) -> None:
        """Reload bundled data (useful in tests and after edits in dev)."""
        self.__post_init__()

    def _merge(self, base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        merged = copy.deepcopy(base)
        for key, value in override.items():
            if key in {"steps", "tips", "missing"} and isinstance(value, list):
                merged[key] = copy.deepcopy(value)
            elif key == "source_ids" and isinstance(value, list):
                merged[key] = list(dict.fromkeys([*merged.get(key, []), *value]))
            else:
                merged[key] = copy.deepcopy(value)
        merged["edited"] = True
        return merged

    def characters(self) -> list[dict[str, Any]]:
        assert self._builtin is not None and self._overrides is not None
        result: list[dict[str, Any]] = []
        builtin_ids: set[str] = set()
        for base in self._builtin:
            cid = str(base["id"])
            builtin_ids.add(cid)
            override = self._overrides.get(cid)
            result.append(self._merge(base, override) if isinstance(override, dict) else copy.deepcopy(base))
        for cid, override in self._overrides.items():
            if cid in builtin_ids or not isinstance(override, dict):
                continue
            card = copy.deepcopy(override)
            card["id"] = cid
            card.setdefault("name", cid)
            card.setdefault("color", "#C9B58A")
            card.setdefault("role", "自定义角色")
            card.setdefault("role_detail", "")
            card.setdefault("tagline", "")
            card.setdefault("summary", "")
            card.setdefault("resource", "待补全")
            card.setdefault("steps", [])
            card.setdefault("tips", [])
            card.setdefault("missing", [])
            card.setdefault("source_ids", [])
            card.setdefault("confidence", "low")
            card.setdefault("custom", True)
            card["steps"] = _clean_steps(card.get("steps", []))
            card["_builtin"] = False
            result.append(card)
        for card in result:
            card.setdefault("_builtin", card.get("id") in builtin_ids and card.get("id") not in self._overrides)
        return result

    def get(self, character_id: str | None) -> dict[str, Any] | None:
        if not character_id:
            return None
        for card in self.characters():
            if card["id"] == character_id:
                return card
        return None

    def by_name(self, name: str) -> dict[str, Any] | None:
        needle = (name or "").strip()
        if not needle:
            return None
        for card in self.characters():
            if needle in {card.get("name"), card.get("name_en")}:
                return card
        for card in self.characters():
            if needle and (needle in str(card.get("name", "")) or str(card.get("name", "")) in needle):
                return card
        return None

    def _save_overrides(self) -> None:
        assert self._overrides is not None
        self.paths.data.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "overrides": self._overrides,
        }
        tmp = self.paths.user_characters_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.paths.user_characters_file)

    def add_steps(
        self,
        character_id: str,
        steps: list[dict[str, Any]],
        *,
        source_id: str = "user_upload",
        notes: str = "",
        replace: bool = False,
    ) -> dict[str, Any]:
        """Append tutorial-derived steps to a character card.

        The user upload is authoritative for the character's kit, so new steps
        are appended after existing ones and shown in the editor.  ``replace``
        is available for the "重写本卡步骤" button in the UI.
        """

        assert self._overrides is not None
        current = self._overrides.get(character_id)
        if not isinstance(current, dict):
            card = self.get(character_id)
            if card is None:
                raise KeyError(f"unknown character: {character_id}")
            current = {"id": character_id}
        else:
            current = copy.deepcopy(current)
        base_card = self.get(character_id) or {}
        existing_steps = [] if replace else copy.deepcopy(base_card.get("steps", []))
        new_steps = []
        for step in steps:
            item = dict(step)
            item.setdefault("source_id", source_id)
            item.setdefault("origin", "user_upload")
            new_steps.append(item)
        merged = _clean_steps([*existing_steps, *new_steps])
        current["steps"] = merged
        if notes.strip():
            current["user_notes"] = notes.strip()
        current["source_ids"] = list(dict.fromkeys([*base_card.get("source_ids", []), source_id]))
        current["last_uploaded_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        self._overrides[character_id] = current
        self._save_overrides()
        return self.get(character_id) or {}

    def save_card(self, card: dict[str, Any]) -> dict[str, Any]:
        """Persist an edited card (steps/tips/notes/summary)."""

        assert self._overrides is not None
        cid = str(card.get("id", "")).strip()
        if not cid:
            raise ValueError("character id is required")
        allowed = {
            "name",
            "role",
            "role_detail",
            "tagline",
            "summary",
            "resource",
            "tips",
            "missing",
            "steps",
            "user_notes",
            "color",
        }
        override = copy.deepcopy(self._overrides.get(cid, {}))
        for key in allowed:
            if key in card:
                override[key] = copy.deepcopy(card[key])
        if "steps" in override:
            override["steps"] = _clean_steps(override["steps"])
        override["edited_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        self._overrides[cid] = override
        self._save_overrides()
        return self.get(cid) or {}

    def add_custom_character(self, *, name: str, role: str = "自定义角色", color: str = "#C9B58A") -> dict[str, Any]:
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
        cid = f"custom-{slug or datetime.now().strftime('%H%M%S')}"
        assert self._overrides is not None
        while cid in self._overrides or self.get(cid):
            cid += "-x"
        self._overrides[cid] = {
            "id": cid,
            "name": name.strip() or "未命名角色",
            "role": role,
            "role_detail": "",
            "tagline": "",
            "summary": "",
            "resource": "待补全",
            "color": color,
            "confidence": "low",
            "steps": [],
            "tips": [],
            "missing": ["尚未上传该角色的教程截图。"],
            "source_ids": [],
            "custom": True,
        }
        self._save_overrides()
        return self.get(cid) or {}


def default_sources_by_id() -> dict[str, dict[str, Any]]:
    return {str(item["id"]): item for item in builtin_sources()}
