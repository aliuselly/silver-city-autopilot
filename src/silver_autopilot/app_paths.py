"""Portable path layout for the desktop application.

Everything the program generates stays under the application directory:

* frozen build: ``<folder containing SilverTactics.exe>/data``
* development:  ``<repo root>/app_data``

Only OS temp directories may be used outside this tree (e.g. a test's
``tmp_path``).  No config, uploads, caches, logs or reports are written to the
user profile, AppData, Registry or Documents.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _default_root() -> Path:
    if _is_frozen():
        return Path(sys.executable).resolve().parent
    # src/silver_autopilot/app_paths.py -> repo root
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppPaths:
    """Resolved folders for one portable application root."""

    root: Path
    data: Path
    uploads: Path
    analyses: Path
    plans: Path
    logs: Path
    exports: Path
    state_file: Path
    user_characters_file: Path

    @classmethod
    def discover(cls, *, root: Path | None = None) -> "AppPaths":
        if root is None:
            env_root = os.environ.get("SILVER_TACTICS_ROOT")
            root = Path(env_root).expanduser() if env_root else _default_root()
        root = Path(root).resolve()
        # Frozen builds keep runtime files in <exe dir>/data.  In the source
        # checkout the same portable tree is named app_data.
        data = root / ("data" if _is_frozen() else "app_data")
        return cls(
            root=root,
            data=data,
            uploads=data / "uploads",
            analyses=data / "analyses",
            plans=data / "plans",
            logs=data / "logs",
            exports=data / "exports",
            state_file=data / "state.json",
            user_characters_file=data / "characters_user.json",
        )

    def ensure(self) -> None:
        for path in (
            self.data,
            self.uploads,
            self.analyses,
            self.plans,
            self.logs,
            self.exports,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def display_root(self) -> str:
        return str(self.data)
