"""Screen capture of the rendered game window."""

from __future__ import annotations

from dataclasses import dataclass

import mss
import numpy as np

from .win32_input import enable_dpi_awareness


@dataclass(frozen=True)
class Region:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


class ScreenCapture:
    """A single reused mss instance; callers close it or use ``with``."""

    def __init__(self) -> None:
        enable_dpi_awareness()
        # mss does not guarantee that monitors[1] is the primary display. An
        # attached portrait monitor can therefore be sorted first. Pick the
        # primary explicitly so we never capture an unrelated desktop window.
        self._sct = mss.mss()
        candidates = list(self._sct.monitors[1:])
        primary = next((m for m in candidates if m.get("is_primary")), None)
        if primary is None:
            primary = next(
                (
                    m
                    for m in candidates
                    if m["left"] == 0 and m["top"] == 0 and m["width"] >= m["height"]
                ),
                None,
            )
        if primary is None:
            self._sct.close()
            raise RuntimeError("Could not identify a primary landscape monitor")
        self.screen = primary
        self.width = int(self.screen["width"])
        self.height = int(self.screen["height"])

    def grab(self, region: Region | None = None) -> np.ndarray:
        if region is None:
            rect = self.screen
        else:
            rect = {
                "left": int(region.left),
                "top": int(region.top),
                "width": int(region.width),
                "height": int(region.height),
            }
        raw = self._sct.grab(rect)
        return np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
