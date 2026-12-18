"""Small de-bounce helpers for noisy combat HUD readings.

Live 2026-12-16 督察的管制·一阶: purple/red VFX made the greyed portrait
`alive` flag flicker for a single HUD snapshot, the active-slot ring flicker
between partners, and the HP bar read the outgoing partner for a frame.  The
raw readings are still logged/kept as-is; these helpers only smooth the fast
layer used for decisions.
"""

from __future__ import annotations

from typing import Any, Sequence


class LivenessDebounce:
    """Confirm exhaustion after N consecutive false snapshots; revive on M true."""

    def __init__(self, slots: int = 4, *, confirm_dead: int = 3, confirm_alive: int = 2) -> None:
        self.slots = slots
        self.confirm_dead = max(1, int(confirm_dead))
        self.confirm_alive = max(1, int(confirm_alive))
        self._alive = [True] * slots
        self._false = [0] * slots
        self._true = [0] * slots

    def reset(self) -> None:
        self._alive = [True] * self.slots
        self._false = [0] * self.slots
        self._true = [0] * self.slots

    def update(self, raw: Sequence[bool], *, visible: bool = True) -> tuple[bool, ...]:
        """Feed one HUD snapshot; ignore readings while the battle HUD is hidden."""
        if not visible or len(raw) < self.slots:
            return tuple(self._alive)
        for i in range(self.slots):
            if raw[i]:
                self._false[i] = 0
                self._true[i] += 1
                if self._true[i] >= self.confirm_alive:
                    self._alive[i] = True
            else:
                self._true[i] = 0
                self._false[i] += 1
                if self._false[i] >= self.confirm_dead:
                    self._alive[i] = False
        return tuple(self._alive)

    @property
    def alive(self) -> tuple[bool, ...]:
        return tuple(self._alive)


class StableSlot:
    """Require a value to repeat for N consecutive fast frames before adopting it."""

    def __init__(self, *, confirm_frames: int = 3) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self._candidate: Any = None
        self._count = 0
        self._stable: Any = None

    def reset(self) -> None:
        self._candidate = None
        self._count = 0
        self._stable = None

    def update(self, value: Any) -> Any:
        if value == self._candidate:
            self._count += 1
        else:
            self._candidate = value
            self._count = 1
        if self._count >= self.confirm_frames:
            self._stable = value
        return self._stable

    @property
    def value(self) -> Any:
        return self._stable
