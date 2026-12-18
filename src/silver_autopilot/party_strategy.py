"""Character-ID based live tactics for a frequently changing party.

The game's 1-4 slots are just positions; a character's kit travels with the
portrait.  The UI already recognises the party from the lower-left wheel
(``state["parties"]``), so build the controller's slot-dependent traits from
those character IDs instead of hard-coding "slot 2 = Morgane" etc.

Only traits with evidence are enabled.  Unknown IDs get safe generic values:
no E hold, no special loop and a low DPS rank.  Add new characters to
``CHARACTER_TRAITS`` as their kits are validated; everything else degrades to
the legacy generic behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

RUNTIME_SPECIFIC_MIN = 0.90


@dataclass(frozen=True)
class CharacterTrait:
    """Per-character controller hints (slot-independent)."""

    dps: float = 2.5
    # Holding E is only positive for Morgane (old DPS audit).  Do NOT turn it
    # on for everyone: empty e_hold_slots means "all slots" in the controller,
    # which accidentally held every third E in the 08:20 Xingxiya build.
    e_hold: bool = False
    # Dedicated Feys Shooting -> Stress Relief loop (slot resolved by ID).
    feys_loop: bool = False
    # Prefer starting on this character when present (Morgane stacks, Xingxiya
    # opens with Q).  Resolved to the actual slot.
    opening: bool = False
    # Is the ready Q icon itself orange/red?  False lets the HUD reject warm
    # scenery behind the translucent button; None = unknown character.
    q_warm: bool | None = None
    # How many consecutive E casts a character's own highlighted chain allows
    # when the game still shows E as ready.  Default 1 = no chain; after the
    # first cast the normal attack recovery gate applies again.  Zhentan and
    # Suoshan tutorials list E -> skill -> skill (up to three), Bentham lists
    # E -> E (two segments).  Other characters keep the generic single cast.
    e_chain: int = 1


# Measured / role-based starting weights.  These are heuristics, not a claim
# of exact DPS; tune with logged damage attribution later.
#   Detective 5.2 (Lv30, highest HP; P0 winning run got 130 active snapshots
#   and a P1 run where he got 0 uptime stalled at ~48% boss HP) >
#   Afu (break/burn) 5.0 > Bentham (resonance carry) 4.5 > Morgane 4.0 >
#   Xingxiya (unknown output) 3.0 > Feys (support) 2.0.
CHARACTER_TRAITS: dict[str, CharacterTrait] = {
    # 2026-12-17 滚石炮火 DPS audit: Afu had the highest sustained boss-HP
    # drop per active second (~0.90 %/s vs Detective ~0.70), and opening on
    # Morgane (only ~9% in 24 s) left damage on the table.  Open on Afu; keep
    # Morgane's E-hold trait and the P0 priority order.
    "afu": CharacterTrait(dps=5.0, opening=True, q_warm=True),
    "bianqin": CharacterTrait(dps=4.5, q_warm=False, e_chain=2),
    "moge": CharacterTrait(dps=4.0, e_hold=True, opening=False, q_warm=False),
    "zhentan": CharacterTrait(dps=5.2, q_warm=False, e_chain=3),
    "xinqiya2": CharacterTrait(dps=3.0, opening=True),
    "feisi": CharacterTrait(dps=2.0, feys_loop=True),
}
# Custom characters are saved under a generated id (for example
# custom-040744) that differs between reinstallations.  Match their tutorial
# name instead, so a high-confidence Suoshan still gets her own E-chain.
CHARACTER_TRAITS_BY_NAME: dict[str, CharacterTrait] = {
    "梭闪": CharacterTrait(e_chain=3),
}
DEFAULT_TRAIT = CharacterTrait()
ALL_SLOTS: tuple[int, ...] = (1, 2, 3, 4)


@dataclass(frozen=True)
class PartyTactics:
    party_ids: tuple[str | None, ...]
    priority: tuple[int, ...]
    e_hold_slots: tuple[int, ...]
    opening_slot: int | None
    feys_slot: int
    fallback: bool = False
    q_warm: tuple[bool | None, ...] = (None, None, None, None)
    e_chain_by_slot: tuple[int, ...] = (1, 1, 1, 1)

    def summary(self) -> str:
        who = " / ".join(
            f"{slot}:{cid or '未知'}" for slot, cid in enumerate(self.party_ids, start=1)
        )
        hold = ",".join(str(s) for s in self.e_hold_slots if s in ALL_SLOTS) or "无"
        feys = str(self.feys_slot) if self.feys_slot in ALL_SLOTS else "无"
        open_slot = str(self.opening_slot) if self.opening_slot else "无"
        chain = ",".join(
            f"{slot}:{count}"
            for slot, count in enumerate(self.e_chain_by_slot, start=1)
            if count > 1
        ) or "无"
        tail = "（阵容未识别，通用回退）" if self.fallback else ""
        return (
            f"策略[{who}]{tail} 切人优先级 {'>'.join(map(str, self.priority))} · "
            f"开场 {open_slot} · E长按 {hold} · E连段 {chain} · 菲斯循环 {feys}"
        )


# Behaviour before character-ID based tactics existed.  Used only when no
# slot is recognised at all, so a missing party never crashes or changes the
# conservative generic loop.
_LEGACY_FALLBACK = dict(
    priority=(3, 4, 2, 1),
    e_hold_slots=(0,),
    opening_slot=2,
    feys_slot=0,
)


def normalize_party(party_ids: Sequence[str | None] | None) -> tuple[str | None, ...]:
    """Return a 4-tuple of lower-case character IDs (or None)."""
    ids = list(party_ids or [])
    out: list[str | None] = []
    for i in range(4):
        raw = ids[i] if i < len(ids) else None
        if isinstance(raw, str):
            raw = raw.strip().lower()
        out.append(raw if raw else None)
    return tuple(out)


def derive_party_tactics(
    party_ids: Sequence[str | None] | None,
    *,
    names: Sequence[str | None] | None = None,
) -> PartyTactics:
    """Derive slot traits from the recognised character IDs.

    ``party_ids`` is indexed by slot 1..4 (e.g. ``["zhentan", "moge", "afu",
    "bianqin"]``).  Unknown/None entries fall back to ``DEFAULT_TRAIT``; if
    nothing at all is known, the legacy generic preset is returned.
    """
    ids = normalize_party(party_ids)
    clean_names = [str(n).strip() if n else "" for n in list(names or [])]
    if not any(ids):
        return PartyTactics(party_ids=ids, fallback=True, **_LEGACY_FALLBACK)

    traits: list[CharacterTrait] = []
    for i in ALL_SLOTS:
        cid = ids[i - 1] or ""
        trait = CHARACTER_TRAITS.get(cid)
        if (
            trait is None
            and cid
            and i - 1 < len(clean_names)
            and clean_names[i - 1]
        ):
            trait = CHARACTER_TRAITS_BY_NAME.get(clean_names[i - 1])
        traits.append(trait or DEFAULT_TRAIT)
    priority = tuple(sorted(ALL_SLOTS, key=lambda s: (-traits[s - 1].dps, s)))
    e_hold = tuple(s for s in ALL_SLOTS if traits[s - 1].e_hold) or (0,)
    opening = next((s for s in ALL_SLOTS if traits[s - 1].opening), None)
    if opening is None:
        opening = priority[0]
    feys = next((s for s in ALL_SLOTS if traits[s - 1].feys_loop), 0)
    return PartyTactics(
        party_ids=ids,
        priority=priority,
        e_hold_slots=e_hold,
        opening_slot=opening,
        feys_slot=feys,
        fallback=False,
        q_warm=tuple(t.q_warm for t in traits),
        e_chain_by_slot=tuple(max(1, int(t.e_chain)) for t in traits),
    )


def tactics_from_state(state: dict[str, Any] | None) -> PartyTactics:
    """Read ``state['parties']`` ({"1": cid, ...}) into a PartyTactics."""
    parties = (state or {}).get("parties") or {}
    ids: list[str | None] = []
    for slot in ALL_SLOTS:
        raw = parties.get(str(slot), parties.get(slot)) if isinstance(parties, dict) else None
        ids.append(raw if isinstance(raw, str) else None)
    return derive_party_tactics(ids)


class RuntimePartyTracker:
    """Re-check the lower-left wheel during a persistent one-click session.

    The initial party is what the user confirmed in the one-click gate (or
    corrected manually), so it remains the specialist baseline.  During the
    session we compare later observations with that baseline:

    * the same accepted character id keeps the specialist strategy (even when
      its score is below 90%; no character change was observed);
    * an unaccepted portrait, a changed id with confidence < 90%, or an
      initially unknown slot uses the generic strategy for that slot;
    * a changed id confirmed at >= 90% replaces the baseline and enables that
      character's specialist strategy.  Switching back to the original
      confirmed id also restores its specialist strategy.

    The tracker is pure Python so the worker can run it off the 30fps loop
    and tests can exercise all fallback/restore transitions without a game.
    """

    def __init__(
        self,
        party_ids: Sequence[str | None] | None,
        *,
        min_confidence: float = RUNTIME_SPECIFIC_MIN,
    ) -> None:
        base = normalize_party(party_ids)
        self.trusted_ids: list[str | None] = list(base)
        self.runtime_ids: list[str | None] = list(base)
        self.generic_slots: set[int] = {
            i + 1 for i, cid in enumerate(self.runtime_ids) if not cid
        }
        self.confidence: list[float | None] = [None, None, None, None]
        self.reasons: list[str] = ["尚未复核"] * 4
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))

    def _set_generic(self, idx: int, reason: str) -> None:
        self.generic_slots.add(idx + 1)
        self.runtime_ids[idx] = None
        self.reasons[idx] = reason

    def _set_specific(
        self, idx: int, cid: str, conf: float, reason: str, *, upgrade: bool = False
    ) -> None:
        self.generic_slots.discard(idx + 1)
        self.runtime_ids[idx] = cid
        if upgrade:
            self.trusted_ids[idx] = cid
        self.confidence[idx] = conf
        self.reasons[idx] = reason

    def observe(self, recognition: dict[str, Any] | None) -> dict[str, Any]:
        """Apply one wheel recognition result and return a JSON-friendly snapshot."""

        before = (tuple(self.runtime_ids), tuple(sorted(self.generic_slots)))
        if not recognition or not recognition.get("available"):
            return self.snapshot(changed=False)

        slots: dict[int, dict[str, Any]] = {}
        for item in recognition.get("slots", []) or []:
            try:
                slot = int(item.get("slot") or 0)
            except (TypeError, ValueError, AttributeError):
                continue
            if 1 <= slot <= 4:
                slots[slot] = item

        for idx in range(4):
            raw = slots.get(idx + 1)
            if raw is None:
                self._set_generic(idx, "当前扫描没有返回该槽位，通用模式")
                continue
            conf_raw = raw.get("confidence", 0.0)
            try:
                conf = float(conf_raw)
            except (TypeError, ValueError):
                conf = 0.0
            cid = str(raw.get("character_id") or "") if raw.get("accepted") else ""
            if not cid or not raw.get("accepted"):
                self._set_generic(idx, "头像无法识别（未达门槛），通用模式")
                continue

            pct = int(round(conf * 100))
            trusted = self.trusted_ids[idx]
            current = self.runtime_ids[idx]
            is_generic = idx + 1 in self.generic_slots

            if not is_generic and current == cid:
                self.confidence[idx] = conf
                self.reasons[idx] = "同角色复核，保持专属策略"
                continue
            if is_generic and trusted == cid:
                self._set_specific(idx, cid, conf, "确认回到原角色，恢复专属策略")
                continue
            if conf >= self.min_confidence:
                self._set_specific(
                    idx,
                    cid,
                    conf,
                    f"高置信 {pct}% ≥ {int(self.min_confidence * 100)}%，启用该角色专属策略",
                    upgrade=True,
                )
                continue
            self._set_generic(
                idx,
                f"角色变化/置信不足：{pct}% < {int(self.min_confidence * 100)}%，本槽位通用模式",
            )

        after = (tuple(self.runtime_ids), tuple(sorted(self.generic_slots)))
        return self.snapshot(changed=after != before)

    def snapshot(self, *, changed: bool = False) -> dict[str, Any]:
        return {
            "changed": bool(changed),
            "runtime_ids": list(self.runtime_ids),
            "trusted_ids": list(self.trusted_ids),
            "generic_slots": sorted(self.generic_slots),
            "confidence": list(self.confidence),
            "reasons": list(self.reasons),
            "min_confidence": self.min_confidence,
        }
