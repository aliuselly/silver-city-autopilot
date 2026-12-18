"""Explicit, opt-in online guide refresh.

Only the whitelisted public guide URLs below are requested, and only when the
user clicks the refresh button.  Fetched pages are treated as untrusted data:
scripts/styles are stripped, plain text snippets are extracted with source
attribution, and no page text is ever executed or turned into instructions.
Results are cached under ``<data>/guides/online_latest.json``.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .app_paths import AppPaths

SOURCES: list[dict[str, str]] = [
    {
        "id": "gamesgg_qte",
        "title": "Silver Palace攻略：角色切换、连招与QTE终结技",
        "publisher": "GAMES.GG",
        "url": "https://games.gg/zh-CN/silver-palace/guides/silver-palace%E6%94%BB%E7%95%A5%E8%A7%92%E8%89%B2%E5%88%87%E6%8D%A2%E8%BF%9E%E6%8B%9B%E4%B8%8Eqte%E7%BB%88%E7%BB%93%E6%8A%80/",
        "lang": "zh-CN",
    },
    {
        "id": "bluestacks_combat",
        "title": "Silver Palace Combat Guide: Parry, Stun, Execution, and Team Mechanics",
        "publisher": "BlueStacks",
        "url": "https://www.bluestacks.com/blog/game-guides/silverpalace/srp-combat-guide-en.html",
        "lang": "en",
    },
    {
        "id": "roonby_morgane",
        "title": "Silver Palace Morgane Build Guide: Best Epiphany, Catalysts, Implements, Motives and Teams",
        "publisher": "Roonby",
        "url": "https://roonby.com/2026/12/14/silver-palace-morgane-build-guide-best-epiphany-implements-motive-and-team/",
        "lang": "en",
    },
    {
        "id": "roonby_alf",
        "title": "Silver Palace Alf Build Guide: Best Epiphany, Catalysts, Implements, Motives and Teams",
        "publisher": "Roonby",
        "url": "https://roonby.com/2026/12/14/silver-palace-alf-build-guide-best-epiphany-catalysts-implements-motives-and-teams/",
        "lang": "en",
    },
    {
        "id": "roonby_bentham",
        "title": "Silver Palace Bentham Build Guide: Best Epiphany, Catalysts, Implements, Motives and Teams",
        "publisher": "Roonby",
        "url": "https://roonby.com/2026/12/14/silver-palace-bentham-build-guide-best-epiphany-catalysts-implements-motives-and-teams/",
        "lang": "en",
    },
    {
        "id": "official_fm2",
        "title": "Detective's Field Manual II — Parry / Dodge / Interrupt Blue-Flash Attacks",
        "publisher": "Silver Palace 官方",
        "url": "https://silverpalace.elementagames.com/en-us/newsDetail?id=236",
        "lang": "en",
    },
]

ALIASES: dict[str, tuple[str, ...]] = {
    "feisi": ("菲斯", "Feys", "Feisi"),
    "moge": ("摩戈", "Morgane"),
    "afu": ("阿芙", "Alf"),
    "bianqin": ("边沁", "Bentham"),
}

KEYWORDS = (
    "连招",
    "combo",
    "rotation",
    "hold",
    "长按",
    "重击",
    "charge",
    "skill",
    "技能",
    "parry",
    "化解",
    "swap",
    "切人",
    "team",
    "配队",
    "build",
    "出装",
    "best",
    "谐振",
    "resonance",
    "execution",
    "处决",
)

_SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "template", "iframe", "head"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: D401
        if tag.lower() in _SKIP_TAGS:
            self._skip += 1
        if tag.lower() in ("p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr", "section", "article"):
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _SKIP_TAGS and self._skip > 0:
            self._skip -= 1
        if tag.lower() in ("p", "div", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip and data:
            self._chunks.append(data)

    def text(self) -> str:
        return "".join(self._chunks)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception:
        return re.sub(r"<[^>]+>", " ", html or "")
    text = unescape(parser.text())
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def _sentences(text: str) -> list[str]:
    # Split on newlines and CJK/English sentence punctuation, keeping bullets.
    parts = re.split(r"(?<=[。！？!?；;])|\n+|(?<=\.)\s+(?=[A-Z0-9\u4e00-\u9fff])", text)
    out: list[str] = []
    for p in parts:
        p = re.sub(r"\s+", " ", p).strip(" \t-•·|")
        if 24 <= len(p) <= 700:
            out.append(p)
    return out


def _matches_name(s: str, cid: str) -> bool:
    low = s.lower()
    return any(a.lower() in low for a in ALIASES.get(cid, (cid,)))


def _has_keyword(s: str) -> bool:
    low = s.lower()
    return any(k.lower() in low for k in KEYWORDS)


def extract_from_text(text: str, source: dict[str, Any]) -> dict[str, Any]:
    """Extract attributed snippets from already-extracted plain text."""

    sents = _sentences(text)
    # Prefer actionable sentences (combo/rotation/hold/press/…) over intros,
    # headings and marketing copy; keep the score internal.
    action_hints = (
        "combo", "rotation", "hold", "press", "long press", "charged", "charge", "after ", "then ", "use ",
        "skill", "basic", "attack", "parry", "counter", "team", "switch", "swap", "execute", "execution",
        "lmb", "rmb", "连招", "连段", "长按", "按住", "普攻", "技能", "重击", "派生", "化解", "闪避", "切人", "切换", "处决", "→",
    )
    penalty_hints = ("is a ", "guide:", "build guide", "best epiphany", "updated on", "table of contents", "overview")

    def _score(s: str) -> int:
        low = s.lower()
        score = sum(1 for k in action_hints if k in low)
        if any(p in low for p in penalty_hints):
            score -= 2
        if ":" in s or "：" in s:
            score += 1
        return score

    per_candidates: dict[str, list[tuple[int, str]]] = {cid: [] for cid in ALIASES}
    general_candidates: list[tuple[int, str]] = []
    seen: set[str] = set()

    def _add(bucket: list[dict[str, Any]], s: str) -> None:
        key = re.sub(r"\W+", "", s)[:80]
        if key in seen:
            return
        seen.add(key)
        bucket.append(
            {
                "text": s[:420],
                "source_id": source.get("id"),
                "source_title": source.get("title"),
                "publisher": source.get("publisher"),
                "url": source.get("url"),
                "lang": source.get("lang", ""),
            }
        )

    for s in sents:
        hit_any = False
        if _has_keyword(s):
            for cid in ALIASES:
                if _matches_name(s, cid):
                    per_candidates[cid].append((_score(s), s))
                    hit_any = True
            if (not hit_any) and any(
                k in s.lower() for k in ("parry", "dodge", "combo", "qte", "切人", "化解", "闪避", "连招")
            ):
                general_candidates.append((_score(s), s))
    per: dict[str, list[dict[str, Any]]] = {cid: [] for cid in ALIASES}
    for cid, cands in per_candidates.items():
        for _score_v, s in sorted(cands, key=lambda x: x[0], reverse=True):
            if len(per[cid]) >= 3:
                break
            _add(per[cid], s)
    general: list[dict[str, Any]] = []
    for _score_v, s in sorted(general_candidates, key=lambda x: x[0], reverse=True):
        if len(general) >= 4:
            break
        _add(general, s)
    return {"snippets": per, "general": general}


def _fetch_url(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125 Safari/537.36",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https whitelist
        raw = resp.read(2_500_000)
        charset = resp.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, "ignore")


def fetch_online_guides(paths: AppPaths, *, timeout: float = 11.0) -> dict[str, Any]:
    """Fetch whitelisted public guides in parallel and cache extracted snippets."""

    fetched = datetime.now().astimezone().isoformat(timespec="seconds")
    source_states: list[dict[str, Any]] = []
    snippets: dict[str, list[dict[str, Any]]] = {cid: [] for cid in ALIASES}
    general: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def work(src: dict[str, str]) -> tuple[dict[str, str], str | None, str]:
        try:
            return src, _fetch_url(src["url"], timeout=timeout), ""
        except Exception as exc:  # network errors are expected offline
            return src, None, f"{type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(work, s): s for s in SOURCES}
        for fut in as_completed(futs):
            src, html, err = fut.result()
            state: dict[str, Any] = {
                "id": src["id"],
                "title": src["title"],
                "publisher": src.get("publisher", ""),
                "url": src["url"],
                "status": "ok" if html is not None else "error",
                "error": err[:180],
            }
            if html is not None:
                text = html_to_text(html)
                state["chars"] = len(text)
                extracted = extract_from_text(text, src)
                for cid, items in extracted["snippets"].items():
                    for it in items:
                        key = re.sub(r"\W+", "", it["text"])[:90]
                        if key not in seen_keys and len(snippets[cid]) < 5:
                            seen_keys.add(key)
                            snippets[cid].append(it)
                for it in extracted["general"]:
                    key = re.sub(r"\W+", "", it["text"])[:90]
                    if key not in seen_keys and len(general) < 6:
                        seen_keys.add(key)
                        general.append(it)
                state["snippet_count"] = sum(len(v) for v in extracted["snippets"].values()) + len(extracted["general"])
            source_states.append(state)

    source_states.sort(key=lambda s: [x["id"] for x in SOURCES].index(s["id"]) if s["id"] in [x["id"] for x in SOURCES] else 99)
    result = {
        "schema_version": 1,
        "fetched_at": fetched,
        "ok_count": sum(1 for s in source_states if s["status"] == "ok"),
        "source_count": len(source_states),
        "sources": source_states,
        "snippets": snippets,
        "general_snippets": general,
        "note": "在线公开攻略摘要仅作参考，按来源展示；与游戏内教程/实机冲突时以实机为准。",
    }
    cache_dir = paths.data / "guides"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "online_latest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def load_online_cache(paths: AppPaths) -> dict[str, Any] | None:
    path = paths.data / "guides" / "online_latest.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None
