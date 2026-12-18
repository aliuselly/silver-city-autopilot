"""One-shot screenshot analysis used by the desktop UI and CLI/tests.

Combines semantic telegraph classification, HUD/state detection, dynamic
prompt recognition, character-portrait identity and (for tutorial pages)
offline Chinese OCR + editable step extraction.
"""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .hud import HudReader
from .knowledge import CharacterLibrary
from .ocr import RapidOcrEngine, parse_tutorial
from .portraits import PortraitRecognizer, build_party_from_library
from .prompts import EMPTY_PROMPT_STATE
from .telegraph import TelegraphResult, analyze_telegraph


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


CUE_LABELS = {
    "attack_yellow": ("黄色攻击十字 · 可化解", "短促右键化解（一次）；不要长按或连点", "#F1C45C"),
    "attack_red": ("红色攻击十字 · 应闪避", "Shift 闪避（4 秒最多 2 次）；不要右键硬防", "#F06E72"),
    "attack_blue": ("蓝色强攻提示 · 未标定", "仅记录；蓝光样本不足，默认不自动盲按", "#6BC7EA"),
    "boss_yellow_armor": ("Boss 黄色霸体 / 金色光晕（无攻击十字）· 已忽略", "不按右键、不按 Shift；继续当前输出节奏", "#E8C784"),
    "yellow_haze": ("金色氛围 / 光晕 · 已忽略", "没有战场中部真实十字；不触发防御", "#E8C784"),
    "red_aura": ("红色气息 / 受击光效 · 已忽略", "不是红色攻击十字；不触发 Shift", "#F06E72"),
    "none": ("无攻击预警", "继续按提示与配队方案输出", "#8B98A8"),
}


def _telegraph_summary(tele: TelegraphResult, *, battle_ok: bool, tutorial: bool) -> dict[str, Any]:
    label, action, color = CUE_LABELS.get(tele.observation, CUE_LABELS["none"])
    if tutorial:
        action = "这是教程页内嵌画面，只作讲解；不对实时战斗发出指令"
    elif not battle_ok and tele.observation == "attack_yellow":
        # A cropped battle close-up can still show a real cross; keep the
        # actionable label but make clear no HUD was confirmed.
        action = action + "（未确认战斗 HUD，仅作画面语义分析）"
    return {
        "label": label,
        "action": action,
        "color": color,
        "observation": tele.observation,
        "cue": tele.cue,
        "actionable": bool(tele.actionable and not tutorial),
        "suppressed": tele.suppressed,
        "confidence": round(tele.confidence, 3),
        "reasons": list(tele.reasons),
        "box": tele.box,
        "center": tele.center,
    }


def _prompt_label(prompt: dict[str, Any]) -> str:
    kinds = prompt.get("kinds") or []
    if not kinds:
        return ""
    if "长按左键" in kinds:
        return "长按左键（HOLD + 左键徽章 / 双箭头连招圈）"
    if "右键短按" in kinds and "长按左键" in kinds:
        return "右键短按 + 长按左键（组合提示）"
    if "右键短按" in kinds:
        return "右键短按（化解 / 观察类提示）"
    if "右键长按" in kinds:
        return "长按右键（未标定提示；保守处理）"
    return " / ".join(kinds)


class AnalysisService:
    def __init__(
        self,
        library: CharacterLibrary,
        *,
        ocr_engine: Any | None = None,
        portrait_recognizer: PortraitRecognizer | None = None,
    ) -> None:
        self.library = library
        self._ocr = ocr_engine
        self._portraits = portrait_recognizer or PortraitRecognizer(
            user_template_dir=library.paths.data / "portraits"
        )
        self._readers: dict[tuple[int, int], HudReader] = {}

    def reload_portraits(self) -> None:
        """Reload bundled + user-enrolled portrait templates after enrollment."""
        self._portraits.reload_templates()

    def _reader(self, width: int, height: int) -> HudReader:
        key = (width, height)
        reader = self._readers.get(key)
        if reader is None:
            reader = HudReader(width, height, prompt_cache_s=0.0)
            self._readers[key] = reader
        return reader

    def analyze_path(self, image_path: str | Path, *, name: str | None = None) -> dict[str, Any]:
        path = Path(image_path)
        started = time.perf_counter()
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"无法读取图片：{path}")
        result = self.analyze_frame(frame, image_name=name or path.name, image_path=str(path))
        result["image"]["size_kb"] = round(path.stat().st_size / 1024.0, 1) if path.exists() else 0
        result["analyze_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return result

    def identify_party_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """One-click current party identification from the lower-left wheel.

        Unlike :meth:`analyze_frame`, this does not require a full battle HUD
        (the wheel is also visible in the exploration / arena pre-fight view),
        and skips OCR/telegraph so the button is faster and never mistakes a
        tutorial page for a party.
        """

        if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
            raise ValueError("需要有效的游戏画面")
        h, w = frame.shape[:2]
        rec = self._portraits.recognize_wheel(frame[..., :3])
        available = bool(rec.get("available"))
        party = build_party_from_library(rec, self.library) if available else []
        suggested = [p.get("character_id") for p in party] if available else None
        accepted = sum(1 for p in party if p.get("accepted"))
        notes = list(rec.get("notes") or [])
        if not available:
            message = "未找到左下角搭档轮盘；请进入战斗 / 探索 / Boss 场前后，让左下轮盘完整可见再点一次。"
        elif accepted == 0:
            message = "找到了轮盘，但四个头像都未通过识别门槛；不会按站位猜角色。"
        else:
            message = f"已识别 {accepted}/4 名角色（按左下轮盘头像；顶=1、左=2、下=3、右=4）。"
            missing = [str(p.get("slot")) for p in party if not p.get("accepted")]
            if missing:
                message += (
                    f" {'/'.join(missing)}号位头像未通过识别门槛——不在已收录的模板里"
                    "（可能是新角色），不会强行归到已收录的四人之一，也不会覆盖原配置。"
                )
        return {
            "available": available,
            "party": party,
            "suggested_slots": suggested,
            "accepted_count": accepted,
            "slots": [
                {
                    "slot": p.get("slot"),
                    "name": p.get("name"),
                    "character_id": p.get("character_id"),
                    "accepted": p.get("accepted"),
                    "alive": p.get("alive"),
                    "confidence": p.get("confidence"),
                    "role": p.get("role", ""),
                }
                for p in party
            ],
            "message": message,
            "notes": notes,
            "image_size": [w, h],
            "anchors_source": rec.get("anchors_source", ""),
        }

    def analyze_frame(
        self,
        frame: np.ndarray,
        *,
        image_name: str = "frame",
        image_path: str = "",
    ) -> dict[str, Any]:
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("需要 BGR 彩色图片")
        frame = frame[..., :3]
        H, W = frame.shape[:2]
        aspect = W / float(H) if H else 0.0
        can_hud = W >= 900 and abs(aspect - 16.0 / 9.0) <= 0.06
        overlays: list[dict[str, Any]] = []
        notes: list[str] = []
        hud_dict: dict[str, Any] | None = None
        snapshot = None
        hud_started = time.perf_counter()
        if can_hud:
            try:
                reader = self._reader(W, H)
                snapshot = reader.analyze(frame)
                telegraph = analyze_telegraph(frame)
                prompt = snapshot.prompt_detail or EMPTY_PROMPT_STATE.to_dict()
                hud_dict = {
                    "timer_visible": snapshot.timer_visible,
                    "street_visible": snapshot.street_visible,
                    "battle_visible": snapshot.battle_visible,
                    "hp_low": snapshot.hp_low,
                    "hp_dead": snapshot.hp_dead,
                    "locked": snapshot.locked,
                    "execute_prompt": snapshot.execute_prompt,
                    "reaction_ready": snapshot.reaction_ready,
                    "q_ready": snapshot.q_ready,
                    "alive": list(snapshot.alive),
                    "hp_fill_left": round(snapshot.metrics.hp_fill_left_fraction, 3),
                    "telegraph_observation": snapshot.telegraph_observation,
                    "telegraph_confidence": round(snapshot.telegraph_confidence, 3),
                    "prompt": prompt,
                    "hud_analysis_ms": round((time.perf_counter() - hud_started) * 1000, 1),
                }
            except Exception as exc:  # analysis should never crash on a weird upload
                notes.append(f"HUD 分析不可用：{type(exc).__name__}: {exc}")
                snapshot = None
                telegraph = analyze_telegraph(frame)
                prompt = EMPTY_PROMPT_STATE.to_dict()
        else:
            telegraph = analyze_telegraph(frame)
            prompt = EMPTY_PROMPT_STATE.to_dict()
            notes.append("图片不是 16:9 整屏战斗帧：跳过 HUD/轮盘定位，只做画面语义分析。")

        battle_visible = bool(hud_dict and hud_dict.get("battle_visible"))

        # ------------------------------------------------------------------ OCR
        tutorial: dict[str, Any] | None = None
        ocr_info: dict[str, Any] | None = None
        if not battle_visible:
            try:
                if self._ocr is None:
                    self._ocr = RapidOcrEngine()
                blocks = self._ocr.recognize(image_path) if image_path else []
                if image_path:
                    from PIL import Image

                    try:
                        with Image.open(image_path) as im:
                            img_size = im.size
                    except Exception:
                        img_size = (W, H)
                    names = {str(c.get("name")): str(c["id"]) for c in self.library.characters()}
                    parsed = parse_tutorial(blocks, image_size=img_size, character_names=names)
                    parsed["blocks"] = [
                        {"text": b.text, "confidence": round(b.confidence, 3), "box": [list(p) for p in b.box]}
                        for b in blocks
                    ]
                    ocr_info = {
                        "line_count": parsed.get("ocr_line_count", 0),
                        "raw_text": parsed.get("raw_text", ""),
                    }
                    if parsed.get("is_tutorial"):
                        tutorial = parsed
                else:
                    notes.append("没有可读的图片路径，跳过教程 OCR。")
            except Exception as exc:
                notes.append(f"OCR 不可用：{type(exc).__name__}: {exc}")

        is_tutorial = bool(tutorial and tutorial.get("is_tutorial"))
        # ----------------------------------------------------------------- scene
        if is_tutorial:
            scene = "tutorial"
            scene_label = "角色教程页"
        elif battle_visible:
            scene = "battle"
            scene_label = "战斗实机"
        elif telegraph.observation in ("boss_yellow_armor", "red_aura", "yellow_haze") or telegraph.cue:
            scene = "boss_state"
            scene_label = "Boss 状态 / 战斗特写"
        else:
            scene = "other"
            scene_label = "其他画面（未确认战斗）"

        # -------------------------------------------------------------- portraits
        party: list[dict[str, Any]] = []
        party_source = "none"
        if battle_visible:
            try:
                rec = self._portraits.recognize_wheel(frame)
                if rec.get("available"):
                    party = build_party_from_library(rec, self.library)
                    party_source = "wheel"
                    if rec.get("notes"):
                        notes.extend(rec["notes"])
            except Exception as exc:
                notes.append(f"轮盘头像识别失败：{type(exc).__name__}: {exc}")
        elif is_tutorial and tutorial:
            cid = tutorial.get("character_id")
            if cid:
                card = self.library.get(cid)
                if card:
                    party = [
                        {
                            "slot": None,
                            "slot_label": "教程角色",
                            "character_id": cid,
                            "name": card["name"],
                            "accepted": True,
                            "confidence": tutorial.get("character_confidence", 0.8),
                            "alive": True,
                            "gray": False,
                            "role": card.get("role", ""),
                            "color": card.get("color", "#C9B58A"),
                        }
                    ]
                    party_source = "tutorial_ocr"

        # ---------------------------------------------------------------- overlays
        t_summary = _telegraph_summary(telegraph, battle_ok=battle_visible, tutorial=is_tutorial)
        if scene in ("battle", "boss_state") and telegraph.observation != "none":
            if telegraph.box:
                overlays.append(
                    {
                        "box": list(telegraph.box),
                        "label": t_summary["label"].split(" · ")[0],
                        "color": t_summary["color"],
                    }
                )
        if battle_visible and party:
            for item in party:
                if not item.get("accepted") or item.get("slot") is None:
                    continue
                cx, cy = item.get("center", [0, 0])
                r = float(item.get("radius", 30) or 30)
                box = [max(0.0, (cx - r - 8) / W), max(0.0, (cy - r - 8) / H), min(1.0, (2 * r + 16) / W), min(1.0, (2 * r + 16) / H)]
                color = "#7D8A9A" if item.get("alive") is False else "#E8C784"
                overlays.append(
                    {
                        "box": [round(v, 4) for v in box],
                        "label": f"{item['slot']} {item['name']}",
                        "color": color,
                    }
                )
        if battle_visible and prompt and prompt.get("badges"):
            for b in prompt.get("badges", []):
                if b.get("box_norm"):
                    label = "右键提示" if b.get("button") == "right" else ("长按左键" if b.get("hold") else "左键提示")
                    overlays.append(
                        {"box": b["box_norm"], "label": label, "color": "#E8C784" if b.get("button") == "left" else "#6BC7EA"}
                    )
        if is_tutorial and tutorial:
            heading_texts = {h for h in tutorial.get("headings", [])}
            for b in tutorial.get("blocks", []):
                txt = str(b.get("text", "")).strip()
                if not txt:
                    continue
                # Only outline headings / the character title on tutorial
                # pages; outlining every chip creates unreadable clutter on top
                # of the already text-rich page.
                if txt in heading_texts or txt == (tutorial.get("character_name") or ""):
                    xs = [p[0] for p in b["box"]]
                    ys = [p[1] for p in b["box"]]
                    if not xs or not ys:
                        continue
                    bx, by = max(0.0, min(xs) / W), max(0.0, min(ys) / H)
                    bw, bh = min(1.0, (max(xs) - min(xs)) / W), min(1.0, (max(ys) - min(ys)) / H)
                    if bw > 0.005 and bh > 0.005:
                        overlays.append(
                            {
                                "box": [round(bx, 4), round(by, 4), round(max(bw, 0.03), 4), round(max(bh, 0.025), 4)],
                                "label": "",
                                "color": "#E8C784" if txt in heading_texts else "#6BC7EA",
                            }
                        )
                if len(overlays) >= 16:
                    break

        # ------------------------------------------------------------- summary text
        if is_tutorial and tutorial:
            name = tutorial.get("character_name") or "未知角色"
            steps = tutorial.get("steps", [])
            summary = f"识别为角色教程页 · {name}：提取到 {len(steps)} 组操作步骤，已整理为可编辑的角色卡草稿。"
            prompt_label = ""
        elif battle_visible:
            names = [p["name"] if p.get("accepted") else f"{p['slot']}号位未知" for p in party]
            summary = f"战斗画面 · 预警：{t_summary['label']}；队伍识别：{' / '.join(names) if names else '未识别'}。"
            prompt_label = _prompt_label(prompt or {})
        elif scene == "boss_state":
            summary = f"未确认战斗 HUD；画面语义：{t_summary['label']}。{t_summary['action']}。"
            prompt_label = ""
        else:
            summary = "未确认战斗 HUD，也没有提取到角色教程内容；请上传完整战斗截图或角色教程页。"
            prompt_label = ""

        result: dict[str, Any] = {
            "analyzed_at": _now(),
            "image": {"path": image_path, "name": image_name, "width": W, "height": H, "size_kb": 0},
            "scene": scene,
            "scene_label": scene_label,
            "battle_visible": battle_visible,
            "summary": summary,
            "telegraph": {**telegraph.to_dict(), **t_summary},
            "telegraph_label": t_summary["label"],
            "telegraph_action": t_summary["action"],
            "hud": hud_dict,
            "prompts": prompt,
            "prompt_label": prompt_label,
            "party": party,
            "party_source": party_source,
            "tutorial": tutorial,
            "ocr": ocr_info,
            "overlays": overlays[:30],
            "notes": notes,
            "suggested_slots": [p.get("character_id") for p in party] if party_source == "wheel" and len(party) == 4 else None,
        }
        return result
