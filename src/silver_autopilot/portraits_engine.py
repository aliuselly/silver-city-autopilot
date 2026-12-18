#!/usr/bin/env python
"""silver-city-autopilot — 角色头像识别原型（按角色，而不是按 1-4 号位）

这是 task-3 的可复用研究原型，不依赖 src/ / tests/。它做四件事：

1. 模板：从教程选择条（高分辨率裁图或整屏截图）建立 96x96 RGBA 干净头像模板。
2. 识别：对轮盘四个槽位 / 教程选择条四个头像做几何对齐 + 颜色/结构组合打分，
   输出每角色分数、置信度、margin、拒识结果。
3. 拒识：默认模板下，结合绝对阈值 + margin + NCC 下限，把未注册角色（例：雾宁）
   判为 unknown，而不是硬塞进四人之一。
4. 注册扩展：`enroll` 从教程头像（可选择 index 或自动找金色大环）自动裁剪并生成新模板。

用法示例（在仓库根目录执行）::

    .venv\\Scripts\\python.exe .scratch/team/portraits/prototype.py list
    .venv\\Scripts\\python.exe .scratch/team/portraits/prototype.py recognize-wheel --frame .scratch/user-images/image-2.jpg
    .venv\\Scripts\\python.exe .scratch/team/portraits/prototype.py recognize-selector --frame .scratch/mvp/calibration/tutorial-char2.png
    .venv\\Scripts\\python.exe .scratch/team/portraits/prototype.py enroll --frame .scratch/mvp/captures/tutorial-full.png --index 0 --key wuning --name 雾宁
    .venv\\Scripts\\python.exe .scratch/team/portraits/prototype.py build-defaults

依赖：opencv-python（cv2）+ numpy；项目 .venv 已带。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VERSION = "0.1.0"
N = 96                       # 模板/匹配画布尺寸
MASK_RADIUS = 0.90           # 只比较圆内 90%，避开紫/金外环
BADGE_ANGLE = (92.0, 178.0)  # 左下角序号徽章（图2/3、旧实机轮盘），图像坐标 y 向下
BADGE_MIN_R = 0.30

# ---- 2560x1440 轮盘几何（由 user-images 图2/3 与 calibration 帧实测；4 槽顺序=上/左/下/右） ----
WHEEL_ANCHORS_2560 = [(263, 1069), (158, 1214), (300, 1312), (395, 1178)]   # slot1顶/slot2左/slot3下/slot4右
WHEEL_LAYOUT = [(0, 0), (-105, 145), (37, 243), (132, 109)]                  # 相对 1 号位的偏移，用于 Hough 锚点配对
WHEEL_R0 = 26.0              # 模板对轮盘时只取中心区域（教程选择条是放大的脸部特写；轮盘是更广的胸像）
WHEEL_SXY, WHEEL_SR = 14, 6  # 槽位中心/半径局部搜索范围（±px）

# ---- 教程选择条默认几何（2560x1440 整屏；用于只传 frame 的兜底；自动检测失败时才用） ----
SELECTOR_CENTERS_2560 = [(1424, 406), (1560, 406), (1696, 406), (1832, 406)]
SELECTOR_R0_2560 = 38.5

# ---- 打分权重（在 65 帧 260 槽位标注集上选定，见 report.md） ----
W_COLOR = dict(hue=0.70, ncc=0.15, hog=0.10, lab=0.05)
W_GRAY = dict(ncc=0.70, hog=0.30)

# ---- 默认决策阈值（默认模板；可由 manifest / 参数覆盖） ----
DEFAULT_THRESHOLDS = dict(
    color_accept=0.65, color_margin=0.10, color_ncc_gate=0.47,
    gray_accept=0.64, gray_margin=0.10, gray_ncc_gate=0.30,
    gray_sat=24.0,
)
# 低分辨率截图自动注册的模板（如 1821x1072/1831x1014）：结构分略低，建议的放宽阈值
ENROLLED_THRESHOLDS = dict(
    color_accept=0.65, color_margin=0.15, color_ncc_gate=0.40,
    gray_accept=0.60, gray_margin=0.09, gray_ncc_gate=0.30,
    gray_sat=24.0,
)

HERE = Path(__file__).resolve().parent
DEFAULT_TEMPLATE_DIR = HERE / "templates"

# 默认四个模板的来源（相对仓库根 .scratch/user-images）：高分辨率选择条裁图；取非金色大环帧
DEFAULT_TEMPLATE_SOURCES = {
    "feisi":   dict(name="菲斯", file="tutorial-char2-selector-big.png", cx=168.5, cy=210.5, r=76.0),
    "moge":    dict(name="摩戈", file="tutorial-char3-selector-big.png", cx=440.0, cy=212.0, r=76.0),
    "afu":     dict(name="阿芙", file="tutorial-char2-selector-big.png", cx=711.5, cy=211.5, r=76.0),
    "bianqin": dict(name="边沁", file="tutorial-char2-selector-big.png", cx=985.5, cy=212.5, r=76.0),
}
ROLE_ORDER_DEFAULT = ["feisi", "moge", "afu", "bianqin"]


# ======================================================================================
# 基础图像工具
# ======================================================================================
def _build_masks(n: int = N):
    yy, xx = np.mgrid[0:n, 0:n]
    nx = (xx + 0.5) / n * 2 - 1
    ny = (yy + 0.5) / n * 2 - 1
    nr = np.sqrt(nx * nx + ny * ny)
    ang = np.degrees(np.arctan2(ny, nx))  # 图像坐标 y 向下：左下 = +135°
    base = nr < MASK_RADIUS
    badge = (ang > BADGE_ANGLE[0]) & (ang < BADGE_ANGLE[1]) & (nr > BADGE_MIN_R)
    return (base & ~badge), base


MASK, BASE = _build_masks(N)          # bool 掩码（MASK 去掉了序号徽章区）
MASK_F = MASK.astype(np.float32)


def sample_avatar(img: np.ndarray, cx: float, cy: float, R: float, n: int = N) -> np.ndarray:
    """把以 (cx,cy) 为圆心、半径 R 的圆内区域采样成 n×n（双线性，dst->src 逆映射）。"""
    A = np.array([[2 * R / n, 0, cx - R + (R / n)],
                  [0, 2 * R / n, cy - R + (R / n)]], dtype=np.float32)
    return cv2.warpAffine(img, A, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def gray_of(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ncc_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray = MASK_F) -> float:
    """圆内（去掉序号徽章区）的零均值归一化互相关，范围 [-1,1]，结构/模板相关分。"""
    a = a.astype(np.float32); b = b.astype(np.float32)
    am = float((a * mask).sum() / mask.sum()); bm = float((b * mask).sum() / mask.sum())
    av = (a - am) * mask; bv = (b - bm) * mask
    den = math.sqrt(float((av * av).sum()) * float((bv * bv).sum())) + 1e-8
    return float((av * bv).sum() / den)


# ======================================================================================
# 特征：HSV 色相/亮度直方图（颜色）、Lab 空间布局、HOG（结构）、灰度 NCC（模板相关）
# ======================================================================================
def hue_val_hist(bgr: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = MASK
    hs, ss, vs = h[m], s[m], v[m]
    wh = np.clip((ss - 20.0) / 235.0, 0.0, 1.0)  # 低饱和像素不贡献色相
    hh, _ = np.histogram(hs, bins=18, range=(0, 180), weights=wh)
    hh = (hh / (hh.sum() + 1e-6)).astype(np.float32)
    vh, _ = np.histogram(vs, bins=12, range=(0, 256))
    vh = (vh / (vh.sum() + 1e-6)).astype(np.float32)
    return hh, vh


def lab_grid(bgr: np.ndarray, cells: int = 10) -> np.ndarray:
    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    out = []
    step = N // cells
    for r in range(cells):
        for c in range(cells):
            mm = MASK[r * step:(r + 1) * step, c * step:(c + 1) * step]
            if mm.sum() < 4:
                out.extend([0.0, 0.0, 0.0]); continue
            sub = lab[r * step:(r + 1) * step, c * step:(c + 1) * step]
            out.extend((sub * mm[..., None]).sum(axis=(0, 1)) / mm.sum())
    return np.asarray(out, dtype=np.float32)


def hog_feature(bgr: np.ndarray, cells: int = 5, bins: int = 8) -> np.ndarray:
    g = cv2.GaussianBlur(gray_of(bgr), (5, 5), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / 180.0 * bins
    out = []
    step = N // cells
    for r in range(cells):
        for c in range(cells):
            mm = MASK[r * step:(r + 1) * step, c * step:(c + 1) * step]
            a = ang[r * step:(r + 1) * step, c * step:(c + 1) * step][mm]
            w = mag[r * step:(r + 1) * step, c * step:(c + 1) * step][mm]
            if a.size == 0:
                out.extend([0.0] * bins); continue
            bi = np.floor(a).astype(int) % bins
            hist = np.bincount(bi, weights=w, minlength=bins).astype(np.float32)
            hist /= (np.linalg.norm(hist) + 1e-6)
            out.extend(hist)
    return np.asarray(out, dtype=np.float32)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _inter(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.minimum(a, b).sum())


def patch_features(bgr: np.ndarray) -> dict:
    """96x96 头像 patch 的颜色/结构特征；另带平均饱和度用于 gray（灰化/阵亡）判定。"""
    hh, vh = hue_val_hist(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[..., 1][MASK]
    v = hsv[..., 2][MASK]
    return dict(
        hue=hh, val=vh, lab=lab_grid(bgr), hog=hog_feature(bgr),
        sat_mean=float(s.mean()), val_mean=float(v.mean()),
    )


def compare_features(pf: dict, tf: dict) -> dict:
    return dict(
        hue=_inter(pf["hue"], tf["hue"]),      # 颜色：饱和色相直方图交集，0..1
        val=_inter(pf["val"], tf["val"]),      # 亮度直方图交集（辅助）
        lab=_cos(pf["lab"], tf["lab"]),        # 空间颜色布局余弦（辅助）
        hog=_cos(pf["hog"], tf["hog"]),        # 梯度方向直方图余弦（结构）
    )


# ======================================================================================
# 模板加载
# ======================================================================================
def _read_rgba_template(path: Path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"cannot read template {path}")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    elif im.shape[2] == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
    bgr = im[:, :, :3].copy()
    alpha = im[:, :, 3].astype(np.float32) / 255.0
    if bgr.shape[0] != N or bgr.shape[1] != N:
        bgr = cv2.resize(bgr, (N, N), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (N, N), interpolation=cv2.INTER_AREA)
    return bgr, alpha


def load_templates(template_dir: str | Path | None = None, include_examples: bool = False):
    """读取模板目录（manifest.json + *.png）。返回 list[dict]（保持 manifest 里的角色顺序）。"""
    d = Path(template_dir) if template_dir else DEFAULT_TEMPLATE_DIR
    manifest_path = d / "manifest.json"
    files = []
    names = {}
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        for role in man.get("roles", []):
            files.append((role["key"], role.get("name", role["key"]), role.get("file", role["key"] + ".png")))
            names[role["key"]] = role.get("name", role["key"])
    else:
        for p in sorted(d.glob("*.png")):
            if p.name in ("preview.png",):
                continue
            files.append((p.stem, p.stem, p.name))
    if include_examples and (d / "examples").exists():
        for p in sorted((d / "examples").glob("*.png")):
            files.append((p.stem, p.stem, "examples/" + p.name))
    templates = []
    for key, name, rel in files:
        p = d / rel
        bgr, alpha = _read_rgba_template(p)
        feat = patch_features(bgr)
        templates.append(dict(key=key, name=name, file=str(p), image=bgr, alpha=alpha,
                              gray=gray_of(bgr), feat=feat))
    if not templates:
        raise RuntimeError(f"no templates found in {d}; run `prototype.py build-defaults` first")
    return templates


def _load_manifest(template_dir: Path | None = None) -> dict:
    d = Path(template_dir) if template_dir else DEFAULT_TEMPLATE_DIR
    p = d / "manifest.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def save_template_rgba(bgr: np.ndarray, path: str | Path):
    """保存 96x96 RGBA：圆外透明（alpha=BASE），圆外 RGB 清零，不含任何背景/UID。"""
    bgr = bgr.copy()
    alpha = (BASE * 255).astype(np.uint8)
    bgr[BASE == 0] = 0
    rgba = np.dstack([bgr, alpha])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), rgba)


def template_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ======================================================================================
# 决策
# ======================================================================================
def _default_thresholds():
    return dict(DEFAULT_THRESHOLDS)


def decide_from_scores(per_role: dict, sat_mean: float, thresholds: dict | None = None) -> dict:
    """per_role: {role: {hue,val,lab,hog,ncc}}；返回决策字典（不含几何）。"""
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    roles = list(per_role.keys())
    gray = sat_mean < th["gray_sat"]
    if gray:
        scores = {r: W_GRAY["ncc"] * max(0.0, per_role[r]["ncc"]) + W_GRAY["hog"] * per_role[r]["hog"] for r in roles}
        T = th["gray_accept"]; M = th["gray_margin"]; ncc_gate = th["gray_ncc_gate"]
        mode = "gray"
    else:
        scores = {r: (W_COLOR["hue"] * per_role[r]["hue"] + W_COLOR["ncc"] * max(0.0, per_role[r]["ncc"])
                      + W_COLOR["hog"] * per_role[r]["hog"] + W_COLOR["lab"] * per_role[r]["lab"]) for r in roles}
        T = th["color_accept"]; M = th["color_margin"]; ncc_gate = th["color_ncc_gate"]
        mode = "color"
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_role, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top - second
    ncc_top = max(max(0.0, per_role[r]["ncc"]) for r in roles)
    reasons = []
    if top < T:
        reasons.append(f"top_score<{T:.2f}")
    if margin < M:
        reasons.append(f"margin<{M:.2f}")
    if ncc_gate is not None and ncc_top < ncc_gate:
        reasons.append(f"structure_ncc<{ncc_gate:.2f}")
    accepted = (len(reasons) == 0)
    confidence = float(min(1.0, max(0.0, (top - T) / (1.0 - T)))) if accepted else 0.0
    return dict(mode=mode, gray=bool(gray), accepted=bool(accepted),
                best_role=best_role if accepted else None,
                proposed_role=best_role,
                top_score=round(float(top), 4), second_score=round(float(second), 4),
                margin=round(float(margin), 4),
                confidence=round(confidence, 4),
                decision="known" if accepted else "unknown",
                reject_reasons=reasons,
                role_scores={r: round(float(v), 4) for r, v in sorted(scores.items(), key=lambda kv: -kv[1])})


def classify_patch(patch_bgr: np.ndarray, templates, thresholds: dict | None = None) -> dict:
    """对任意已归一化的 96x96 头像 patch 打分并决策（供 evaluate / 二次开发直接调用）。"""
    pf = patch_features(patch_bgr)
    gp = gray_of(patch_bgr)
    per_role = {}
    for t in templates:
        sims = compare_features(pf, t["feat"])
        sims["ncc"] = ncc_masked(gp, t["gray"])
        per_role[t["key"]] = sims
    out = decide_from_scores(per_role, pf["sat_mean"], thresholds)
    out.update(sat_mean=round(pf["sat_mean"], 2), per_role=per_role)
    return out


# ======================================================================================
# 几何检测
# ======================================================================================
def detect_wheel_anchors(frame: np.ndarray):
    """在左下角用 Hough 圆 + 4 槽固定布局偏移找轮盘 4 个中心。返回 [top,left,bottom,right] 或 None。

    适用于 2560x1440（按 H/1440 缩放其它分辨率）。观测到轮盘位置/大小会随 UI 状态漂移
    （如 calibration/lockswitch-before.png 整体左移 ~55px、头像略小），所以识别前先检测锚点；
    检测不到时调用方会回退到标称坐标。左上/顶槽要求 y 在画面上方区域。
    """
    H, W = frame.shape[:2]
    s = H / 1440.0
    x0, y0, x1, y1 = 0, int(H * 0.62), int(W * 0.25), H
    sub = frame[y0:y1, x0:x1]
    g = cv2.medianBlur(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), 5)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=max(10, int(35 * s)),
                          param1=110, param2=22,
                          minRadius=max(8, int(H * 0.022)), maxRadius=max(12, int(H * 0.055)))
    cands = []
    if cs is not None:
        for c in np.round(cs[0]).astype(int):
            cands.append((int(c[0] + x0), int(c[1] + y0), int(c[2])))
    if len(cands) < 4:
        return None
    best = None
    for i, (tx, ty, tr) in enumerate(cands):
        if ty > 1150 * s:
            continue
        used = {i}
        centers = {0: (tx, ty)}
        total_d = 0.0
        ok = True
        for k, (ox, oy) in enumerate(WHEEL_LAYOUT[1:]):
            px, py = tx + ox * s, ty + oy * s
            bj, bd = None, 1e9
            for j, (cx, cy, cr) in enumerate(cands):
                if j in used:
                    continue
                d = math.hypot(cx - px, cy - py)
                if d < bd:
                    bd, bj = d, j
            if bj is None or bd > 30 * s:
                ok = False
                break
            used.add(bj)
            centers[k + 1] = (cands[bj][0], cands[bj][1])
            total_d += bd
        if ok and (best is None or total_d < best[0]):
            best = (total_d, centers)
    if best is None:
        return None
    return [best[1][k] for k in range(4)]


def detect_selector_avatars(frame: np.ndarray):
    """在教程选择条区域自动找 4 个头像圆（Hough + 行内等距 4 连圆 + 紫/金环颜色过滤）。

    返回 [(cx,cy,r)*4] 按 x 升序，或 None。已验证：2560x1440 整屏教程、1821x1072/1831x1014
    用户截图、1220x400 放大选择条、500x220 小选择条；327x119 的极小缩略图检测不到，
    可改用 `--center cx,cy --radius r` 手动指定。
    """
    H, W = frame.shape[:2]
    x0, y0 = int(0.03 * W), int(0.04 * H)
    x1, y1 = int(0.97 * W), int(0.68 * H)
    sub = frame[y0:y1, x0:x1]
    g = cv2.medianBlur(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), 5)
    if H >= 700:      # 整屏截图
        rmin, rmax = max(10, int(0.018 * H)), int(0.072 * H)
    else:             # 只截了选择条
        rmin, rmax = max(6, int(0.15 * H)), int(0.30 * H)
    cs = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(6, int(0.55 * rmin)),
                          param1=110, param2=26, minRadius=rmin, maxRadius=rmax)
    if cs is None:
        return None
    cands = [(int(c[0] + x0), int(c[1] + y0), int(c[2])) for c in np.round(cs[0]).astype(int)]

    def ring_frac(cx, cy, r):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hh, ww = frame.shape[:2]
        ax0, ax1 = max(0, int(cx - 1.15 * r)), min(ww, int(cx + 1.15 * r))
        ay0, ay1 = max(0, int(cy - 1.15 * r)), min(hh, int(cy + 1.15 * r))
        ssub = hsv[ay0:ay1, ax0:ax1]
        yy, xx = np.mgrid[ay0:ay1, ax0:ax1]
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ann = (rr > 0.80 * r) & (rr < 1.08 * r)
        hh_ = ssub[..., 0][ann]; ss_ = ssub[..., 1][ann]
        ring = (ss_ > 70) & (((hh_ > 125) & (hh_ < 175)) | ((hh_ > 8) & (hh_ < 38)))
        return float(ring.mean())

    rf = {c: ring_frac(*c) for c in cands}
    pts = sorted(cands, key=lambda c: c[0])
    if len(pts) < 4:
        return None
    best = None

    def near(r_ref, tx, ty, mr, tol_x=0.22, tol_y=0.35):
        out = []
        for c in pts:
            if abs(c[0] - tx) <= tol_x * mr and abs(c[1] - ty) <= tol_y * mr \
                    and 0.60 * r_ref <= c[2] <= 1.45 * r_ref and rf[c] >= 0.16:
                out.append(c)
        return out

    for a in pts:
        if rf[a] < 0.20:
            continue
        for b in pts:
            dx = b[0] - a[0]
            mr = (a[2] + b[2]) / 2.0
            if dx < 2.35 * mr or dx > 3.35 * mr:
                continue
            if abs(b[1] - a[1]) > 0.35 * mr:
                continue
            if b[2] < 0.60 * a[2] or b[2] > 1.45 * a[2] or rf[b] < 0.16:
                continue
            sp = dx
            ay = (a[1] + b[1]) / 2.0
            for c in near(a[2], b[0] + sp, ay, mr):
                for d in near(a[2], c[0] + sp, ay, mr):
                    win = [a, b, c, d]
                    xs = [q[0] for q in win]; rs = [q[2] for q in win]; ys = [q[1] for q in win]
                    gaps = [xs[k + 1] - xs[k] for k in range(3)]
                    yspread = max(ys) - min(ys)
                    mr2 = float(np.mean(rs))
                    score = sum(rs) + 2.5 * mr2 * sum(rf[q] for q in win) \
                        - 2.5 * (max(gaps) - min(gaps)) - 4.0 * yspread \
                        - 1.2 * abs(sum(gaps) / 3.0 - 2.85 * mr2)
                    if best is None or score > best[0]:
                        best = (score, win)
    if best is None:
        return None
    return [(int(q[0]), int(q[1]), int(q[2])) for q in best[1]]


# ======================================================================================
# 槽位对齐 + 识别
# ======================================================================================
def _score_geometry(gimg, cx0, cy0, r0, sxy, sr, templates):
    """在 (dx,dy,dr) 上搜索使 max_role NCC 最大的几何；step2 粗搜 + ±2 step1 精修。"""
    best = (-9.0, 0, 0, 0)
    tg = [(t["gray"], t["key"]) for t in templates]
    for dy in range(-sxy, sxy + 1, 2):
        for dx in range(-sxy, sxy + 1, 2):
            for dr in range(-sr, sr + 1, 2):
                p = gray_of(sample_avatar(gimg, cx0 + dx, cy0 + dy, r0 + dr))
                for g, _ in tg:
                    s = ncc_masked(p, g)
                    if s > best[0]:
                        best = (s, dx, dy, dr)
    _, dx0, dy0, dr0 = best
    for dy in range(dy0 - 2, dy0 + 3):
        for dx in range(dx0 - 2, dx0 + 3):
            for dr in range(dr0 - 2, dr0 + 3):
                p = gray_of(sample_avatar(gimg, cx0 + dx, cy0 + dy, r0 + dr))
                for g, _ in tg:
                    s = ncc_masked(p, g)
                    if s > best[0]:
                        best = (s, dx, dy, dr)
    return best


def recognize_slot(frame: np.ndarray, cx0: float, cy0: float, r0: float,
                   templates, sxy: int = WHEEL_SXY, sr: int = WHEEL_SR,
                   thresholds: dict | None = None, slot_index: int | None = None) -> dict:
    """识别一个槽位：先对齐几何（NCC 最大），再在最优位置算组合分 + 决策。"""
    best = _score_geometry(frame, cx0, cy0, r0, sxy, sr, templates)
    _, dx, dy, dr = best
    cx, cy, R = cx0 + dx, cy0 + dy, r0 + dr
    patch = sample_avatar(frame, cx, cy, R)
    pf = patch_features(patch)
    gp = gray_of(patch)
    per_role = {}
    for t in templates:
        sims = compare_features(pf, t["feat"])
        sims["ncc"] = ncc_masked(gp, t["gray"])
        per_role[t["key"]] = sims
    dec = decide_from_scores(per_role, pf["sat_mean"], thresholds)
    out = dict(slot_index=slot_index, center=[round(float(cx), 1), round(float(cy), 1)],
               radius=round(float(R), 2), sat_mean=round(pf["sat_mean"], 2),
               align_ncc=round(float(best[0]), 4), per_role=per_role)
    out.update(dec)
    return out


def recognize_wheel(frame: np.ndarray, templates, anchors=None, geometry: str = "auto",
                    scale: float | None = None, thresholds: dict | None = None,
                    r0: float | None = None, sxy: int | None = None, sr: int | None = None) -> dict:
    """识别轮盘 4 槽（slot1 顶 / slot2 左 / slot3 下 / slot4 右）。

    anchors: None=自动检测（失败回退标称）；显式传入 4 个 (x,y) 可覆盖
             （放大裁图如 hud-party.png 需手动给中心，并配 r0≈42, sxy≈14, sr≈8）。
    geometry: 'auto' 先 Hough 检测锚点再回退标称；'nominal' 直接用 2560x1440 标称坐标。
    r0/sxy/sr: 覆盖匹配半径与搜索范围（默认按 scale 从 2560x1440 的 26/14/6 缩放）。
    """
    H, W = frame.shape[:2]
    s = (H / 1440.0) if scale is None else float(scale)
    used = "given"
    if anchors is None:
        if geometry == "auto":
            anchors = detect_wheel_anchors(frame)
            used = "hough" if anchors is not None else "nominal"
        else:
            used = "nominal"
        if anchors is None:
            anchors = [(x * s, y * s) for x, y in WHEEL_ANCHORS_2560]
    if isinstance(anchors, dict):
        anchors = [anchors[i] for i in range(4)]
    r0 = (WHEEL_R0 * s) if r0 is None else float(r0)
    sxy = max(6, int(round(WHEEL_SXY * s))) if sxy is None else int(sxy)
    sr = max(3, int(round(WHEEL_SR * s))) if sr is None else int(sr)
    slots = []
    for i in range(4):
        cx, cy = anchors[i][0], anchors[i][1]
        slots.append(recognize_slot(frame, cx, cy, r0, templates, sxy=sxy, sr=sr,
                                    thresholds=thresholds, slot_index=i + 1))
    return dict(frame=f"<array {W}x{H}>", anchors_source=used,
                anchors=[[round(float(a[0]), 1), round(float(a[1]), 1)] for a in anchors],
                scale=s, slots=slots)


def recognize_selector(frame: np.ndarray, templates, circles=None,
                       thresholds: dict | None = None) -> dict:
    """识别教程选择条 4 个头像。circles=None 时自动检测（失败会抛 RuntimeError）。"""
    if circles is None:
        circles = detect_selector_avatars(frame)
        if circles is None:
            raise RuntimeError(
                "selector avatars not auto-detected; pass circles=[(cx,cy,r)*4] or use "
                "recognize_slot() with manual coordinates")
        circles = sorted(circles, key=lambda c: c[0])
    r_med = float(np.median([c[2] for c in circles]))
    r0 = 0.82 * r_med
    slots = []
    for i, (cx, cy, _r) in enumerate(circles):
        slots.append(recognize_slot(frame, cx, cy, r0, templates, sxy=4, sr=4,
                                    thresholds=thresholds, slot_index=i + 1))
    return dict(anchors_source="hough" if circles is not None else "given",
                circles=[[int(c[0]), int(c[1]), int(c[2])] for c in circles],
                slots=slots)


# ======================================================================================
# 模板建立 / 注册
# ======================================================================================
def _write_manifest(template_dir: Path, manifest: dict):
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def build_default_templates(out_dir: str | Path | None = None):
    """从 .scratch/user-images 的高分辨率教程选择条裁图重建 4 个默认模板与 manifest。"""
    out = Path(out_dir) if out_dir else DEFAULT_TEMPLATE_DIR
    out.mkdir(parents=True, exist_ok=True)
    user_dir = HERE.parents[1] / "user-images"       # HERE=.scratch/team/portraits -> .scratch/user-images
    roles = []
    for key in ROLE_ORDER_DEFAULT:
        src = DEFAULT_TEMPLATE_SOURCES[key]
        img = cv2.imread(str(user_dir / src["file"]))
        if img is None:
            raise FileNotFoundError(str(user_dir / src["file"]))
        patch = sample_avatar(img, src["cx"], src["cy"], src["r"])
        path = out / f"{key}.png"
        save_template_rgba(patch, path)
        roles.append(dict(key=key, name=src["name"], file=path.name,
                          source=dict(kind="tutorial-selector-big", frame="../user-images/" + src["file"],
                                      center=[src["cx"], src["cy"]], crop_radius=src["r"]),
                          sha256=template_sha256(path)))
    manifest = dict(
        name="silver-city-autopilot role portraits",
        version=VERSION, canvas=[N, N], mask_radius=MASK_RADIUS,
        badge_wedge=dict(angle_deg=list(BADGE_ANGLE), min_radius=BADGE_MIN_R, note="轮盘序号徽章遮挡区，匹配时忽略"),
        roles=roles,
        weights=dict(color=W_COLOR, gray=W_GRAY),
        thresholds=DEFAULT_THRESHOLDS,
        enrolled_thresholds=ENROLLED_THRESHOLDS,
        wheel=dict(anchors_2560=WHEEL_ANCHORS_2560, layout_offsets=WHEEL_LAYOUT,
                   match_radius_2560=WHEEL_R0, search_xy=WHEEL_SXY, search_r=WHEEL_SR,
                   note="教程选择条头像是放大脸部特写，轮盘是更广胸像；模板匹配轮盘只取中心 ~62% 区域 (R≈26@2560x1440)"),
        selector=dict(centers_2560=SELECTOR_CENTERS_2560, match_radius_2560=SELECTOR_R0_2560,
                      note="整屏 2560 教程默认几何；其它分辨率用 detect_selector_avatars 自动检测，R=0.82*median(Hough r)"),
        provenance=dict(note="模板为教程选择条头像的圆内裁剪；不含 UID、整屏、外环、序号徽章；已做圆形透明 alpha"),
    )
    _write_manifest(out, manifest)
    _make_preview(out, roles)
    return manifest


def _make_preview(template_dir: Path, roles: list, bg=(24, 22, 28)):
    tiles = []
    for r in roles:
        im = cv2.imread(str(template_dir / r["file"]), cv2.IMREAD_UNCHANGED)
        bgr = im[:, :, :3].astype(np.float32); a = im[:, :, 3:4].astype(np.float32) / 255.0
        comp = (bgr * a + np.array(bg, dtype=np.float32) * (1 - a)).astype(np.uint8)
        comp = cv2.resize(comp, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(comp, r["key"], (8, 184), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(comp)
    if tiles:
        cv2.imwrite(str(template_dir / "preview.png"), np.hstack(tiles))


def enroll_from_selector(frame_path: str | Path, key: str, name: str | None = None,
                         index="auto", out_dir: str | Path | None = None,
                         crop_radius: float | None = None, center: tuple | None = None,
                         thresholds: dict | None = None, quiet: bool = False):
    """从教程截图注册一个新角色模板。

    index: 0..3（按 x 从左到右；= 教程页面上带大装饰环/标题的那个）或 'auto'（取 Hough 半径最大者，
           是启发式：entry/char2/3/4/image-4/5 对；tutorial-full 的雾宁识别不出来，请显式给 0）。
    center+crop_radius: 自动检测失败（如 327x119 缩略图）时可手动指定。
    """
    out = Path(out_dir) if out_dir else DEFAULT_TEMPLATE_DIR
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(frame_path))
    if img is None:
        raise FileNotFoundError(str(frame_path))
    det = None
    if center is not None:
        cx, cy = float(center[0]), float(center[1])
        Rc = float(crop_radius) if crop_radius else 38.5
        pick = None
    else:
        det = detect_selector_avatars(img)
        if det is None:
            raise RuntimeError("no selector avatars detected; pass center=(cx,cy), crop_radius=R")
        det = sorted(det, key=lambda c: c[0])
        if index == "auto":
            pick = int(np.argmax([c[2] for c in det]))
        else:
            pick = int(index)
            if not 0 <= pick < len(det):
                raise ValueError(f"index {index} out of range (detected {len(det)} avatars)")
        cx, cy = float(det[pick][0]), float(det[pick][1])
        Rc = float(crop_radius) if crop_radius else 0.80 * float(np.median([c[2] for c in det]))
    patch = sample_avatar(img, cx, cy, Rc)
    path = out / f"{key}.png"
    save_template_rgba(patch, path)
    # update manifest
    man = _load_manifest(out)
    if not man:
        man = dict(name="silver-city-autopilot role portraits", version=VERSION, canvas=[N, N],
                   mask_radius=MASK_RADIUS, badge_wedge=dict(angle_deg=list(BADGE_ANGLE), min_radius=BADGE_MIN_R),
                   roles=[], weights=dict(color=W_COLOR, gray=W_GRAY),
                   thresholds=DEFAULT_THRESHOLDS, enrolled_thresholds=ENROLLED_THRESHOLDS)
    role = dict(key=key, name=name or key, file=path.name,
                source=dict(kind="tutorial-screenshot", frame=os.path.basename(str(frame_path)),
                            center=[round(cx, 1), round(cy, 1)], crop_radius=round(Rc, 2),
                            selector_index=pick),
                sha256=template_sha256(path),
                recommended_thresholds=ENROLLED_THRESHOLDS)
    roles = [r for r in man.get("roles", []) if r.get("key") != key]
    roles.append(role)
    man["roles"] = roles
    _write_manifest(out, man)
    _make_preview(out, roles)
    info = dict(key=key, name=role["name"], file=str(path), center=[round(cx, 1), round(cy, 1)],
                crop_radius=round(Rc, 2), index=pick, auto_index=(index == "auto"))
    if not quiet:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if index == "auto":
            print("[hint] index=auto 是取 Hough 半径最大的头像（教程页大装饰环）。"
                  "若页面不对，请显式传 --index 0..3。")
    return info


def enroll_from_patch(patch_path: str | Path, key: str, name: str | None = None,
                      out_dir: str | Path | None = None, quiet: bool = False):
    """从已裁好的头像方图（任意尺寸，自动缩到 96x96）注册模板：供用户点选/截图工具接入。"""
    out = Path(out_dir) if out_dir else DEFAULT_TEMPLATE_DIR
    out.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(patch_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(str(patch_path))
    if im.ndim == 2:
        bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    elif im.shape[2] == 4:
        bgr = im[:, :, :3].copy()
    else:
        bgr = im.copy()
    if bgr.shape[:2] != (N, N):
        bgr = cv2.resize(bgr, (N, N), interpolation=cv2.INTER_AREA)
    path = out / f"{key}.png"
    save_template_rgba(bgr, path)
    man = _load_manifest(out) or dict(name="silver-city-autopilot role portraits", version=VERSION,
                                      canvas=[N, N], mask_radius=MASK_RADIUS, roles=[],
                                      weights=dict(color=W_COLOR, gray=W_GRAY),
                                      thresholds=DEFAULT_THRESHOLDS,
                                      enrolled_thresholds=ENROLLED_THRESHOLDS)
    role = dict(key=key, name=name or key, file=path.name,
                source=dict(kind="patch", frame=os.path.basename(str(patch_path))),
                sha256=template_sha256(path), recommended_thresholds=ENROLLED_THRESHOLDS)
    roles = [r for r in man.get("roles", []) if r.get("key") != key]
    roles.append(role)
    man["roles"] = roles
    _write_manifest(out, man)
    _make_preview(out, roles)
    info = dict(key=key, name=role["name"], file=str(path))
    if not quiet:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


# ======================================================================================
# CLI 输出辅助
# ======================================================================================
def _slot_line(i, s):
    role = s["best_role"]
    if role:
        return (f"  slot{i}: {role:<8s} score={s['top_score']:.3f} margin={s['margin']:.3f} "
                f"conf={s['confidence']:.2f} mode={s['mode']} cx,cy,R={s['center']},{s['radius']}")
    return (f"  slot{i}: UNKNOWN  (best={s['proposed_role']} score={s['top_score']:.3f} "
            f"margin={s['margin']:.3f} mode={s['mode']} reasons={','.join(s['reject_reasons'])})")


def _arrow(i):
    return ["slot1顶", "slot2左", "slot3下", "slot4右"][i - 1] if i <= 4 else str(i)


def main(argv=None):
    ap = argparse.ArgumentParser(description="角色头像识别原型 (silver-city-autopilot)")
    ap.add_argument("--templates", default=str(DEFAULT_TEMPLATE_DIR), help="模板目录")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="列出已加载模板")
    p = sub.add_parser("recognize-wheel", help="识别一帧的轮盘 4 槽")
    p.add_argument("--frame", required=True)
    p.add_argument("--geometry", choices=["auto", "nominal"], default="auto")
    p.add_argument("--anchors", default=None, help="手动 4 个中心: x,y;x,y;x,y;x,y")
    p.add_argument("--json", action="store_true")
    p.add_argument("--relaxed", action="store_true", help="使用低分辨率截图注册模板的放宽阈值")
    p = sub.add_parser("recognize-selector", help="识别教程选择条 4 头像")
    p.add_argument("--frame", required=True)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("enroll", help="从教程截图注册新角色模板")
    p.add_argument("--frame", required=True)
    p.add_argument("--index", default="auto", help="0..3 或 auto（见 help）")
    p.add_argument("--key", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--out", default=str(DEFAULT_TEMPLATE_DIR))
    p.add_argument("--center", default=None, help="自动检测失败时: cx,cy")
    p.add_argument("--crop-radius", type=float, default=None)
    p = sub.add_parser("enroll-patch", help="从已裁好的头像方图注册模板")
    p.add_argument("--patch", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--out", default=str(DEFAULT_TEMPLATE_DIR))
    p = sub.add_parser("build-defaults", help="重建 4 个默认模板与 manifest")
    p.add_argument("--out", default=str(DEFAULT_TEMPLATE_DIR))

    args = ap.parse_args(argv)
    if args.cmd == "list":
        ts = load_templates(args.templates)
        man = _load_manifest(Path(args.templates))
        for t in ts:
            src = next((r.get("source") for r in man.get("roles", []) if r.get("key") == t["key"]), {})
            print(f"{t['key']:<8s} {t['name']:<6s} {t['file']}  source={src}")
        return 0
    if args.cmd == "build-defaults":
        man = build_default_templates(args.out)
        print(f"built {len(man['roles'])} templates in {args.out}")
        return 0
    if args.cmd == "enroll":
        enroll_from_selector(args.frame, args.key, args.name, index=(args.index if args.index == "auto" else int(args.index)),
                             out_dir=args.out,
                             center=tuple(map(float, args.center.split(","))) if args.center else None,
                             crop_radius=args.crop_radius)
        return 0
    if args.cmd == "enroll-patch":
        enroll_from_patch(args.patch, args.key, args.name, out_dir=args.out)
        return 0
    if args.cmd == "recognize-wheel":
        if not os.path.exists(args.frame):
            print(f"frame not found: {args.frame}", file=sys.stderr); return 2
        frame = cv2.imread(args.frame)
        if frame is None:
            print(f"cannot read frame: {args.frame}", file=sys.stderr); return 2
        ts = load_templates(args.templates)
        anchors = None
        if args.anchors:
            anchors = [tuple(map(float, part.split(","))) for part in args.anchors.split(";")]
        thresholds = ENROLLED_THRESHOLDS if args.relaxed else None
        res = recognize_wheel(frame, ts, anchors=anchors, geometry=args.geometry, thresholds=thresholds)
        res["frame"] = args.frame
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=1)); return 0
        print(f"frame: {args.frame}  anchors={res['anchors_source']} {res['anchors']}")
        for i, s in enumerate(res["slots"]):
            print(_slot_line(i + 1, s))
        return 0
    if args.cmd == "recognize-selector":
        frame = cv2.imread(args.frame)
        if frame is None:
            print(f"cannot read frame: {args.frame}", file=sys.stderr); return 2
        ts = load_templates(args.templates)
        res = recognize_selector(frame, ts)
        res["frame"] = args.frame
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=1)); return 0
        print(f"frame: {args.frame}  circles={res['circles']}")
        for i, s in enumerate(res["slots"]):
            print(_slot_line(i + 1, s))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
