import textwrap
from typing import Dict, List, Any, Tuple
import cv2
import numpy as np


def _crop_and_resize_cover(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    target_aspect = target_w / float(target_h)
    src_aspect = w / float(h)

    if src_aspect > target_aspect:
        new_w = int(h * target_aspect)
        x1 = (w - new_w) // 2
        sliced = img[:, x1: x1 + new_w].copy()
    else:
        new_h = int(w / target_aspect)
        y1 = (h - new_h) // 2
        sliced = img[y1: y1 + new_h, :].copy()

    return cv2.resize(sliced, dsize=(target_w, target_h), interpolation=cv2.INTER_AREA)


def _apply_mood_grade_and_edges(img: np.ndarray, sentiment_label: str) -> np.ndarray:
    graded = img.astype(np.float32)
    if sentiment_label == "POSITIVE":
        graded[:, :, 0] *= 0.95
        graded[:, :, 1] *= 1.05
        graded[:, :, 2] *= 1.12
    else:
        graded[:, :, 0] *= 1.12
        graded[:, :, 1] *= 0.92
        graded[:, :, 2] *= 0.98

    graded = np.clip(graded, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(graded, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 90, 190)
    edge_colored = np.zeros_like(graded)
    edge_tint = (180, 230, 255) if sentiment_label == "POSITIVE" else (210, 160, 140)
    edge_colored[edges > 0] = edge_tint

    return cv2.addWeighted(graded, 0.92, edge_colored, 0.08, 0)


def _blend_glass_panel(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    tint_bgr: Tuple[int, int, int] = (18, 18, 24),
    alpha: float = 0.72,
) -> None:
    h, w = canvas.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return

    roi = canvas[y1:y2, x1:x2].copy()
    blurred = cv2.GaussianBlur(roi, (25, 25), 0)
    overlay = np.full_like(roi, tint_bgr, dtype=np.uint8)
    canvas[y1:y2, x1:x2] = cv2.addWeighted(blurred, 1.0 - alpha, overlay, alpha, 0)


def _draw_centered_text(
    canvas: np.ndarray,
    text: str,
    center_x: int,
    y: int,
    font: int,
    scale: float,
    color: Tuple[int, int, int],
    thickness: int = 2,
    shadow: bool = True,
) -> int:
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = center_x - tw // 2
    if shadow:
        cv2.putText(canvas, text, (x + 2, y + 2), font, scale, (10, 10, 10), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return th


def render_book_cover(nlp_result: Dict[str, Any], clip_result: Dict[str, Any]) -> np.ndarray:
    W, H = 800, 1120
    raw_bg = cv2.imread(clip_result["selected_path"])
    base = _crop_and_resize_cover(raw_bg, W, H)

    sentiment = nlp_result["sentiment"]
    is_pos = sentiment["label"] == "POSITIVE"
    accent_bgr = (110, 215, 255) if is_pos else (110, 130, 255)

    canvas = _apply_mood_grade_and_edges(base, sentiment["label"])

    cv2.rectangle(canvas, (28, 28), (W - 28, H - 28), accent_bgr, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (38, 38), (W - 38, H - 38), (225, 225, 225), 1, cv2.LINE_AA)

    themes = [t["keyword"].upper() for t in nlp_result.get("themes", [])[:2]]
    theme_banner = " / ".join(themes) if themes else "ORIGINAL EDITION"
    _blend_glass_panel(canvas, 180, 62, W - 180, 114, tint_bgr=(16, 18, 26), alpha=0.76)
    cv2.rectangle(canvas, (180, 62), (W - 180, 114), accent_bgr, 1, cv2.LINE_AA)
    _draw_centered_text(
        canvas,
        f"THEME: {theme_banner}",
        W // 2,
        95,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        accent_bgr,
        2,
    )

    title_lines = textwrap.wrap(nlp_result["title"].upper(), width=18)[:3]
    panel_h = 128 + len(title_lines) * 62
    _blend_glass_panel(canvas, 64, 150, W - 64, 150 + panel_h, tint_bgr=(14, 16, 24), alpha=0.68)
    cv2.line(canvas, (110, 172), (W - 110, 172), accent_bgr, 2, cv2.LINE_AA)

    cur_y = 230
    for line in title_lines:
        _draw_centered_text(
            canvas,
            line,
            W // 2,
            cur_y,
            cv2.FONT_HERSHEY_DUPLEX,
            1.35,
            (250, 250, 250),
            3,
        )
        cur_y += 62

    mood_str = f"A {sentiment['mood'].upper()} TALE  |  AI SENTIMENT: {sentiment['label']} ({int(sentiment['score']*100)}%)"
    _draw_centered_text(
        canvas,
        mood_str,
        W // 2,
        cur_y + 4,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (205, 215, 230),
        1,
    )
    cv2.line(canvas, (160, 150 + panel_h - 18), (W - 160, 150 + panel_h - 18), accent_bgr, 2, cv2.LINE_AA)

    medallion_y = 590
    cv2.circle(canvas, (W // 2, medallion_y), 46, accent_bgr, 2, cv2.LINE_AA)
    cv2.circle(canvas, (W // 2, medallion_y), 36, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.circle(canvas, (W // 2, medallion_y), 8, accent_bgr, -1, cv2.LINE_AA)

    _blend_glass_panel(canvas, 64, 710, W - 64, H - 64, tint_bgr=(12, 14, 20), alpha=0.80)
    cv2.rectangle(canvas, (64, 710), (W - 64, H - 64), (90, 100, 120), 1, cv2.LINE_AA)

    excerpt_lines = textwrap.wrap(nlp_result["raw_text"], width=54)[:4]
    ey = 755
    for idx, eline in enumerate(excerpt_lines):
        if idx == len(excerpt_lines) - 1 and len(nlp_result["raw_text"]) > 210:
            eline = eline[:50].rstrip() + '..."'
        elif idx == len(excerpt_lines) - 1:
            eline = eline + '"'
        if idx == 0:
            eline = '"' + eline
        _draw_centered_text(
            canvas,
            eline,
            W // 2,
            ey,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (230, 232, 238),
            1,
            shadow=False,
        )
        ey += 30

    cv2.line(canvas, (100, 888), (W - 100, 888), (80, 90, 110), 1, cv2.LINE_AA)

    entities = nlp_result.get("entities", {})
    per_list = ", ".join(entities.get("PER", [])[:3]) or "N/A"
    loc_list = ", ".join(entities.get("LOC", [])[:3]) or "N/A"
    org_list = ", ".join(entities.get("ORG", [])[:2]) or "N/A"

    cv2.putText(canvas, f"CHARACTERS (PER): {per_list}", (92, 924), cv2.FONT_HERSHEY_SIMPLEX, 0.50, accent_bgr, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"LOCATIONS  (LOC): {loc_list}", (92, 954), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 235, 190), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"GROUPS     (ORG): {org_list}", (92, 984), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 205, 175), 1, cv2.LINE_AA)

    _draw_centered_text(
        canvas,
        "DESIGNED AUTONOMOUSLY WITH HUGGING FACE NLP + CLIP & OPENCV",
        W // 2,
        1030,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (175, 185, 200),
        1,
        shadow=False,
    )

    return canvas


def render_news_poster(nlp_result: Dict[str, Any], clip_result: Dict[str, Any]) -> np.ndarray:
    W, H = 960, 1080
    raw_bg = cv2.imread(clip_result["selected_path"])
    base = _crop_and_resize_cover(raw_bg, W, H)

    sentiment = nlp_result["sentiment"]
    is_pos = sentiment["label"] == "POSITIVE"
    banner_bgr = (35, 145, 45) if is_pos else (35, 35, 205)
    accent_bgr = (120, 240, 150) if is_pos else (95, 185, 255)

    canvas = _apply_mood_grade_and_edges(base, sentiment["label"])

    cv2.rectangle(canvas, (0, 0), (W, 92), (16, 18, 24), -1)
    cv2.rectangle(canvas, (0, 88), (W, 94), banner_bgr, -1)

    cv2.rectangle(canvas, (36, 18), (295, 72), banner_bgr, -1)
    cv2.putText(canvas, "AI NEWS DESK", (54, 54), cv2.FONT_HERSHEY_DUPLEX, 0.90, (255, 255, 255), 2, cv2.LINE_AA)

    themes = [t["keyword"].upper() for t in nlp_result.get("themes", [])[:3]]
    topic_str = " | ".join(themes) if themes else "GLOBAL UPDATE"
    cv2.putText(
        canvas,
        f"TOPICS: {topic_str}",
        (320, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (225, 230, 240),
        2,
        cv2.LINE_AA,
    )

    card_top = 560
    _blend_glass_panel(canvas, 36, card_top, W - 36, H - 86, tint_bgr=(14, 16, 22), alpha=0.84)
    cv2.rectangle(canvas, (36, card_top), (W - 36, H - 86), (80, 90, 110), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (36, card_top), (48, H - 86), banner_bgr, -1)

    status_tag = f"SPECIAL REPORT  //  TONE: {sentiment['mood'].upper()} ({sentiment['label']} {int(sentiment['score']*100)}%)"
    cv2.putText(canvas, status_tag, (68, card_top + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.56, accent_bgr, 2, cv2.LINE_AA)

    headline_lines = textwrap.wrap(nlp_result["title"].upper(), width=28)[:2]
    hy = card_top + 96
    for hline in headline_lines:
        cv2.putText(canvas, hline, (68, hy), cv2.FONT_HERSHEY_DUPLEX, 1.15, (250, 250, 250), 2, cv2.LINE_AA)
        hy += 50

    cv2.line(canvas, (68, hy - 18), (W - 68, hy - 18), (75, 85, 105), 1, cv2.LINE_AA)

    lead_lines = textwrap.wrap(nlp_result["raw_text"], width=70)[:4]
    ly = hy + 16
    for lline in lead_lines:
        cv2.putText(canvas, lline, (68, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (220, 225, 232), 1, cv2.LINE_AA)
        ly += 30

    entities = nlp_result.get("entities", {})
    tags: List[Tuple[str, Tuple[int, int, int]]] = []
    for p in entities.get("PER", [])[:2]:
        tags.append((f"PER: {p}", (160, 110, 45)))
    for l in entities.get("LOC", [])[:2]:
        tags.append((f"LOC: {l}", (55, 130, 65)))
    for o in entities.get("ORG", [])[:2]:
        tags.append((f"ORG: {o}", (125, 70, 145)))

    tx = 68
    ty = H - 140
    for tag_text, pill_color in tags[:5]:
        (tw, _), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        if tx + tw + 28 > W - 60:
            break
        cv2.rectangle(canvas, (tx, ty - 22), (tx + tw + 22, ty + 10), pill_color, -1)
        cv2.rectangle(canvas, (tx, ty - 22), (tx + tw + 22, ty + 10), (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(canvas, tag_text, (tx + 11, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tx += tw + 34

    cv2.rectangle(canvas, (0, H - 64), (W, H), (12, 14, 18), -1)
    cv2.rectangle(canvas, (0, H - 64), (190, H), banner_bgr, -1)
    cv2.putText(canvas, "AI VERIFIED", (24, H - 24), cv2.FONT_HERSHEY_DUPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    ticker_info = (
        f"CLIP SCENE MATCH: {clip_result['selected_filename']} "
        f"({int(clip_result['selected_score']*100)}% CONFIDENCE)   |   "
        f"CANNY EDGE DENSITY: {clip_result['cv_metrics']['edge_density_pct']}%"
    )
    cv2.putText(canvas, ticker_info, (212, H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 220, 230), 1, cv2.LINE_AA)

    return canvas


def attach_ai_analytics_dashboard(
    poster_img: np.ndarray,
    nlp_result: Dict[str, Any],
    clip_result: Dict[str, Any],
) -> np.ndarray:
    ph, pw = poster_img.shape[:2]
    dash_w = 540
    dash = np.full((ph, dash_w, 3), (22, 24, 32), dtype=np.uint8)

    cv2.rectangle(dash, (16, 16), (dash_w - 16, ph - 16), (70, 80, 105), 1, cv2.LINE_AA)
    cv2.rectangle(dash, (16, 16), (dash_w - 16, 86), (34, 40, 56), -1)
    cv2.putText(dash, "AI PIPELINE ANALYTICS DASHBOARD", (38, 52), cv2.FONT_HERSHEY_DUPLEX, 0.72, (120, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(dash, "Hugging Face NLP + CLIP + OpenCV", (38, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 190, 210), 1, cv2.LINE_AA)

    y = 124
    sent = nlp_result["sentiment"]
    cv2.putText(dash, "1. HUGGING FACE SENTIMENT ANALYSIS", (36, y), cv2.FONT_HERSHEY_DUPLEX, 0.56, (255, 210, 110), 1, cv2.LINE_AA)
    y += 30
    cv2.putText(dash, f"Polarity : {sent['label']} ({int(sent['score']*100)}% confidence)", (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    y += 24
    cv2.putText(dash, f"Mood Map : {sent['mood']}", (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 220, 240), 1, cv2.LINE_AA)
    y += 18
    bar_w = dash_w - 96
    cv2.rectangle(dash, (44, y), (44 + bar_w, y + 16), (48, 52, 68), -1)
    fill_w = int(bar_w * sent["score"])
    bar_color = (95, 220, 125) if sent["label"] == "POSITIVE" else (95, 110, 245)
    cv2.rectangle(dash, (44, y), (44 + fill_w, y + 16), bar_color, -1)
    y += 46

    cv2.putText(dash, "2. NAMED ENTITY RECOGNITION (NER)", (36, y), cv2.FONT_HERSHEY_DUPLEX, 0.56, (255, 210, 110), 1, cv2.LINE_AA)
    y += 30
    ents = nlp_result["entities"]
    for label, color in [("PER", (150, 220, 255)), ("LOC", (150, 245, 175)), ("ORG", (235, 185, 255))]:
        vals = ", ".join(ents.get(label, [])[:4]) or "None detected"
        cv2.putText(dash, f"[{label}] {vals[:46]}", (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)
        y += 26
    y += 18

    cv2.putText(dash, "3. FILL-MASK THEME PREDICTION (TOP-3)", (36, y), cv2.FONT_HERSHEY_DUPLEX, 0.56, (255, 210, 110), 1, cv2.LINE_AA)
    y += 30
    for idx, t in enumerate(nlp_result.get("themes", [])[:3], start=1):
        cv2.putText(
            dash,
            f"#{idx} {t['keyword']:<16} (prob: {t['score']:.3f})",
            (44, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 230, 240),
            1,
            cv2.LINE_AA,
        )
        y += 24
    y += 20

    cv2.putText(dash, "4. ZERO-SHOT CLIP BACKGROUND RANKING", (36, y), cv2.FONT_HERSHEY_DUPLEX, 0.56, (255, 210, 110), 1, cv2.LINE_AA)
    y += 26
    q_lines = textwrap.wrap(f"Query: \"{clip_result['clip_query']}\"", width=54)[:2]
    for ql in q_lines:
        cv2.putText(dash, ql, (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (175, 195, 215), 1, cv2.LINE_AA)
        y += 20
    y += 8

    for rank_idx, item in enumerate(clip_result.get("all_rankings", [])[:4], start=1):
        score_pct = int(item["clip_score"] * 100)
        fname = item["filename"]
        is_best = rank_idx == 1
        txt_col = (120, 250, 160) if is_best else (195, 200, 210)
        cv2.putText(
            dash,
            f"{rank_idx}. {fname[:28]:<28} {score_pct:>3}%",
            (44, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            txt_col,
            2 if is_best else 1,
            cv2.LINE_AA,
        )
        y += 8
        cv2.rectangle(dash, (44, y), (44 + bar_w, y + 10), (45, 50, 64), -1)
        cv2.rectangle(
            dash,
            (44, y),
            (44 + int(bar_w * item["clip_score"]), y + 10),
            (90, 230, 140) if is_best else (110, 140, 180),
            -1,
        )
        y += 26

    y += 14
    cv2.putText(dash, "5. OPENCV IMAGE METRICS", (36, y), cv2.FONT_HERSHEY_DUPLEX, 0.56, (255, 210, 110), 1, cv2.LINE_AA)
    y += 28
    cvm = clip_result["cv_metrics"]
    cv2.putText(dash, f"Selected BG Shape : {cvm['height']}x{cvm['width']}x{cvm['channels']} (BGR)", (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 235), 1, cv2.LINE_AA)
    y += 24
    cv2.putText(dash, f"Mean BGR Channels : B={cvm['mean_bgr'][0]}, G={cvm['mean_bgr'][1]}, R={cvm['mean_bgr'][2]}", (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 235), 1, cv2.LINE_AA)
    y += 24
    cv2.putText(dash, f"Canny Edge Density: {cvm['edge_density_pct']}%", (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 225, 235), 1, cv2.LINE_AA)

    return np.hstack([poster_img, dash])
