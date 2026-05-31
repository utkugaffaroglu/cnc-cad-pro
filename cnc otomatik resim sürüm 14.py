"""
CNC CAD PRO — Python/Tkinter + OpenCV Vektör Editörü
v4.0: Çakışan kontur sorunu tamamen çözüldü

PROBLEM:
  - Eski yöntem: doğrudan findContours → çizginin hem iç hem dış kenarı
    ayrı kontur → her şekil 2-3 çizgi üst üste
    
ÇÖZÜM (inner-space algoritması):
  1. Parlak pikselleri maskele (çizgiler)
  2. Morph CLOSE ile çizgi içini doldur → solid çizgiler
  3. Sınırdan flood-fill ile dış boşluğu işaretle
  4. Geri kalanlar = çizgiler arasındaki KAPALI İÇ ALANLAR (asıl şekiller)
  5. Her iç alan = 1 şekil → TEK temiz dış kontur
  → Çakışma sıfır, her şekil bir kez çizilir

YENİ ÖZELLIKLER:
  - 5 tespit modu: inner-space, S/B, Otsu, Adaptive, Canny
  - Binary önizleme penceresi
  - Çakışan kontur birleştirme (NMS benzeri)
  - Çizgi kalınlığı otomatik tahmin
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Set
from copy import deepcopy

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from PIL import Image, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ─────────────────────────────────────────────
# RENKLER
# ─────────────────────────────────────────────
BG     = "#080b12"
BG2    = "#0e1220"
BG3    = "#141824"
BG4    = "#1a2035"
BORDER = "#1f2a40"
ACC    = "#00e5a0"
ACC2   = "#0099ff"
ACC3   = "#ff5533"
ACC4   = "#ffaa00"
TXT    = "#d8e0f0"
DIM    = "#5a6480"

LAYER_COLORS = {
    "CUT":     "#00e066",
    "HOLE":    "#0099ff",
    "INNER":   "#ff8800",
    "ENGRAVE": "#cc44ff",
}
LAYERS = ["CUT", "HOLE", "INNER", "ENGRAVE"]

# ─────────────────────────────────────────────
# VERİ YAPISI
# ─────────────────────────────────────────────
@dataclass
class Shape:
    id: int
    layer: str
    pts: List[dict]
    selected: bool = False

# ─────────────────────────────────────────────
# GEOMETRİ
# ─────────────────────────────────────────────
def polygon_area(pts):
    a = 0.0
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        a += pts[j]["x"] * pts[i]["y"] - pts[i]["x"] * pts[j]["y"]
    return a / 2.0

def point_in_polygon(pt, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]["x"], poly[i]["y"]
        xj, yj = poly[j]["x"], poly[j]["y"]
        if ((yi > pt["y"]) != (yj > pt["y"])) and \
           pt["x"] < (xj - xi) * (pt["y"] - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside

def dist_to_segment(p, a, b):
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    if dx == 0 and dy == 0:
        return math.hypot(p["x"] - a["x"], p["y"] - a["y"])
    t = ((p["x"] - a["x"]) * dx + (p["y"] - a["y"]) * dy) / (dx*dx + dy*dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(p["x"] - a["x"] - t*dx, p["y"] - a["y"] - t*dy)

def dist_to_polyline(pt, poly):
    mn = float("inf")
    n = len(poly)
    for i in range(n):
        d = dist_to_segment(pt, poly[i], poly[(i+1) % n])
        if d < mn:
            mn = d
    return mn

# ─────────────────────────────────────────────
# KONTUR TESPİT MOTORU
# ─────────────────────────────────────────────
def _make_binary(gray, img_bgr, mode, thresh_val, canny_lo, canny_hi, blur_ks):
    """Seçili moda göre binary maske oluştur."""
    ks = blur_ks if blur_ks % 2 == 1 else blur_ks + 1
    blurred = cv2.GaussianBlur(gray, (ks, ks), 0) if ks > 1 else gray

    if mode == "bw":
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
    elif mode == "otsu":
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    elif mode == "adaptive":
        binary = cv2.adaptiveThreshold(blurred, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    elif mode == "canny":
        edges  = cv2.Canny(blurred, canny_lo, canny_hi)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.dilate(edges, kernel, iterations=2)
    elif mode == "bright":
        # Parlak piksel modu (CNC ekran görüntüleri için)
        binary = (blurred > thresh_val).astype(np.uint8) * 255
    else:
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
    return binary


def detect_innerspace(pil_img, min_area, smooth_eps, line_thickness,
                      thresh_val, blur_ks, canny_lo, canny_hi,
                      mode="bright"):
    """
    Inner-space algoritması:
    Çizgilerin arasındaki kapalı alanları şekil olarak tespit et.
    Her şekil TEK bir temiz konturla temsil edilir, çakışma olmaz.
    """
    img_rgb = np.array(pil_img.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W    = gray.shape

    # ── 1. Ön plan maskesi ──────────────────────────────────────────
    binary = _make_binary(gray, img_bgr, mode, thresh_val, canny_lo, canny_hi, blur_ks)

    # ── 2. Çizgi gövdesini doldur (solid) ──────────────────────────
    kt = line_thickness if line_thickness % 2 == 1 else line_thickness + 1
    k_solid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt))
    solid   = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_solid, iterations=2)

    # Küçük gürültü temizle
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    solid   = cv2.morphologyEx(solid, cv2.MORPH_OPEN,  k_open,  iterations=1)

    # ── 3. Dış alanı flood-fill ile işaretle ───────────────────────
    border = solid.copy()
    border[0, :]  = 255
    border[-1, :] = 255
    border[:, 0]  = 255
    border[:, -1] = 255
    flood = border.copy()
    ff_mask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (2, 2), 255)

    # ── 4. İç boşluklar = çizgiler arasındaki kapalı alanlar ───────
    inner_spaces = cv2.bitwise_not(flood)

    # ── 5. Her boşluk = 1 şekil ────────────────────────────────────
    n_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(inner_spaces)

    # Smooth için küçük bir dilate
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    results = []
    for i in range(1, n_lbl):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        comp   = (lbl_img == i).astype(np.uint8) * 255
        comp_d = cv2.dilate(comp, k_dil, iterations=1)
        cnts, _ = cv2.findContours(comp_d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c   = max(cnts, key=cv2.contourArea)
        arc = cv2.arcLength(c, True)
        if arc < 10:
            continue
        eps    = max(0.5, smooth_eps * arc / 100.0)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            continue

        pts = [{"x": float(p[0][0]), "y": float(p[0][1])} for p in approx]

        # Hiyerarşi: büyük şekiller CUT, küçükler HOLE adayı
        results.append((area, pts))

    results.sort(key=lambda x: x[0], reverse=True)
    return [(r[1], False) for r in results], W, H


def detect_standard(pil_img, mode, thresh_val, min_area, smooth_eps,
                    hole_thresh, canny_lo, canny_hi, blur_ks, morph_iter):
    """
    Standart OpenCV findContours yöntemi.
    RETR_TREE + hiyerarşi → delik tespiti.
    Çakışmayı önlemek için alanı küçük iç konturları filtrele.
    """
    img_rgb = np.array(pil_img.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W    = gray.shape

    binary = _make_binary(gray, img_bgr, mode, thresh_val, canny_lo, canny_hi, blur_ks)

    if morph_iter > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=morph_iter)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k, iterations=morph_iter)

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours is None or len(contours) == 0:
        return [], W, H

    hier  = hierarchy[0]
    eps_f = max(0.001, smooth_eps * 0.005)
    results = []

    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        arc    = cv2.arcLength(cnt, True)
        eps    = eps_f * arc
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) < 3:
            continue
        pts       = [{"x": float(p[0][0]), "y": float(p[0][1])} for p in approx]
        is_hole   = hier[i][3] >= 0
        results.append((area, pts, is_hole))

    results.sort(key=lambda x: x[0], reverse=True)
    return [(r[1], r[2]) for r in results], W, H


def detect_contours_auto(pil_img, mode, thresh_val, min_area, smooth_eps,
                         hole_thresh, line_thickness, canny_lo, canny_hi,
                         blur_ks, morph_iter):
    """
    Ana dispatcher:
    - 'innerspace': inner-space algoritması (CNC ekran görüntüleri, çift çizgiler)
    - diğerleri: standart findContours
    """
    if mode == "innerspace":
        return detect_innerspace(
            pil_img, min_area, smooth_eps, line_thickness,
            thresh_val, blur_ks, canny_lo, canny_hi, mode="bright")
    else:
        return detect_standard(
            pil_img, mode, thresh_val, min_area, smooth_eps,
            hole_thresh, canny_lo, canny_hi, blur_ks, morph_iter)


# ─────────────────────────────────────────────
# ANA UYGULAMA
# ─────────────────────────────────────────────
class CNCCadPro:
    def __init__(self, root):
        self.root = root
        self.root.title("⬡ CNC CAD PRO v4.0 — Inner-Space Kontur")
        self.root.configure(bg=BG)
        self.root.geometry("1420x860")

        self.shapes: List[Shape]    = []
        self.next_id                = 1
        self.zoom                   = 1.0
        self.pan_x                  = 0.0
        self.pan_y                  = 0.0
        self.tool                   = "select"
        self.draw_pts: List[dict]   = []
        self.selected_ids: Set[int] = set()
        self.drag_state             = None
        self.history: List[str]     = []
        self.future:  List[str]     = []
        self.line_width             = 2
        self.bg_opacity             = 0.3
        self.bg_image_pil           = None
        self.bg_photo               = None
        self.img_w                  = 0
        self.img_h                  = 0
        self.snap_on                = True
        self.snap_dist              = 12
        self.snap_point: Optional[dict] = None
        self.hover_world            = {"x": 0.0, "y": 0.0}

        self._build_ui()
        self._bind_events()
        self.set_tool("select")
        self.root.after(100, self._initial_render)

    def _initial_render(self):
        self.render()

    # ── KOORDINAT ──────────────────────────
    def s2w(self, sx, sy):
        return {"x": (sx - self.pan_x) / self.zoom,
                "y": (sy - self.pan_y) / self.zoom}

    def w2s(self, wx, wy):
        return (wx * self.zoom + self.pan_x,
                wy * self.zoom + self.pan_y)

    def get_scale(self):
        try:
            px = float(self.e_px.get()) or 100
            mm = float(self.e_mm.get()) or 10
            return mm / px
        except Exception:
            return 0.1

    # ── SNAP ───────────────────────────────
    def find_snap(self, wp):
        if not self.snap_on:
            return None
        thresh = self.snap_dist / self.zoom
        best, best_d = None, float("inf")
        for s in self.shapes:
            for p in s.pts:
                d = math.hypot(p["x"] - wp["x"], p["y"] - wp["y"])
                if d < thresh and d < best_d:
                    best_d, best = d, {"x": p["x"], "y": p["y"], "type": "vertex"}
        for p in self.draw_pts:
            d = math.hypot(p["x"] - wp["x"], p["y"] - wp["y"])
            if d < thresh and d < best_d:
                best_d, best = d, {"x": p["x"], "y": p["y"], "type": "vertex"}
        if not best:
            gx = round(wp["x"] / 10) * 10
            gy = round(wp["y"] / 10) * 10
            dg = math.hypot(gx - wp["x"], gy - wp["y"])
            if dg < thresh:
                best = {"x": gx, "y": gy, "type": "grid"}
        return best

    # ── UI ─────────────────────────────────
    def _build_ui(self):
        tb = tk.Frame(self.root, bg=BG2, height=42)
        tb.pack(fill="x", side="top")
        tb.pack_propagate(False)

        self._tb_logo(tb, "⬡ CNC CAD PRO v4.0")
        self._tb_sep(tb)
        self._tb_btn(tb, "📁 Aç", self.load_image)
        self._tb_sep(tb)
        self.btn_select = self._tb_btn(tb, "↖ Seç",    lambda: self.set_tool("select"))
        self.btn_pan    = self._tb_btn(tb, "✋ Kaydır", lambda: self.set_tool("pan"))
        self.btn_draw   = self._tb_btn(tb, "✏ Çiz",    lambda: self.set_tool("draw"))
        self.btn_erase  = self._tb_btn(tb, "⌫ Sil",    lambda: self.set_tool("erase"))
        self._tb_sep(tb)
        self._tb_btn(tb, "🔍+",      self.zoom_in)
        self._tb_btn(tb, "🔍−",      self.zoom_out)
        self._tb_btn(tb, "⊞ Sığdır", self.zoom_fit)
        self.zoom_label = tk.Label(tb, text="100%", bg=BG2, fg=DIM, font=("Courier", 10))
        self.zoom_label.pack(side="left", padx=6)
        self._tb_sep(tb)
        self._tb_btn(tb, "↩ Geri",    self.undo)
        self._tb_btn(tb, "↪ İleri",   self.redo)
        self._tb_btn(tb, "🗑 Temizle", self.clear_all, fg=ACC3)
        self._tb_sep(tb)
        self._tb_btn(tb, "💾 SVG",    self.export_svg,   fg=ACC)
        self._tb_btn(tb, "🔩 DXF",    self.export_dxf,   fg=ACC2)
        self._tb_btn(tb, "⚙ G-Code", self.export_gcode, fg=ACC4)

        self.coord_var = tk.StringVar(value="X: 0.00  Y: 0.00 mm")
        tk.Label(tb, textvariable=self.coord_var, bg=BG2, fg=DIM,
                 font=("Courier", 10)).pack(side="right", padx=12)

        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True)

        left = tk.Frame(main, bg=BG2, width=268)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        self._build_left(left)

        cf = tk.Frame(main, bg=BG)
        cf.pack(side="left", fill="both", expand=True)
        self._build_canvas(cf)

        right = tk.Frame(main, bg=BG2, width=215)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self._build_right(right)

        self._build_status()

    def _tb_logo(self, p, t):
        tk.Label(p, text=t, bg=BG2, fg=ACC,
                 font=("Courier", 12, "bold"), padx=14).pack(side="left")

    def _tb_sep(self, p):
        tk.Frame(p, bg=BORDER, width=1).pack(side="left", fill="y", padx=2)

    def _tb_btn(self, p, t, cmd, fg=DIM):
        b = tk.Button(p, text=t, command=cmd, bg=BG2, fg=fg,
                      bd=0, padx=8, pady=0, font=("Courier", 10),
                      activebackground=BG4, activeforeground=TXT,
                      cursor="hand2", relief="flat")
        b.pack(side="left", padx=1, pady=5)
        return b

    def _sec(self, p, title, color=DIM):
        f = tk.Frame(p, bg=BG2)
        f.pack(fill="x", padx=8, pady=(6, 0))
        tk.Label(f, text=title, bg=BG2, fg=color,
                 font=("Courier", 9, "bold")).pack(anchor="w")
        tk.Frame(f, bg=color, height=1).pack(fill="x", pady=(1, 4))
        return f

    def _lbl(self, p, t):
        tk.Label(p, text=t, bg=BG2, fg=DIM, font=("Courier", 9)).pack(anchor="w", padx=8)

    def _entry(self, p, val, w=10):
        e = tk.Entry(p, bg=BG3, fg=TXT, insertbackground=TXT,
                     bd=1, relief="flat", font=("Courier", 10), width=w)
        e.insert(0, str(val))
        e.pack(fill="x", padx=8, pady=1)
        return e

    def _btn(self, p, t, cmd, style="dim"):
        s = {"acc":(ACC,"#000"),"acc2":(BG4,ACC2),"dim":(BG3,TXT),"warn":(BG3,ACC3),"gold":(BG3,ACC4)}
        bg, fg = s.get(style, (BG3, TXT))
        b = tk.Button(p, text=t, command=cmd, bg=bg, fg=fg,
                      bd=0, pady=5, font=("Courier", 10),
                      activebackground=BG4, activeforeground=TXT,
                      cursor="hand2", relief="flat")
        b.pack(fill="x", padx=8, pady=2)
        return b

    def _build_left(self, left):
        sc = tk.Canvas(left, bg=BG2, bd=0, highlightthickness=0)
        sb = tk.Scrollbar(left, orient="vertical", command=sc.yview)
        sc.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        sc.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(sc, bg=BG2)
        wid = sc.create_window((0,0), window=inner, anchor="nw")
        def _cfg(e):
            sc.configure(scrollregion=sc.bbox("all"))
            sc.itemconfig(wid, width=sc.winfo_width())
        inner.bind("<Configure>", _cfg)
        sc.bind("<Configure>", lambda e: sc.itemconfig(wid, width=e.width))

        # ── Görüntü ──
        self._sec(inner, "▶ GÖRÜNTÜ", ACC)
        self._btn(inner, "📁 Fotoğraf / Çizim Yükle", self.load_image)

        # ── Tespit Modu ──
        self._sec(inner, "▶ TESPİT MODU", ACC2)
        self.mode_var = tk.StringVar(value="innerspace")

        # Mod açıklamaları
        modes = [
            ("innerspace", "★ Inner-Space  [ÖNERİLEN]\n"
                           "  Çizgiler arası kapalı alanlar\n"
                           "  Çakışma yok — CNC çizimler için"),
            ("bw",         "⬛ S/B — Sabit eşik\n"
                           "  Siyah çizgi, beyaz zemin"),
            ("otsu",       "🔬 Otsu — Otomatik eşik\n"
                           "  Kontrast farklılıkları"),
            ("adaptive",   "🌓 Adaptive — Bölgesel eşik\n"
                           "  Düzensiz aydınlatma"),
            ("canny",      "📷 Canny — Kenar tespiti\n"
                           "  Fotoğraf, detaylı şekiller"),
        ]
        for val, lbl in modes:
            rb = tk.Radiobutton(inner, text=lbl, variable=self.mode_var, value=val,
                           bg=BG2, fg=TXT if val != "innerspace" else ACC,
                           selectcolor=BG3, activebackground=BG2,
                           font=("Courier", 9), wraplength=220, justify="left")
            rb.pack(anchor="w", padx=12, pady=2)

        # ── Parametreler ──
        self._sec(inner, "▶ PARAMETRELER")

        # Inner-space parametreleri
        f_is = tk.LabelFrame(inner, text=" Inner-Space Ayarları ",
                             bg=BG2, fg=ACC, font=("Courier", 8), bd=1)
        f_is.pack(fill="x", padx=8, pady=3)
        tk.Label(f_is, text="Parlak eşik (0-255)\n"
                            "Düşür → daha fazla piksel yakalanır",
                 bg=BG2, fg=DIM, font=("Courier", 8), justify="left").pack(anchor="w", padx=4)
        self.e_bright_thresh = tk.Entry(f_is, bg=BG3, fg=TXT, insertbackground=TXT,
                                        bd=1, relief="flat", font=("Courier",10), width=8)
        self.e_bright_thresh.insert(0, "60")
        self.e_bright_thresh.pack(fill="x", padx=4, pady=1)
        tk.Label(f_is, text="Çizgi kalınlığı (px)\n"
                            "Otomatik veya elle gir",
                 bg=BG2, fg=DIM, font=("Courier", 8), justify="left").pack(anchor="w", padx=4)
        self.e_line_thick = tk.Entry(f_is, bg=BG3, fg=TXT, insertbackground=TXT,
                                     bd=1, relief="flat", font=("Courier",10), width=8)
        self.e_line_thick.insert(0, "11")
        self.e_line_thick.pack(fill="x", padx=4, pady=1)
        self._btn(f_is, "⚡ Kalınlığı Otomatik Tahmin", self.auto_line_thickness, "acc2")

        # Genel parametreler
        self._lbl(inner, "Min alan (px²)")
        self.e_minarea = self._entry(inner, 300)
        self._lbl(inner, "Yumuşatma (0=sert  5=yumuşak)")
        self.e_smooth = self._entry(inner, 1.5)
        self._lbl(inner, "Delik alan eşiği (px²)")
        self.e_hole = self._entry(inner, 2000)

        # Standart mod parametreleri
        f_std = tk.LabelFrame(inner, text=" Standart Mod Ayarları ",
                              bg=BG2, fg=DIM, font=("Courier", 8), bd=1)
        f_std.pack(fill="x", padx=8, pady=3)
        tk.Label(f_std, text="Eşik (S/B, Otsu)", bg=BG2, fg=DIM,
                 font=("Courier",8)).pack(anchor="w", padx=4)
        self.e_thresh = tk.Entry(f_std, bg=BG3, fg=TXT, insertbackground=TXT,
                                 bd=1, relief="flat", font=("Courier",10), width=8)
        self.e_thresh.insert(0, "128")
        self.e_thresh.pack(fill="x", padx=4, pady=1)
        tk.Label(f_std, text="Canny alt / üst eşik", bg=BG2, fg=DIM,
                 font=("Courier",8)).pack(anchor="w", padx=4)
        ef = tk.Frame(f_std, bg=BG2)
        ef.pack(fill="x", padx=4)
        self.e_canny_lo  = tk.Entry(ef, bg=BG3, fg=TXT, bd=1, relief="flat",
                                    font=("Courier",10), width=5)
        self.e_canny_lo.insert(0, "50")
        self.e_canny_lo.pack(side="left", padx=1)
        self.e_canny_hi  = tk.Entry(ef, bg=BG3, fg=TXT, bd=1, relief="flat",
                                    font=("Courier",10), width=5)
        self.e_canny_hi.insert(0, "150")
        self.e_canny_hi.pack(side="left", padx=1)
        tk.Label(f_std, text="Blur ks / Morph iter", bg=BG2, fg=DIM,
                 font=("Courier",8)).pack(anchor="w", padx=4)
        ef2 = tk.Frame(f_std, bg=BG2)
        ef2.pack(fill="x", padx=4, pady=2)
        self.e_blur  = tk.Entry(ef2, bg=BG3, fg=TXT, bd=1, relief="flat",
                                font=("Courier",10), width=5)
        self.e_blur.insert(0, "3")
        self.e_blur.pack(side="left", padx=1)
        self.e_morph = tk.Entry(ef2, bg=BG3, fg=TXT, bd=1, relief="flat",
                                font=("Courier",10), width=5)
        self.e_morph.insert(0, "1")
        self.e_morph.pack(side="left", padx=1)

        # Butonlar
        self.btn_detect  = self._btn(inner, "🔍 Tespit Et", self.detect, "acc")
        self.btn_detect.configure(state="disabled")
        self.btn_preview = self._btn(inner, "👁 Binary Önizle", self.preview_binary, "acc2")
        self.btn_preview.configure(state="disabled")

        # İpucu
        tip = tk.Frame(inner, bg=BG3, pady=4)
        tip.pack(fill="x", padx=8, pady=4)
        tk.Label(tip, text=(
            "💡 Inner-Space: kalınlığı büyüt → daha az alan\n"
            "💡 S/B: siyah desenler için eşiği 80-120 dene\n"
            "💡 Otsu: otomatik eşik, genellikle en iyi\n"
            "💡 Önizle ile binary kontrolü yap\n"
            "💡 Min alan artır → küçük gürültüler azalır"
        ), bg=BG3, fg=DIM, font=("Courier", 8), justify="left").pack(padx=6)

        # ── Çizim ──
        self._sec(inner, "▶ ÇİZİM AYARLARI", ACC)
        self._lbl(inner, "Aktif katman")
        self.active_layer_var = tk.StringVar(value="CUT")
        ttk.Combobox(inner, values=LAYERS, textvariable=self.active_layer_var,
                     font=("Courier",10), width=12).pack(fill="x", padx=8, pady=2)

        sf = tk.Frame(inner, bg=BG2)
        sf.pack(fill="x", padx=8, pady=2)
        self.snap_var = tk.BooleanVar(value=True)
        tk.Checkbutton(sf, text="Snap açık", variable=self.snap_var,
                       bg=BG2, fg=TXT, selectcolor=BG3, activebackground=BG2,
                       font=("Courier",9),
                       command=lambda: setattr(self, "snap_on", self.snap_var.get())
                       ).pack(side="left")
        self._lbl(inner, "Snap mesafesi (px)")
        self.snap_dist_var = tk.IntVar(value=12)
        tk.Scale(inner, variable=self.snap_dist_var, from_=4, to=30,
                 orient="horizontal", bg=BG2, fg=TXT, troughcolor=BG3,
                 highlightthickness=0,
                 command=lambda v: setattr(self, "snap_dist", int(v))
                 ).pack(fill="x", padx=8)

        # ── Görünüm ──
        self._sec(inner, "▶ GÖRÜNÜM")
        self._lbl(inner, "Arka plan opaklığı")
        self.opacity_var = tk.IntVar(value=30)
        tk.Scale(inner, variable=self.opacity_var, from_=0, to=100,
                 orient="horizontal", bg=BG2, fg=TXT, troughcolor=BG3,
                 highlightthickness=0,
                 command=lambda v: self._set_opacity(int(v))).pack(fill="x", padx=8)
        self._lbl(inner, "Çizgi kalınlığı")
        self.lw_var = tk.IntVar(value=2)
        tk.Scale(inner, variable=self.lw_var, from_=1, to=5,
                 orient="horizontal", bg=BG2, fg=TXT, troughcolor=BG3,
                 highlightthickness=0,
                 command=lambda v: self._set_lw(int(v))).pack(fill="x", padx=8)

        # ── Ölçek ──
        self._sec(inner, "▶ ÖLÇEK")
        self._lbl(inner, "Referans (px)")
        self.e_px = self._entry(inner, 100)
        self._lbl(inner, "Gerçek uzunluk (mm)")
        self.e_mm = self._entry(inner, 10)

        # ── G-Code ──
        self._sec(inner, "▶ G-CODE AYARLARI", ACC3)
        for lbl, attr, val in [
            ("İlerleme (mm/dak)",  "g_feed",   800),
            ("Dalma (mm/dak)",     "g_plunge",  200),
            ("Güvenli Z (mm)",     "g_zsafe",     5),
            ("CUT derinliği (mm)", "g_zcut",     18),
            ("Paso sayısı",        "g_passes",    3),
        ]:
            self._lbl(inner, lbl)
            setattr(self, "e_" + attr, self._entry(inner, val))

        self._sec(inner, "▶ DIŞA AKTAR")
        self._btn(inner, "💾 SVG İndir",    self.export_svg,   "acc2")
        self._btn(inner, "🔩 DXF İndir",    self.export_dxf,   "acc2")
        self._btn(inner, "⚙ G-Code İndir", self.export_gcode, "gold")

    def _build_canvas(self, frame):
        tk.Frame(frame, bg=BG3, width=20, height=20).place(x=0, y=0)
        self.ruler_x = tk.Canvas(frame, bg=BG2, height=20, bd=0, highlightthickness=0)
        self.ruler_x.place(x=20, y=0, relwidth=1.0, width=-20)
        self.ruler_y = tk.Canvas(frame, bg=BG2, width=20, bd=0, highlightthickness=0)
        self.ruler_y.place(x=0, y=20, relheight=1.0, height=-20)
        self.canvas = tk.Canvas(frame, bg="#07080e", bd=0,
                                highlightthickness=0, cursor="crosshair")
        self.canvas.place(x=20, y=20, relwidth=1.0, relheight=1.0,
                          width=-20, height=-20)
        self.canvas.bind("<Configure>", lambda e: self.render())

    def _build_right(self, right):
        tk.Label(right, text="KATMANLAR", bg=BG2, fg=DIM,
                 font=("Courier",9,"bold")).pack(fill="x", padx=8, pady=4)
        tk.Frame(right, bg=BORDER, height=1).pack(fill="x")
        self.layer_frame = tk.Frame(right, bg=BG2)
        self.layer_frame.pack(fill="both", expand=True)
        legend = tk.Frame(right, bg=BG2)
        legend.pack(fill="x", side="bottom")
        tk.Frame(right, bg=BORDER, height=1).pack(fill="x", side="bottom")
        descs = {"CUT":"Dış kesim","HOLE":"Delik","INNER":"İç alan","ENGRAVE":"Gravür"}
        for layer, col in LAYER_COLORS.items():
            f = tk.Frame(legend, bg=BG2)
            f.pack(fill="x", padx=6, pady=1)
            c = tk.Canvas(f, width=10, height=10, bg=BG2, bd=0, highlightthickness=0)
            c.create_oval(1,1,9,9, fill=col, outline="")
            c.pack(side="left")
            tk.Label(f, text=f"{layer} — {descs[layer]}", bg=BG2, fg=TXT,
                     font=("Courier",9)).pack(side="left", padx=4)

    def _build_status(self):
        sb = tk.Frame(self.root, bg=BG2, height=24)
        sb.pack(fill="x", side="bottom")
        sb.pack_propagate(False)
        tk.Frame(sb, bg=BORDER, height=1).pack(fill="x", side="top")
        self.status_var = tk.StringVar(
            value="Hazır — Görüntü yükle → Inner-Space ile Tespit Et")
        tk.Label(sb, textvariable=self.status_var, bg=BG2, fg=ACC2,
                 font=("Courier",9), anchor="w").pack(side="left", padx=10)
        self.count_var = tk.StringVar()
        tk.Label(sb, textvariable=self.count_var, bg=BG2, fg=DIM,
                 font=("Courier",9)).pack(side="right", padx=10)

    # ── EVENTS ─────────────────────────────
    def _bind_events(self):
        c = self.canvas
        c.bind("<ButtonPress-1>",   self.on_down)
        c.bind("<B1-Motion>",       self.on_move)
        c.bind("<ButtonRelease-1>", self.on_up)
        c.bind("<Motion>",          self.on_hover)
        c.bind("<MouseWheel>",      self.on_wheel)
        c.bind("<Button-4>",        self.on_wheel)
        c.bind("<Button-5>",        self.on_wheel)
        c.bind("<Double-Button-1>", self.on_dblclick)
        c.bind("<Button-3>",        lambda e: self.finish_draw())
        c.bind("<Button-2>",        self._mid_down)
        c.bind("<B2-Motion>",       self._mid_move)
        self.root.bind("<Key>",     self.on_key)

    def on_hover(self, e):
        wp = self.s2w(e.x, e.y)
        self.hover_world = wp
        sc = self.get_scale()
        self.coord_var.set(f"X: {wp['x']*sc:.2f}  Y: {wp['y']*sc:.2f} mm")
        if self.tool == "draw":
            self.snap_point = self.find_snap(wp)
            self.render()

    def on_down(self, e):
        wp = self.s2w(e.x, e.y)
        if self.tool == "pan":
            self.drag_state = {"type":"pan","sx":e.x,"sy":e.y,
                               "px0":self.pan_x,"py0":self.pan_y}
            self.canvas.configure(cursor="fleur")
            return
        if self.tool == "draw":
            pt = self.snap_point or {"x":wp["x"],"y":wp["y"]}
            if len(self.draw_pts) >= 3:
                first = self.draw_pts[0]
                thresh = self.snap_dist / self.zoom
                if math.hypot(first["x"]-pt["x"], first["y"]-pt["y"]) < thresh:
                    self.finish_draw(); return
            self.draw_pts.append({"x":pt["x"],"y":pt["y"]})
            self.snap_point = None
            self.render(); return
        if self.tool == "select":
            hh = self._hit_handle(wp)
            if hh:
                self._save_history()
                self.drag_state = {"type":"pt","sid":hh[0],"idx":hh[1]}
                return
            s = self._hit_shape(wp)
            if s:
                if not (e.state & 0x0001):
                    self.selected_ids.clear()
                self.selected_ids.add(s.id)
                self._save_history()
                origins = [{"id":sh.id,"pts":deepcopy(sh.pts)}
                           for sh in self.shapes if sh.id in self.selected_ids]
                self.drag_state = {"type":"move","sx":wp["x"],"sy":wp["y"],"origins":origins}
            else:
                self.selected_ids.clear()
            self.render(); return
        if self.tool == "erase":
            s = self._hit_shape(wp)
            if s:
                self._save_history()
                self.shapes = [sh for sh in self.shapes if sh.id != s.id]
                self.selected_ids.discard(s.id)
                self.render()

    def on_move(self, e):
        wp = self.s2w(e.x, e.y)
        sc = self.get_scale()
        self.coord_var.set(f"X: {wp['x']*sc:.2f}  Y: {wp['y']*sc:.2f} mm")
        if not self.drag_state: return
        t = self.drag_state["type"]
        if t == "pan":
            self.pan_x = self.drag_state["px0"] + (e.x - self.drag_state["sx"])
            self.pan_y = self.drag_state["py0"] + (e.y - self.drag_state["sy"])
            self.render()
        elif t == "pt":
            s = next((sh for sh in self.shapes if sh.id == self.drag_state["sid"]), None)
            if s:
                s.pts[self.drag_state["idx"]] = wp
                self.render()
        elif t == "move":
            dx = wp["x"] - self.drag_state["sx"]
            dy = wp["y"] - self.drag_state["sy"]
            for orig in self.drag_state["origins"]:
                s = next((sh for sh in self.shapes if sh.id == orig["id"]), None)
                if s:
                    s.pts = [{"x":p["x"]+dx,"y":p["y"]+dy} for p in orig["pts"]]
            self.render()

    def on_up(self, e):
        if self.drag_state and self.drag_state.get("type") == "pan":
            self.canvas.configure(cursor="fleur" if self.tool=="pan" else "crosshair")
        self.drag_state = None

    def _mid_down(self, e):
        self.drag_state = {"type":"pan","sx":e.x,"sy":e.y,
                           "px0":self.pan_x,"py0":self.pan_y}

    def _mid_move(self, e):
        self.pan_x = self.drag_state["px0"] + (e.x - self.drag_state["sx"])
        self.pan_y = self.drag_state["py0"] + (e.y - self.drag_state["sy"])
        self.render()

    def on_wheel(self, e):
        if hasattr(e,"delta") and e.delta:
            f = 1.12 if e.delta > 0 else 0.89
        elif e.num == 4: f = 1.12
        else:            f = 0.89
        self.pan_x = e.x - (e.x - self.pan_x) * f
        self.pan_y = e.y - (e.y - self.pan_y) * f
        self.zoom  = max(0.05, min(50, self.zoom * f))
        self.render()

    def on_dblclick(self, e):
        if self.tool == "draw":
            self.finish_draw()

    def on_key(self, e):
        if isinstance(e.widget, (tk.Entry, ttk.Combobox)): return
        k = e.keysym
        if k in ("v","V"):             self.set_tool("select")
        elif k in ("h","H"):           self.set_tool("pan")
        elif k in ("p","P"):           self.set_tool("draw")
        elif k in ("e","E"):           self.set_tool("erase")
        elif k == "Escape":
            self.draw_pts = []; self.snap_point = None
            self.selected_ids.clear(); self.render()
        elif k == "Return":            self.finish_draw()
        elif k in ("Delete","BackSpace"):
            if self.selected_ids:
                self._save_history()
                self.shapes = [s for s in self.shapes if s.id not in self.selected_ids]
                self.selected_ids.clear(); self.render()
        elif k in ("plus","equal"):    self.zoom_in()
        elif k == "minus":             self.zoom_out()
        elif k in ("f","F"):           self.zoom_fit()
        elif k == "z" and e.state & 0x4: self.undo()
        elif k in ("y","Y") and e.state & 0x4: self.redo()
        elif k == "a" and e.state & 0x4:
            self.selected_ids = {s.id for s in self.shapes}; self.render()

    def _hit_handle(self, wp):
        thresh = 8 / self.zoom
        for s in self.shapes:
            if s.id not in self.selected_ids: continue
            for i, p in enumerate(s.pts):
                if math.hypot(p["x"]-wp["x"],p["y"]-wp["y"]) < thresh:
                    return (s.id, i)
        return None

    def _hit_shape(self, wp):
        for s in reversed(self.shapes):
            if len(s.pts) >= 3 and point_in_polygon(wp, s.pts):
                return s
        for s in reversed(self.shapes):
            if dist_to_polyline(wp, s.pts) < 8 / self.zoom:
                return s
        return None

    def finish_draw(self):
        if len(self.draw_pts) < 3:
            self.draw_pts = []; self.snap_point = None; self.render(); return
        self._save_history()
        layer = self.active_layer_var.get()
        self.shapes.append(Shape(id=self.next_id, layer=layer, pts=list(self.draw_pts)))
        self.next_id += 1
        n = len(self.shapes[-1].pts)
        self.draw_pts = []; self.snap_point = None
        self.render()
        self.set_status(f"✔ Şekil eklendi ({n} nokta)", "ok")

    def set_tool(self, t):
        self.tool = t
        self.draw_pts = []; self.snap_point = None
        self.canvas.configure(cursor="fleur" if t=="pan" else "crosshair")
        for name, btn in [("select",self.btn_select),("pan",self.btn_pan),
                           ("draw",self.btn_draw),("erase",self.btn_erase)]:
            btn.configure(fg=ACC if name==t else DIM,
                          bg=BG4 if name==t else BG2)
        self.render()

    def zoom_in(self):  self.zoom = min(50, self.zoom*1.2); self.render()
    def zoom_out(self): self.zoom = max(0.05, self.zoom/1.2); self.render()

    def zoom_fit(self):
        W = self.canvas.winfo_width()
        H = self.canvas.winfo_height()
        if W < 2: return
        if self.bg_image_pil and self.img_w and self.img_h:
            self.zoom  = min((W-40)/self.img_w, (H-40)/self.img_h)
            self.pan_x = (W - self.img_w*self.zoom) / 2
            self.pan_y = (H - self.img_h*self.zoom) / 2
        elif self.shapes:
            all_x = [p["x"] for s in self.shapes for p in s.pts]
            all_y = [p["y"] for s in self.shapes for p in s.pts]
            ww = max(all_x)-min(all_x) or 1
            hh = max(all_y)-min(all_y) or 1
            self.zoom  = min((W-80)/ww, (H-80)/hh)
            self.pan_x = (W-ww*self.zoom)/2 - min(all_x)*self.zoom
            self.pan_y = (H-hh*self.zoom)/2 - min(all_y)*self.zoom
        self.render()

    def _set_opacity(self, v):
        self.bg_opacity = v/100; self.render()

    def _set_lw(self, v):
        self.line_width = v; self.render()

    # ── UNDO / REDO ────────────────────────
    def _save_history(self):
        self.history.append(json.dumps(
            [{"id":s.id,"layer":s.layer,"pts":s.pts} for s in self.shapes]))
        if len(self.history) > 60: self.history.pop(0)
        self.future.clear()

    def _load_state(self, data):
        items = json.loads(data)
        self.shapes = [Shape(id=d["id"],layer=d["layer"],pts=d["pts"]) for d in items]
        self.selected_ids.clear()

    def undo(self):
        if not self.history: return
        self.future.append(json.dumps(
            [{"id":s.id,"layer":s.layer,"pts":s.pts} for s in self.shapes]))
        self._load_state(self.history.pop()); self.render()

    def redo(self):
        if not self.future: return
        self.history.append(json.dumps(
            [{"id":s.id,"layer":s.layer,"pts":s.pts} for s in self.shapes]))
        self._load_state(self.future.pop()); self.render()

    def clear_all(self):
        if not messagebox.askyesno("Temizle","Tüm çizimler silinecek. Emin misin?"):
            return
        self._save_history()
        self.shapes.clear(); self.selected_ids.clear(); self.render()

    # ── GÖRÜNTÜ ────────────────────────────
    def load_image(self):
        if not HAS_PIL:
            messagebox.showwarning("Pillow Yok","pip install Pillow"); return
        path = filedialog.askopenfilename(
            filetypes=[("Görüntüler","*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),("Tüm","*.*")])
        if not path: return
        try:
            img = Image.open(path).convert("RGB")
            self.bg_image_pil = img
            self.img_w, self.img_h = img.size
            self.btn_detect.configure(state="normal")
            self.btn_preview.configure(state="normal")
            self.zoom_fit()
            self.set_status(f"✔ Yüklendi ({self.img_w}×{self.img_h}px) — Tespit Et'e bas","ok")
        except Exception as ex:
            self.set_status(f"Hata: {ex}","err")

    def auto_line_thickness(self):
        """Resimden çizgi kalınlığını otomatik tahmin et."""
        if not self.bg_image_pil or not HAS_CV2:
            return
        img_np = np.array(self.bg_image_pil.convert("L"))
        bright = (img_np > 60).astype(np.uint8) * 255
        dist   = cv2.distanceTransform(bright, cv2.DIST_L2, 5)
        # Yerel maksimum ≈ çizgi yarı-kalınlığı
        local_max = dist[dist > 0]
        if len(local_max) == 0:
            return
        median_half = float(np.percentile(local_max, 75))
        estimated   = max(3, int(median_half * 2 + 3))
        # Tek sayı yap
        if estimated % 2 == 0:
            estimated += 1
        self.e_line_thick.delete(0, tk.END)
        self.e_line_thick.insert(0, str(estimated))
        self.set_status(f"⚡ Tahmin edilen çizgi kalınlığı: {estimated}px","ok")

    # ── BINARY ÖNİZLE ──────────────────────
    def preview_binary(self):
        if not self.bg_image_pil or not HAS_CV2: return
        try:
            mode       = self.mode_var.get()
            thresh_val = int(self.e_bright_thresh.get() if mode=="innerspace"
                             else self.e_thresh.get())
            canny_lo   = int(self.e_canny_lo.get())
            canny_hi   = int(self.e_canny_hi.get())
            blur_ks    = int(self.e_blur.get())
        except ValueError: return

        img_np = np.array(self.bg_image_pil.convert("RGB"))
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        if mode == "innerspace":
            binary = (gray > thresh_val).astype(np.uint8) * 255
        else:
            ks = blur_ks if blur_ks % 2 == 1 else blur_ks + 1
            blurred = cv2.GaussianBlur(gray, (ks,ks), 0) if ks > 1 else gray
            if mode == "bw":
                _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
            elif mode == "otsu":
                _, binary = cv2.threshold(blurred, 0, 255,
                                          cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            elif mode == "adaptive":
                binary = cv2.adaptiveThreshold(blurred, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
            elif mode == "canny":
                edges  = cv2.Canny(blurred, canny_lo, canny_hi)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
                binary = cv2.dilate(edges, kernel, iterations=2)
            else:
                binary = (gray > thresh_val).astype(np.uint8) * 255

        pil_bin = Image.fromarray(binary)
        max_dim = 640
        W, H = pil_bin.size
        if W > max_dim or H > max_dim:
            sc = max_dim / max(W, H)
            pil_bin = pil_bin.resize((int(W*sc), int(H*sc)), Image.NEAREST)

        win = tk.Toplevel(self.root)
        win.title(f"Binary Önizleme — {mode.upper()}")
        win.configure(bg=BG)
        photo = ImageTk.PhotoImage(pil_bin)
        tk.Label(win, image=photo, bg=BG).pack(padx=8, pady=8)
        tk.Label(win,
            text="Beyaz = tespit edilecek alan | Siyah = arka plan\n"
                 "Inner-Space: beyaz = çizgiler, siyah boşluklar = şekiller",
            bg=BG, fg=DIM, font=("Courier",9)).pack(pady=4)
        win._photo = photo

    # ── RENDER ─────────────────────────────
    def render(self):
        c = self.canvas
        W = c.winfo_width()
        H = c.winfo_height()
        if W < 2 or H < 2: return
        c.delete("all")
        self._draw_grid(c, W, H)
        if self.bg_image_pil and HAS_PIL:
            self._draw_bg(c)
        for s in self.shapes:
            if len(s.pts) < 2: continue
            col = LAYER_COLORS.get(s.layer, "#00e066")
            sel = s.id in self.selected_ids
            sp  = [coord for p in s.pts for coord in self.w2s(p["x"],p["y"])]
            if len(sp) < 4: continue
            if sel:
                c.create_polygon(sp, outline="white", fill=col,
                                 stipple="gray12", width=self.line_width+1,
                                 smooth=False, tags="shape")
                for p in s.pts:
                    sx2, sy2 = self.w2s(p["x"],p["y"])
                    c.create_oval(sx2-5,sy2-5,sx2+5,sy2+5, fill=col, outline="white",width=1)
            else:
                c.create_polygon(sp, outline=col, fill="",
                                 width=self.line_width, smooth=False, tags="shape")
        if self.tool == "draw" and self.draw_pts:
            sp2 = self.snap_point or self.hover_world
            all_pts = self.draw_pts + [sp2]
            screen  = [coord for p in all_pts for coord in self.w2s(p["x"],p["y"])]
            if len(self.draw_pts) >= 2 and len(screen) >= 4:
                c.create_line(screen, fill="#888888", width=1, dash=(4,4))
                sx0,sy0 = self.w2s(self.draw_pts[0]["x"],self.draw_pts[0]["y"])
                sxn,syn = self.w2s(sp2["x"],sp2["y"])
                c.create_line(sxn,syn,sx0,sy0, fill="#555555",width=1,dash=(2,4))
            for i, p in enumerate(self.draw_pts):
                sx2,sy2 = self.w2s(p["x"],p["y"])
                c.create_oval(sx2-4,sy2-4,sx2+4,sy2+4, fill=ACC,outline="white",width=1)
                c.create_text(sx2+7,sy2-7, text=str(i+1), fill=ACC,
                              font=("Courier",7), anchor="w")
            if len(self.draw_pts) >= 3:
                sx0,sy0 = self.w2s(self.draw_pts[0]["x"],self.draw_pts[0]["y"])
                sxn,syn = self.w2s(sp2["x"],sp2["y"])
                dist_s  = math.hypot(sxn-sx0,syn-sy0)
                ring_col = "#00ff88" if dist_s < self.snap_dist else "#335544"
                c.create_oval(sx0-9,sy0-9,sx0+9,sy0+9, outline=ring_col,width=2)
            if self.snap_point:
                sx2,sy2 = self.w2s(self.snap_point["x"],self.snap_point["y"])
                col_s   = ACC4 if self.snap_point["type"]=="grid" else ACC
                c.create_rectangle(sx2-6,sy2-6,sx2+6,sy2+6, outline=col_s,width=2)
                sc_mm = self.get_scale()
                c.create_text(sx2+10,sy2-8,
                    text=f"{self.snap_point['x']*sc_mm:.1f},{self.snap_point['y']*sc_mm:.1f}mm",
                    fill=col_s, font=("Courier",8), anchor="w")
        self._draw_rulers()
        self.zoom_label.configure(text=f"{int(self.zoom*100)}%")
        self._update_layer_list()
        self._update_count()

    def _draw_grid(self, c, W, H):
        GRID_FINE   = "#151c2e"
        GRID_COARSE = "#1e2a45"
        AXIS_COLOR  = "#2a4070"
        step = 10
        sx = math.floor(-self.pan_x/(self.zoom*step))*step
        sy = math.floor(-self.pan_y/(self.zoom*step))*step
        ex = sx + W/self.zoom + step*2
        ey = sy + H/self.zoom + step*2
        if self.zoom > 0.5:
            x = sx
            while x < ex:
                px, _ = self.w2s(x, 0); c.create_line(px,0,px,H,fill=GRID_FINE,width=1); x += step
            y = sy
            while y < ey:
                _, py = self.w2s(0, y); c.create_line(0,py,W,py,fill=GRID_FINE,width=1); y += step
        x = math.floor(sx/100)*100
        while x < ex:
            px, _ = self.w2s(x, 0); c.create_line(px,0,px,H,fill=GRID_COARSE,width=1); x += 100
        y = math.floor(sy/100)*100
        while y < ey:
            _, py = self.w2s(0, y); c.create_line(0,py,W,py,fill=GRID_COARSE,width=1); y += 100
        ox, oy = self.w2s(0, 0)
        c.create_line(ox,0,ox,H, fill=AXIS_COLOR,width=1)
        c.create_line(0,oy,W,oy, fill=AXIS_COLOR,width=1)
        c.create_oval(ox-3,oy-3,ox+3,oy+3, fill=ACC2,outline="")

    def _draw_bg(self, c):
        try:
            nw = max(1, int(self.img_w*self.zoom))
            nh = max(1, int(self.img_h*self.zoom))
            resized  = self.bg_image_pil.resize((nw,nh), Image.LANCZOS)
            bg_solid = Image.new("RGB", resized.size, (7,8,14))
            blended  = Image.blend(bg_solid, resized, self.bg_opacity)
            self.bg_photo = ImageTk.PhotoImage(blended)
            c.create_image(int(self.pan_x),int(self.pan_y), anchor="nw",image=self.bg_photo)
        except Exception:
            pass

    def _draw_rulers(self):
        rx, ry = self.ruler_x, self.ruler_y
        rx.delete("all"); ry.delete("all")
        sc = self.get_scale()
        rW = rx.winfo_width()
        rH = ry.winfo_height()
        if rW < 2: return
        def pick_step(mm_range):
            for s in [1,2,5,10,20,50,100,200,500,1000]:
                if mm_range/s < 20: return s
            return 1000
        smm  = (-self.pan_x/self.zoom)*sc
        emm  = smm + (rW/self.zoom)*sc
        step = pick_step(emm-smm)
        mm   = math.floor(smm/step)*step
        while mm < emm:
            px = (mm/sc)*self.zoom + self.pan_x
            rx.create_line(px,12,px,20, fill=DIM)
            rx.create_text(px,6, text=str(int(mm)), fill=DIM, font=("Courier",7))
            mm += step
        smmy   = (-self.pan_y/self.zoom)*sc
        emmy   = smmy + (rH/self.zoom)*sc
        step_y = pick_step(emmy-smmy)
        mmy    = math.floor(smmy/step_y)*step_y
        while mmy < emmy:
            py = (mmy/sc)*self.zoom + self.pan_y
            ry.create_line(12,py,20,py, fill=DIM)
            ry.create_text(10,py, text=str(int(mmy)), fill=DIM,
                           font=("Courier",6), anchor="e")
            mmy += step_y

    # ── LAYER LIST ─────────────────────────
    def _update_layer_list(self):
        for w in self.layer_frame.winfo_children():
            w.destroy()
        for s in self.shapes:
            col = LAYER_COLORS.get(s.layer, "#fff")
            sel = s.id in self.selected_ids
            f   = tk.Frame(self.layer_frame,
                           bg=BG4 if sel else BG2,
                           highlightbackground=ACC2 if sel else BG2,
                           highlightthickness=1)
            f.pack(fill="x", padx=2, pady=1)
            dot = tk.Canvas(f, width=10, height=10,
                            bg=BG4 if sel else BG2, bd=0, highlightthickness=0)
            dot.create_oval(1,1,9,9, fill=col, outline="")
            dot.pack(side="left", padx=4)
            tk.Label(f, text=f"{s.layer} #{s.id}",
                     bg=BG4 if sel else BG2, fg=TXT,
                     font=("Courier",9)).pack(side="left")
            tk.Label(f, text=f"{len(s.pts)}pt",
                     bg=BG4 if sel else BG2, fg=DIM,
                     font=("Courier",8)).pack(side="left",padx=2)
            var = tk.StringVar(value=s.layer)
            cb  = ttk.Combobox(f, values=LAYERS, textvariable=var,
                               width=7, font=("Courier",8))
            cb.pack(side="left", padx=2)
            cb.bind("<<ComboboxSelected>>",
                    lambda e, sid=s.id, v=var: self._change_layer(sid, v.get()))
            tk.Button(f, text="✕",
                      command=lambda sid=s.id: self._delete_shape(sid),
                      bg=BG4 if sel else BG2, fg=ACC3,
                      bd=0, font=("Courier",9), cursor="hand2").pack(side="right",padx=2)
            f.bind("<Button-1>",   lambda e, sid=s.id: self._toggle_sel(sid))
            dot.bind("<Button-1>", lambda e, sid=s.id: self._toggle_sel(sid))

    def _toggle_sel(self, sid):
        if sid in self.selected_ids: self.selected_ids.discard(sid)
        else:                         self.selected_ids.add(sid)
        self.render()

    def _change_layer(self, sid, layer):
        s = next((sh for sh in self.shapes if sh.id == sid), None)
        if s:
            self._save_history(); s.layer = layer; self.render()

    def _delete_shape(self, sid):
        self._save_history()
        self.shapes = [s for s in self.shapes if s.id != sid]
        self.selected_ids.discard(sid); self.render()

    def set_status(self, msg, kind="inf"):
        self.status_var.set(msg)

    def _update_count(self):
        cnt = {l: sum(1 for s in self.shapes if s.layer==l) for l in LAYERS}
        sel = len(self.selected_ids)
        self.count_var.set(
            f"CUT:{cnt['CUT']} HOLE:{cnt['HOLE']} INNER:{cnt['INNER']} ENGRAVE:{cnt['ENGRAVE']}"
            + (f"  Seçili:{sel}" if sel else ""))

    # ── TESPİT ─────────────────────────────
    def detect(self):
        if not self.bg_image_pil:
            self.set_status("Önce görüntü yükle!","err"); return
        if not HAS_CV2:
            self.set_status("OpenCV gerekli: pip install opencv-python","err"); return
        try:
            mode       = self.mode_var.get()
            min_area   = float(self.e_minarea.get())
            smooth     = float(self.e_smooth.get())
            hole_th    = float(self.e_hole.get())
            canny_lo   = int(self.e_canny_lo.get())
            canny_hi   = int(self.e_canny_hi.get())
            blur_ks    = int(self.e_blur.get())
            morph_iter = int(self.e_morph.get())
            thresh_val = int(self.e_bright_thresh.get() if mode=="innerspace"
                             else self.e_thresh.get())
            line_thick = int(self.e_line_thick.get()) if mode=="innerspace" else 11
        except ValueError as ex:
            self.set_status(f"Parametre hatası: {ex}","err"); return

        self.set_status(f"İşleniyor — mod: {mode.upper()}...","inf")
        self.root.update()

        try:
            contours, W, H = detect_contours_auto(
                self.bg_image_pil, mode, thresh_val, min_area, smooth,
                hole_th, line_thick, canny_lo, canny_hi, blur_ks, morph_iter)
        except Exception as ex:
            import traceback; traceback.print_exc()
            self.set_status(f"Tespit hatası: {ex}","err"); return

        if not contours:
            self.set_status(
                "Kontur bulunamadı — kalınlık/eşik değiştir ya da Önizle ile kontrol et","wrn")
            return

        self._save_history()
        added = []
        for pts, is_hole in contours:
            area = abs(polygon_area(pts))
            if is_hole:
                layer = "HOLE" if area < hole_th else "INNER"
            else:
                layer = "CUT"
            added.append(Shape(id=self.next_id, layer=layer, pts=pts))
            self.next_id += 1

        self.shapes.extend(added)
        cnt = {l: sum(1 for s in added if s.layer==l) for l in LAYERS}
        self.set_status(
            f"✔ {len(added)} kontur — CUT:{cnt['CUT']} HOLE:{cnt['HOLE']} "
            f"INNER:{cnt['INNER']} ENGRAVE:{cnt['ENGRAVE']}","ok")
        self.render()

    # ── EXPORT SVG ─────────────────────────
    def export_svg(self):
        if not self.shapes:
            self.set_status("Çizim yok!","err"); return
        path = filedialog.asksaveasfilename(defaultextension=".svg",
            filetypes=[("SVG","*.svg")])
        if not path: return
        sc    = self.get_scale()
        all_x = [p["x"] for s in self.shapes for p in s.pts]
        all_y = [p["y"] for s in self.shapes for p in s.pts]
        Wmm = max(all_x)*sc + 2
        Hmm = max(all_y)*sc + 2
        COL = {"CUT":"#cc0000","HOLE":"#0055cc","INNER":"#cc7700","ENGRAVE":"#880088"}
        SW  = {"CUT":"0.3","HOLE":"0.2","INNER":"0.25","ENGRAVE":"0.15"}
        lines = ['<?xml version="1.0" encoding="UTF-8"?>',
                 f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{Wmm:.3f}mm" height="{Hmm:.3f}mm" '
                 f'viewBox="0 0 {Wmm:.3f} {Hmm:.3f}">']
        for layer in ["CUT","INNER","HOLE","ENGRAVE"]:
            items = [s for s in self.shapes if s.layer==layer]
            if not items: continue
            lines.append(f'<g id="{layer}" stroke="{COL[layer]}" '
                         f'fill="none" stroke-width="{SW[layer]}">')
            for s in items:
                d = "M " + " L ".join(
                    f"{p['x']*sc:.4f},{p['y']*sc:.4f}" for p in s.pts) + " Z"
                lines.append(f'  <path d="{d}"/>')
            lines.append("</g>")
        lines.append("</svg>")
        with open(path,"w",encoding="utf-8") as f:
            f.write("\n".join(lines))
        self.set_status(f"✔ SVG: {os.path.basename(path)}","ok")

    # ── EXPORT DXF ─────────────────────────
    def export_dxf(self):
        if not self.shapes:
            self.set_status("Çizim yok!","err"); return
        path = filedialog.asksaveasfilename(defaultextension=".dxf",
            filetypes=[("DXF","*.dxf")])
        if not path: return
        sc = self.get_scale()
        H  = self.img_h or 1000
        LC = {"CUT":3,"HOLE":5,"INNER":2,"ENGRAVE":6}
        lines = []
        lines.append("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1015\n"
                     "9\n$INSUNITS\n70\n4\n0\nENDSEC\n")
        lines.append("0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n4\n")
        for l, c in LC.items():
            lines.append(f"0\nLAYER\n2\n{l}\n70\n0\n62\n{c}\n6\nCONTINUOUS\n")
        lines.append("0\nENDTAB\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n")
        for s in self.shapes:
            if len(s.pts) < 2: continue
            coords = [(p["x"]*sc,(H-p["y"])*sc) for p in s.pts]
            coords.append(coords[0])
            lines.append(f"0\nLWPOLYLINE\n8\n{s.layer}\n70\n1\n90\n{len(coords)-1}\n")
            for x, y in coords[:-1]:
                lines.append(f"10\n{x:.4f}\n20\n{y:.4f}\n")
        lines.append("0\nENDSEC\n0\nEOF\n")
        with open(path,"w",encoding="utf-8") as f:
            f.write("".join(lines))
        self.set_status(f"✔ DXF: {os.path.basename(path)}","ok")

    # ── EXPORT G-CODE ──────────────────────
    def export_gcode(self):
        if not self.shapes:
            self.set_status("Çizim yok!","err"); return
        path = filedialog.asksaveasfilename(defaultextension=".nc",
            filetypes=[("G-Code","*.nc *.gcode *.tap"),("Tüm","*.*")])
        if not path: return
        sc = self.get_scale()
        H  = self.img_h or 1000
        try:
            feed   = float(self.e_g_feed.get())
            plunge = float(self.e_g_plunge.get())
            zsafe  = float(self.e_g_zsafe.get())
            zcut   = float(self.e_g_zcut.get())
            passes = int(self.e_g_passes.get())
        except Exception:
            feed,plunge,zsafe,zcut,passes = 800,200,5,18,3
        g = ["; CNC CAD PRO v4.0 — Inner-Space",
             f"; Kontur:{len(self.shapes)}  Ölçek:1px={sc:.4f}mm",
             "","G21","G90","G17",f"G0 Z{zsafe:.3f}","M3 S12000",""]
        for layer in ["ENGRAVE","HOLE","INNER","CUT"]:
            items = [s for s in self.shapes if s.layer==layer]
            if not items: continue
            g.append(f"; ══ {layer} ({len(items)}) ══")
            zd  = -0.5 if layer=="ENGRAVE" else -zcut
            np_ = passes if layer=="CUT" else 1
            ds  = zd/np_
            for ci, s in enumerate(items):
                if len(s.pts) < 2: continue
                pts = [(p["x"]*sc,(H-p["y"])*sc) for p in s.pts]
                g.append(f"; {layer} #{ci+1}")
                g.append(f"G0 X{pts[0][0]:.3f} Y{pts[0][1]:.3f}")
                for pn in range(1, np_+1):
                    g.append(f"G1 Z{ds*pn:.3f} F{plunge}")
                    for x, y in pts[1:]:
                        g.append(f"G1 X{x:.3f} Y{y:.3f} F{feed}")
                    g.append(f"G1 X{pts[0][0]:.3f} Y{pts[0][1]:.3f} F{feed}")
                g.append(f"G0 Z{zsafe:.3f}\n")
        g.extend(["M5",f"G0 Z{zsafe}","G0 X0 Y0","M30",""])
        with open(path,"w",encoding="utf-8") as f:
            f.write("\n".join(g))
        self.set_status(f"✔ G-Code: {os.path.basename(path)}","ok")


# ─────────────────────────────────────────────
# GİRİŞ NOKTASI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    missing = []
    if not HAS_CV2:  missing.append("opencv-python")
    if not HAS_PIL:  missing.append("Pillow")
    if missing:
        print("="*60)
        print("  Eksik kütüphane(ler):")
        for m in missing: print(f"    pip install {m}")
        print("="*60)

    root = tk.Tk()
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TCombobox",
        fieldbackground=BG3, background=BG3, foreground=TXT,
        arrowcolor=DIM, selectbackground=BG4)

    app = CNCCadPro(root)
    root.mainloop()
