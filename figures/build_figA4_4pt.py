#!/usr/bin/env python3
"""Generate ZipBench-style Appendix Figure A4 (figA4_4pt_diagnostics) directly from
the ACL2027 4.0-upgrade experimental CSVs:
  (a) Controlled Partial Ambiguous-Block Disclosure (0%->100%, 10 repeats)
  (b) Sub-Roster Scaling (M=4..24 Platinum, M=4..14 MMLU; 15 random rosters)
  (c) 1D Hyperparameter Sensitivity Plateau (20 configs + zero-tuning Simple)
  (d) Unique-Answer Judge-Call Matched Budget Comparison
"""

import csv
import os
import subprocess
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
R4 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "acl2027-4pt-experiments", "results")

SERIF = "'Times New Roman', Georgia, Times, serif"
C_BURG = "#8B1E24"
C_BURG_DARK = "#681318"
C_GOLD = "#EAB308"
C_GOLD_BAR = "#F2C94C"
C_CREAM = "#F5DFB0"
C_BLUSH = "#C88B86"
C_OCHRE = "#D99B3D"
C_TERRA = "#B15E48"
C_SLATE = "#335C81"
C_INK = "#1E1E1E"
C_AXIS = "#2D2D2D"
C_GRID = "#E7E4DD"

BAR_RAMP7 = [
    "#F2C94C",
    "#E6B04A",
    "#DA9648",
    "#CC7D46",
    "#BD6543",
    "#A6473D",
    "#7C252E",
]


def render_svg(svg: str, stem: str, png_w: int = 2400):
    svg_p = os.path.join(HERE, f"{stem}.svg")
    pdf_p = os.path.join(HERE, f"{stem}.pdf")
    png_p = os.path.join(HERE, f"{stem}.png")
    with open(svg_p, "w", encoding="utf-8") as f:
        f.write(svg)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", "-o", pdf_p, svg_p], check=True)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "png", "-w", str(png_w), "-o", png_p, svg_p], check=True)
    print(f"Rendered {stem}.pdf and {stem}.png")


def svg_wrap(W, H, body):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      .sec-hdr {{ font-family: {SERIF}; font-size: 14.2px; font-weight: 700; fill: {C_INK}; }}
      .sub-hdr {{ font-family: {SERIF}; font-size: 12.4px; font-weight: 700; fill: {C_INK}; }}
      .axis-lbl {{ font-family: {SERIF}; font-size: 11.4px; fill: {C_INK}; }}
      .tick {{ font-family: {SERIF}; font-size: 10.4px; fill: #333333; }}
      .tick-sm {{ font-family: {SERIF}; font-size: 9.4px; fill: #333333; }}
      .bar-lbl {{ font-family: {SERIF}; font-size: 10.8px; fill: {C_INK}; }}
      .bar-lbl-b {{ font-family: {SERIF}; font-size: 11.0px; font-weight: 700; fill: {C_INK}; }}
      .ann {{ font-family: {SERIF}; font-size: 10.0px; fill: {C_INK}; }}
      .ann-b {{ font-family: {SERIF}; font-size: 10.2px; font-weight: 700; }}
      .leg {{ font-family: {SERIF}; font-size: 10.4px; fill: {C_INK}; }}
      .halo {{ paint-order: stroke; stroke: #FFFFFF; stroke-width: 3px; stroke-linejoin: round; }}
    </style>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {body}
</svg>
'''


def build_figA4():
    W, H = 1040, 535
    p = []

    # =========================================================================
    # PANEL (a) [Top-Left]: Controlled Partial Disclosure (0%->100%, 10 reps)
    # =========================================================================
    p.append('<text x="12" y="19" class="sec-hdr">(a) Controlled Partial Block Disclosure (0%&#x2013;100%, 10 repeats)</text>')
    pd_data = defaultdict(list)
    with open(f"{R4}/exp2_partial_disclosure.csv") as f:
        for r in csv.DictReader(f):
            pd_data[r["source"]].append({
                "frac": float(r["block_frac"]) * 100.0,
                "fs_m": float(r["fixed_scores_mean"]), "fs_s": float(r["fixed_scores_sd"]),
                "ff_m": float(r["fixed_full_mean"]),   "ff_s": float(r["fixed_full_sd"]),
                "rp_m": float(r["replanned_mean"]),    "rp_s": float(r["replanned_sd"]),
            })

    sub_a = [
        ("mmlu", "MMLU-Redux (50% budget)", 58, 268, 30.0, 90.0, [30, 50, 70, 90]),
        ("platinum", "PlatinumBench (50% budget)", 312, 520, 10.0, 48.0, [10, 20, 30, 40]),
    ]
    ay0, ay1 = 44, 198
    p.append('<text x="20" y="121" text-anchor="middle" transform="rotate(-90 20 121)" class="axis-lbl">Certified reversals</text>')

    for src, ttl, x0, x1, ymin, ymax, yticks in sub_a:
        p.append(f'<text x="{(x0+x1)/2:.1f}" y="37" text-anchor="middle" class="sub-hdr">{ttl}</text>')
        p.append(f'<rect x="{x0}" y="{ay0}" width="{x1-x0}" height="{ay1-ay0}" fill="#FFFFFF" stroke="{C_AXIS}" stroke-width="0.95"/>')

        def ax(v): return x0 + (v / 100.0) * (x1 - x0)
        def ay(v): return ay1 - (v - ymin) / (ymax - ymin) * (ay1 - ay0)

        for yt in yticks:
            yy = ay(yt)
            p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.7"/>')
            p.append(f'<text x="{x0-5}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yt}</text>')
        for xt in (0, 25, 50, 75, 100):
            xx = ax(xt)
            p.append(f'<line x1="{xx:.1f}" y1="{ay0}" x2="{xx:.1f}" y2="{ay1}" stroke="{C_GRID}" stroke-width="0.7"/>')
            p.append(f'<line x1="{xx:.1f}" y1="{ay1}" x2="{xx:.1f}" y2="{ay1+3.5}" stroke="{C_AXIS}" stroke-width="0.9"/>')
            p.append(f'<text x="{xx:.1f}" y="{ay1+14}" text-anchor="middle" class="tick">{xt}%</text>')

        rows = pd_data[src]
        # Shaded cream ribbon between Replanned and Fixed-Scores
        rt = " ".join(f"{ax(r['frac']):.1f},{ay(r['rp_m']):.1f}" for r in rows)
        rb = " ".join(f"{ax(r['frac']):.1f},{ay(r['fs_m']):.1f}" for r in reversed(rows))
        p.append(f'<polygon points="{rt} {rb}" fill="{C_CREAM}" fill-opacity="0.48"/>')

        # 3 curves
        curves = [
            ("ff_m", "ff_s", C_TERRA, "3,2.5", 1.6, "tri"),
            ("fs_m", "fs_s", C_SLATE, "5,2.5", 1.7, "sq"),
            ("rp_m", "rp_s", C_BURG,  "none",  2.1, "circ"),
        ]
        for mk, sk, col, dash, sw, shp in curves:
            pts = " ".join(f"{ax(r['frac']):.1f},{ay(r[mk]):.1f}" for r in rows)
            da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
            for r in rows:
                cx, cy = ax(r["frac"]), ay(r[mk])
                sd = r[sk]
                if sd > 0.15:
                    yhi = ay(min(ymax, r[mk] + sd))
                    ylo = ay(max(ymin, r[mk] - sd))
                    p.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="{col}" stroke-width="1.0"/>')
                if shp == "circ":
                    p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.5"/>')
                elif shp == "sq":
                    p.append(f'<rect x="{cx-2.6:.1f}" y="{cy-2.6:.1f}" width="5.2" height="5.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.2"/>')
                else:
                    p.append(f'<polygon points="{cx:.1f},{cy-3.0:.1f} {cx+2.8:.1f},{cy+2.4:.1f} {cx-2.8:.1f},{cy+2.4:.1f}" fill="#FFFFFF" stroke="{col}" stroke-width="1.2"/>')

        if src == "platinum":
            p.append(f'<text x="{ax(48):.1f}" y="{ay(15.6):.1f}" text-anchor="middle" class="ann-b halo" fill="{C_TERRA}">Threshold cliff (flat 14&#x2192;43)</text>')
            p.append(f'<text x="{ax(40):.1f}" y="{ay(37.5):.1f}" text-anchor="middle" class="ann-b halo" fill="{C_BURG}">Replanned climbs smoothly</text>')

    p.append('<text x="290" y="226" text-anchor="middle" class="axis-lbl">Disclosed ambiguous equality blocks (%)</text>')
    # Legend for (a)
    la = [
        ("Replanned (EquiCert)", C_BURG, "none", 2.1, "circ", 52),
        ("Fixed Scores schedule", C_SLATE, "5,2.5", 1.7, "sq", 215),
        ("Fixed Full schedule", C_TERRA, "3,2.5", 1.6, "tri", 380),
    ]
    for lbl, col, dash, sw, shp, lx in la:
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        p.append(f'<line x1="{lx}" y1="242" x2="{lx+16}" y2="242" stroke="{col}" stroke-width="{sw}"{da}/>')
        p.append(f'<text x="{lx+20}" y="245.5" class="leg">{lbl}</text>')

    # =========================================================================
    # PANEL (b) [Top-Right]: Sub-Roster Scaling (M=4..24 / 4..14, 15 rosters)
    # =========================================================================
    p.append('<text x="556" y="19" class="sec-hdr">(b) Sub-Roster Scaling Across Roster Sizes M (15 draws/reduced M)</text>')
    sr_data = defaultdict(list)
    with open(f"{R4}/exp2_subroster_scaling.csv") as f:
        for r in csv.DictReader(f):
            sr_data[r["source"]].append({
                "M": int(r["M"]),
                "sc": float(r["scores_recall"]), "sc_sd": float(r["scores_sd"]),
                "f1": float(r["oneflag_recall"]),
                "fu": float(r["full_recall"]),   "fu_sd": float(r["full_sd"]),
                "sb": float(r["sep_bits_recall"]),
            })

    sub_b = [
        ("mmlu", "MMLU-Redux (M = 4&#x2013;14)", 592, 792, [4, 8, 12, 14], 3, 15),
        ("platinum", "PlatinumBench (M = 4&#x2013;24)", 832, 1028, [4, 8, 12, 16, 24], 2, 26),
    ]
    by0, by1 = 44, 198
    p.append('<text x="562" y="121" text-anchor="middle" transform="rotate(-90 562 121)" class="axis-lbl">Reversal recall (%)</text>')

    for src, ttl, x0, x1, xticks, xmin, xmax in sub_b:
        p.append(f'<text x="{(x0+x1)/2:.1f}" y="37" text-anchor="middle" class="sub-hdr">{ttl}</text>')
        p.append(f'<rect x="{x0}" y="{by0}" width="{x1-x0}" height="{by1-by0}" fill="#FFFFFF" stroke="{C_AXIS}" stroke-width="0.95"/>')

        def bx(v): return x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
        def by(v): return by1 - (v / 105.0) * (by1 - by0)

        for yt in (0, 25, 50, 75, 100):
            yy = by(yt)
            p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.7"/>')
            p.append(f'<text x="{x0-5}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yt}%</text>')
        for xt in xticks:
            xx = bx(xt)
            p.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by1}" stroke="{C_GRID}" stroke-width="0.7"/>')
            p.append(f'<line x1="{xx:.1f}" y1="{by1}" x2="{xx:.1f}" y2="{by1+3.5}" stroke="{C_AXIS}" stroke-width="0.9"/>')
            p.append(f'<text x="{xx:.1f}" y="{by1+14}" text-anchor="middle" class="tick">{xt}</text>')

        rows = sr_data[src]
        rt = " ".join(f"{bx(r['M']):.1f},{by(r['fu']):.1f}" for r in rows)
        rb = " ".join(f"{bx(r['M']):.1f},{by(r['sc']):.1f}" for r in reversed(rows))
        p.append(f'<polygon points="{rt} {rb}" fill="{C_CREAM}" fill-opacity="0.45"/>')

        for key, col, dash, sw, shp in [
            ("sb", "#557A95", "1.5,2", 1.2, "none"),
            ("sc", C_SLATE, "4,2.5", 1.6, "tri"),
            ("f1", C_OCHRE, "5,2.5", 1.6, "sq"),
            ("fu", C_BURG, "none", 2.1, "circ"),
        ]:
            pts = " ".join(f"{bx(r['M']):.1f},{by(r[key]):.1f}" for r in rows)
            da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
            p.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{da}/>')
            for r in rows:
                cx, cy = bx(r["M"]), by(r[key])
                if shp == "circ":
                    p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="#FFFFFF" stroke="{col}" stroke-width="1.5"/>')
                elif shp == "sq":
                    p.append(f'<rect x="{cx-2.5:.1f}" y="{cy-2.5:.1f}" width="5.0" height="5.0" fill="#FFFFFF" stroke="{col}" stroke-width="1.2"/>')
                elif shp == "tri":
                    p.append(f'<polygon points="{cx:.1f},{cy-3.0:.1f} {cx+2.8:.1f},{cy+2.4:.1f} {cx-2.8:.1f},{cy+2.4:.1f}" fill="#FFFFFF" stroke="{col}" stroke-width="1.2"/>')

        if src == "platinum":
            p.append(f'<text x="{bx(15):.1f}" y="{by(70):.1f}" text-anchor="middle" class="ann-b halo" fill="{C_BURG}">Full &gt; SepB* at all M</text>')
        else:
            p.append(f'<text x="{bx(10):.1f}" y="{by(58):.1f}" text-anchor="middle" class="ann-b halo" fill="{C_BURG}">+13.4 to +19.1 pp</text>')

    p.append('<text x="812" y="226" text-anchor="middle" class="axis-lbl">Roster size M (systems)</text>')
    lb = [
        ("Full equality", C_BURG, "none", 2.1, 588),
        ("One-flag", C_OCHRE, "5,2.5", 1.6, 692),
        ("Scores only", C_SLATE, "4,2.5", 1.6, 774),
        ("SepB* oracle", "#557A95", "1.5,2", 1.2, 870),
    ]
    for lbl, col, dash, sw, lx in lb:
        da = f' stroke-dasharray="{dash}"' if dash != "none" else ""
        p.append(f'<line x1="{lx}" y1="242" x2="{lx+16}" y2="242" stroke="{col}" stroke-width="{sw}"{da}/>')
        p.append(f'<text x="{lx+20}" y="245.5" class="leg">{lbl}</text>')

    # Horizontal divider
    p.append('<line x1="12" y1="260" x2="1028" y2="260" stroke="#E5E1D8" stroke-width="0.9"/>')

    # =========================================================================
    # PANEL (c) [Bottom-Left]: 1D Hyperparameter Sensitivity Plateau (20 cfgs)
    # =========================================================================
    p.append('<text x="12" y="280" class="sec-hdr">(c) Planner Sensitivity Plateau Across 20 Perturbations &amp; Zero-Tuning Simple</text>')
    sens = []
    with open(f"{R4}/exp1_sensitivity_and_simple.csv") as f:
        for r in csv.DictReader(f):
            sens.append((r["config"], float(r["mmlu_pos"]), float(r["plat_pos"])))

    # Group sensitivity dots cleanly into 6 x-categories:
    # 0: Frozen/Simple/Unit, 1: Pool K, 2: Def. exp, 3: Cost exp, 4: Bonus, 5: Batch %
    def cat_of(cfg):
        if cfg in ("pack_width_frozen", "pack_simple_all", "pack_unit_exponents"):
            return 0
        if cfg.startswith("sweep_pool"): return 1
        if cfg.startswith("sweep_def"): return 2
        if cfg.startswith("sweep_cost"): return 3
        if cfg.startswith("sweep_bonus"): return 4
        return 5

    cat_lbls = ["Frozen/\nSimple", "Pool K\n(16..all)", "Def. exp\n(1..2)", "Cost exp\n(1..2)", "Bonus\n(0..5)", "Batch\n(1..10%)"]
    sub_c = [
        ("mmlu", "MMLU-Redux (F = 94)", 56, 268, 60.0, 90.0, [65, 75, 85], 72.7, 79.0, 1),
        ("platinum", "PlatinumBench (F = 104)", 312, 520, 18.0, 50.0, [20, 30, 40, 50], 28.0, 26.0, 2),
    ]
    cy0, cy1 = 304, 480
    p.append('<text x="20" y="392" text-anchor="middle" transform="rotate(-90 20 392)" class="axis-lbl">Certified reversals</text>')

    for src, ttl, x0, x1, ymin, ymax, yticks, qbc_v, bstar_v, vidx in sub_c:
        p.append(f'<text x="{(x0+x1)/2:.1f}" y="297" text-anchor="middle" class="sub-hdr">{ttl}</text>')
        p.append(f'<rect x="{x0}" y="{cy0}" width="{x1-x0}" height="{cy1-cy0}" fill="#FFFFFF" stroke="{C_AXIS}" stroke-width="0.95"/>')

        def cx_map(ci): return x0 + (ci + 0.5) / 6.0 * (x1 - x0)
        def cy_map(v): return cy1 - (v - ymin) / (ymax - ymin) * (cy1 - cy0)

        # Highlight high plateau band (80-82 MMLU, 38-45 Platinum)
        plo, phi = (80.0, 82.0) if src == "mmlu" else (38.0, 45.0)
        p.append(f'<rect x="{x0+0.6:.1f}" y="{cy_map(phi):.1f}" width="{x1-x0-1.2:.1f}" height="{cy_map(plo)-cy_map(phi):.1f}" fill="{C_CREAM}" fill-opacity="0.65"/>')

        for yt in yticks:
            yy = cy_map(yt)
            p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="0.7"/>')
            p.append(f'<text x="{x0-5}" y="{yy+3.5:.1f}" text-anchor="end" class="tick">{yt}</text>')

        # Reference lines: QBC margin and B*
        yq = cy_map(qbc_v)
        yb = cy_map(bstar_v)
        p.append(f'<line x1="{x0}" y1="{yq:.1f}" x2="{x1}" y2="{yq:.1f}" stroke="#7A4988" stroke-width="1.2" stroke-dasharray="3,2"/>')
        p.append(f'<line x1="{x0}" y1="{yb:.1f}" x2="{x1}" y2="{yb:.1f}" stroke="{C_SLATE}" stroke-width="1.2" stroke-dasharray="4,2.5"/>')
        p.append(f'<text x="{x1-3}" y="{yq-3:.1f}" text-anchor="end" class="ann-b halo" fill="#7A4988">QBC={qbc_v:.1f}</text>')
        if src == "mmlu":
            p.append(f'<text x="{x1-3}" y="{yb+11:.1f}" text-anchor="end" class="ann-b halo" fill="{C_SLATE}">B*={int(bstar_v)}</text>')
        else:
            p.append(f'<text x="{x1-3}" y="{yb+11:.1f}" text-anchor="end" class="ann-b halo" fill="{C_SLATE}">B*={int(bstar_v)}</text>')

        # Plot grouped dots
        by_cat = defaultdict(list)
        for cfg, mv, pv in sens:
            by_cat[cat_of(cfg)].append((cfg, mv if src == "mmlu" else pv))

        for ci in range(6):
            gx = cx_map(ci)
            l1, l2 = cat_lbls[ci].split("\n")
            p.append(f'<text x="{gx:.1f}" y="{cy1+12}" text-anchor="middle" class="tick-sm">{l1}</text>')
            p.append(f'<text x="{gx:.1f}" y="{cy1+22}" text-anchor="middle" class="tick-sm">{l2}</text>')
            items = by_cat[ci]
            n_it = len(items)
            for idx, (cfg, val) in enumerate(items):
                dx = (idx - (n_it - 1) / 2.0) * 6.5
                px, py = gx + dx, cy_map(val)
                if cfg == "pack_width_frozen":
                    p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{C_BURG}" stroke="#FFFFFF" stroke-width="1.0"/>')
                elif cfg == "pack_simple_all":
                    p.append(f'<rect x="{px-3.6:.1f}" y="{py-3.6:.1f}" width="7.2" height="7.2" fill="{C_GOLD_BAR}" stroke="{C_BURG_DARK}" stroke-width="1.1"/>')
                else:
                    p.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.1" fill="{C_OCHRE}" stroke="{C_BURG_DARK}" stroke-width="0.9"/>')

        p.append(f'<text x="{x0+4}" y="{cy_map(phi)-6.5:.1f}" class="ann-b halo" fill="{C_BURG_DARK}">Plateau: {int(plo)}&#x2013;{int(phi)}</text>')

    # Mini legend for (c)
    p.append(f'<circle cx="98" cy="520" r="3.8" fill="{C_BURG}"/>')
    p.append('<text x="106" y="523.5" class="leg">Frozen pack_width</text>')
    p.append(f'<rect x="220" y="516.5" width="7" height="7" fill="{C_GOLD_BAR}" stroke="{C_BURG_DARK}" stroke-width="1"/>')
    p.append('<text x="232" y="523.5" class="leg">Simple (0-tune)</text>')
    p.append(f'<circle cx="338" cy="520" r="3.1" fill="{C_OCHRE}" stroke="{C_BURG_DARK}" stroke-width="0.9"/>')
    p.append('<text x="346" y="523.5" class="leg">1D perturbations (18)</text>')

    # =========================================================================
    # PANEL (d) [Bottom-Right]: Matched Unique-Answer Judge-Call Comparison
    # =========================================================================
    p.append('<text x="556" y="280" class="sec-hdr">(d) Equal Unique-Answer Judge-Call Budget (5,510 MMLU / 3,798 Plat.)</text>')
    uc = {}
    with open(f"{R4}/exp3_matched_ucall_budget.csv") as f:
        for r in csv.DictReader(f):
            uc[(r["source"], r["method"])] = (float(r["yes_mean"]), float(r["yes_sd"]))

    umeth = [
        ("pack_full", "EquiCert (Full)", True),
        ("pack_simple", "EquiCert-Simple", True),
        ("pack_unanimous", "One-flag", False),
        ("qbc_margin", "QBC margin", False),
        ("answers", "Answer dis.", False),
        ("pack_bits", "Scores only", False),
        ("uniform", "Uniform", False),
    ]
    sub_d = [
        ("mmlu", "MMLU (5,510 calls; 7.1% naive)", 650, 828, 94.0, [0, 30, 60, 90]),
        ("platinum", "Platinum (3,798 calls; 5.2% naive)", 854, 1028, 52.0, [0, 15, 30, 45]),
    ]
    dy0, dy1 = 304, 480
    rh = (dy1 - dy0) / len(umeth)

    for s_idx, (src, ttl, x0, x1, xmax, xticks) in enumerate(sub_d):
        p.append(f'<text x="{(x0+x1)/2:.1f}" y="297" text-anchor="middle" class="sub-hdr">{ttl}</text>')
        p.append(f'<rect x="{x0}" y="{dy0}" width="{x1-x0}" height="{dy1-dy0}" fill="#FFFFFF" stroke="{C_AXIS}" stroke-width="0.95"/>')

        def dx(v): return x0 + (v / xmax) * (x1 - x0)

        for xt in xticks:
            tx = dx(xt)
            p.append(f'<line x1="{tx:.1f}" y1="{dy0}" x2="{tx:.1f}" y2="{dy1}" stroke="{C_GRID}" stroke-width="0.7"/>')
            p.append(f'<line x1="{tx:.1f}" y1="{dy1}" x2="{tx:.1f}" y2="{dy1+3.5}" stroke="{C_AXIS}" stroke-width="0.9"/>')
            p.append(f'<text x="{tx:.1f}" y="{dy1+14}" text-anchor="middle" class="tick">{xt}</text>')

        for r_idx, (mkey, mlbl, is_b) in enumerate(umeth):
            cy = dy0 + (r_idx + 0.5) * rh
            if s_idx == 0:
                p.append(f'<text x="{x0-6}" y="{cy+3.6:.1f}" text-anchor="end" class="{"bar-lbl-b" if is_b else "bar-lbl"}">{mlbl}</text>')
            mu, sd = uc[(src, mkey)]
            bw = max(dx(mu) - x0, 1.8 if mu == 0 else 3.0)
            bh = rh * 0.66
            p.append(f'<rect x="{x0}" y="{cy-bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{BAR_RAMP7[r_idx]}" stroke="#3B2F2F" stroke-width="0.75"/>')
            if sd > 0.05:
                el, eh = dx(max(0.0, mu - sd)), dx(min(xmax, mu + sd))
                p.append(f'<line x1="{el:.1f}" y1="{cy:.1f}" x2="{eh:.1f}" y2="{cy:.1f}" stroke="#1E1E1E" stroke-width="1.0"/>')
            vx = dx(mu + sd) + 4
            if vx > x1 - 24:
                p.append(f'<text x="{dx(mu)-4:.1f}" y="{cy+3.5:.1f}" text-anchor="end" class="ann-b" fill="#1E1E1E">{mu:.1f}</text>')
            else:
                p.append(f'<text x="{vx:.1f}" y="{cy+3.5:.1f}" class="ann-b halo" fill="{C_BURG_DARK if r_idx in (0,1) else C_INK}">{mu:.1f}</text>')

    p.append('<text x="840" y="514" text-anchor="middle" class="axis-lbl">Certified reversals at identical unique-answer judge calls (&#x2191;)</text>')

    return svg_wrap(W, H, "\n  ".join(p))


if __name__ == "__main__":
    render_svg(build_figA4(), "figA4_4pt_diagnostics")
