#!/usr/bin/env python3
"""Generate EssenceBench-style (ICLR 2026) 3-lane Figure 1 for EquiCert (ACL 2027).
Exact design DNA matched from EssenceBench Fig. 3 (arXiv:2510.10457):
  - Font: 'Chalkboard SE' (exact font embedded in EssenceBench PDF!) + Georgia serif math
  - Outer navy-slate dashed rounded frame + 2 horizontal dashed lane dividers
  - Solid black numbered step circles (1, 2, 3) on the left of each lane
  - Pure white airy canvas, soft gray block/curved arrows, dashed inner computation frames
  - Soft sage-green check / coral-peach cross circular score matrices with custom LLM icons
  - Crisp vector icons (private archive badge, padlock, neural EB estimator, 3D pastel cylinders,
    mini bar charts, dual-color curved 5%-batch repeat icon on the right border, trophy/shield badges)
Zero Unicode subscript tofu boxes (all subscripts via native SVG <tspan>), zero overlaps!
Pure crisp vector SVG -> PDF/PNG via rsvg-convert (W=1060, H=620).
"""

import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))

FONT_MAIN = "'Chalkboard SE', 'Chalkboard', 'Arial Rounded MT Bold', sans-serif"
FONT_MATH = "Georgia, 'Times New Roman', serif"


def sub(txt, sz="8.5"):
    return f'<tspan baseline-shift="sub" font-size="{sz}">{txt}</tspan>'


def sup(txt, sz="8.5"):
    return f'<tspan baseline-shift="super" font-size="{sz}">{txt}</tspan>'


def m_it(txt):
    return f'<tspan font-family="{FONT_MATH}" font-style="italic">{txt}</tspan>'


def hat_mark(cx, y_top, col="#1F2937"):
    """Crisp vector circumflex hat above a symbol."""
    return f'<path d="M{cx-3.2},{y_top+2.8} L{cx},{y_top} L{cx+3.2},{y_top+2.8}" fill="none" stroke="{col}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>'


# ---------------------------------------------------------------------------
# Reusable Crisp Vector Icons & Primitives (EssenceBench Visual Vocabulary)
# ---------------------------------------------------------------------------

def step_circle(cx, cy, num):
    return (
        f'<circle cx="{cx}" cy="{cy}" r="13.5" fill="#111827"/>'
        f'<text x="{cx}" y="{cy + 5.5}" text-anchor="middle" class="step-num">{num}</text>'
    )


def gray_block_arrow_right(x, y, length=34, shaft_h=12, head_w=13, head_h=24):
    sx2 = x + length - head_w
    hy = shaft_h / 2
    hh = head_h / 2
    pts = (
        f"{x},{y - hy} {sx2},{y - hy} {sx2},{y - hh} "
        f"{x + length},{y} {sx2},{y + hh} {sx2},{y + hy} {x},{y + hy}"
    )
    return f'<polygon points="{pts}" fill="url(#grayArrowH)"/>'


def gray_block_arrow_up(x, y_bottom, length=18, shaft_w=9, head_h=8, head_w=17):
    sy2 = y_bottom - length + head_h
    hx = shaft_w / 2
    hw = head_w / 2
    pts = (
        f"{x - hx},{y_bottom} {x + hx},{y_bottom} {x + hx},{sy2} {x + hw},{sy2} "
        f"{x},{y_bottom - length} {x - hw},{sy2} {x - hx},{sy2}"
    )
    return f'<polygon points="{pts}" fill="#D1D5DB"/>'


def curved_gray_arrow(path_d, tip_pts):
    return (
        f'<path d="{path_d}" fill="none" stroke="#D1D5DB" stroke-width="7.5" stroke-linecap="round"/>'
        f'<polygon points="{tip_pts}" fill="#D1D5DB"/>'
    )


def llm_icon(kind, cx, cy, s=1.0):
    """4 crisp stylized LLM logos inspired by EssenceBench's Qwen / Meta / OpenAI icons."""
    g = [f'<g transform="translate({cx},{cy}) scale({s})">']
    if kind == "violet_star":
        g.append('<polygon points="0,-9 2.6,-3 8.5,-4.5 4.2,0.5 7.5,6.5 1.2,4 -1.5,9.2 -3.5,3.2 -9,4 -4.5,-1 -7.5,-6.5 -2,-4" fill="#6366F1" stroke="#4338CA" stroke-width="0.8"/>')
        g.append('<circle cx="0" cy="0" r="2.6" fill="#FFFFFF"/>')
    elif kind == "blue_loop":
        g.append('<path d="M-8,0 C-8,-5 -3,-5 0,0 C3,5 8,5 8,0 C8,-5 3,-5 0,0 C-3,5 -8,5 -8,0 Z" fill="none" stroke="#2563EB" stroke-width="2.6" stroke-linejoin="round"/>')
    elif kind == "coral_prism":
        g.append('<rect x="-8" y="-8" width="16" height="16" rx="4" fill="#F97316"/>')
        g.append('<path d="M-4,4 L0,-5 L4,4 M-2.6,1.2 L2.6,1.2" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
    else:
        g.append('<rect x="-8.5" y="-8.5" width="17" height="17" rx="4.5" fill="#1F2937"/>')
        g.append('<circle cx="0" cy="0" r="4.6" fill="none" stroke="#FFFFFF" stroke-width="1.6"/>')
        g.append('<line x1="-4.5" y1="-2" x2="4.5" y2="2" stroke="#FFFFFF" stroke-width="1.2"/>')
        g.append('<line x1="-2" y1="4.5" x2="2" y2="-4.5" stroke="#FFFFFF" stroke-width="1.2"/>')
    g.append("</g>")
    return "".join(g)


def custodian_icon(cx, cy):
    """Warm amber benchmark archive icon with crisp red private padlock."""
    return f'''<g transform="translate({cx},{cy})">
      <rect x="-24" y="-22" width="44" height="44" rx="11" fill="#FEF3C7" stroke="#F59E0B" stroke-width="1.8"/>
      <rect x="-15" y="-12" width="26" height="5.5" rx="2.5" fill="#F59E0B"/>
      <rect x="-15" y="-3" width="26" height="4" rx="2" fill="#FBBF24"/>
      <rect x="-15" y="4" width="18" height="4" rx="2" fill="#FBBF24"/>
      <rect x="-15" y="11" width="14" height="4" rx="2" fill="#FCD34D"/>
      <circle cx="15" cy="14" r="12" fill="#FFFFFF" stroke="#EF4444" stroke-width="1.6"/>
      <path d="M11.5,13 V10.8 C11.5,8.6 13,7.3 15,7.3 C17,7.3 18.5,8.6 18.5,10.8 V13" fill="none" stroke="#DC2626" stroke-width="1.8" stroke-linecap="round"/>
      <rect x="10" y="12.6" width="10" height="8" rx="2" fill="#DC2626"/>
      <circle cx="15" cy="16.2" r="1.2" fill="#FFFFFF"/>
    </g>'''


def shield_badge_icon(cx, cy, s=0.95):
    """Crisp blue-indigo shield icon next to Public Bounds header."""
    return f'''<g transform="translate({cx},{cy}) scale({s})">
      <path d="M0,-10 L8.5,-6.5 V1.5 C8.5,6.5 4.8,9.8 0,11.5 C-4.8,9.8 -8.5,6.5 -8.5,1.5 V-6.5 Z" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M-3.4,0.8 L-0.8,3.4 L4.0,-2.4" fill="none" stroke="#1D4ED8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>'''


def medal_badge_icon(cx, cy, s=0.95):
    """Crisp emerald-gold verification seal badge next to Certified Rank Reversals."""
    return f'''<g transform="translate({cx},{cy}) scale({s})">
      <circle cx="0" cy="-1.5" r="8.5" fill="#D1FAE5" stroke="#059669" stroke-width="1.5"/>
      <path d="M-3.5,-1.5 L-0.8,1.2 L4.0,-4.2" fill="none" stroke="#047857" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>
    </g>'''


def neural_predictor_icon(cx, cy, label="EB Projector"):
    """Crisp black-line neural-net node icon (exact twin of EssenceBench Predictor/Attributor!)."""
    nodes_l = [(-15, -10), (-15, 0), (-15, 10)]
    nodes_m = [(0, -13), (0, -4.3), (0, 4.3), (0, 13)]
    nodes_r = [(15, -6), (15, 6)]
    edges = []
    for x1, y1 in nodes_l:
        for x2, y2 in nodes_m:
            edges.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#374151" stroke-width="1.15"/>')
    for x1, y1 in nodes_m:
        for x2, y2 in nodes_r:
            edges.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#374151" stroke-width="1.15"/>')
    circs = []
    for x, y in nodes_l + nodes_m + nodes_r:
        circs.append(f'<circle cx="{x}" cy="{y}" r="3.1" fill="#FFFFFF" stroke="#111827" stroke-width="1.5"/>')
    return (
        f'<g transform="translate({cx},{cy})">'
        + "".join(edges)
        + "".join(circs)
        + f'<text x="0" y="29" text-anchor="middle" class="lbl-sm">{label}</text></g>'
    )


def cylinder_icon(cx, cy, w, h, top_col, body_col, str_col, label="", sub_txt="", sym="", sym_col="#111827"):
    """Clean 3D pastel cylinder icon (matching EssenceBench Step 3 database & grouping cylinders!)."""
    rx = w / 2
    ry = 5.2
    y0 = cy - h / 2
    y1 = cy + h / 2
    parts = [
        f'<path d="M{cx-rx},{y0} L{cx-rx},{y1} A{rx},{ry} 0 0,0 {cx+rx},{y1} L{cx+rx},{y0} Z" fill="{body_col}" stroke="{str_col}" stroke-width="1.25"/>',
        f'<ellipse cx="{cx}" cy="{y0}" rx="{rx}" ry="{ry}" fill="{top_col}" stroke="{str_col}" stroke-width="1.25"/>',
        f'<path d="M{cx-rx},{y0 + h*0.36:.1f} A{rx},{ry*0.75:.1f} 0 0,0 {cx+rx},{y0 + h*0.36:.1f}" fill="none" stroke="#FFFFFF" stroke-width="1.1" opacity="0.8"/>',
        f'<path d="M{cx-rx},{y0 + h*0.68:.1f} A{rx},{ry*0.75:.1f} 0 0,0 {cx+rx},{y0 + h*0.68:.1f}" fill="none" stroke="#FFFFFF" stroke-width="1.1" opacity="0.8"/>',
    ]
    if sym:
        parts.append(f'<text x="{cx}" y="{cy + 6}" text-anchor="middle" font-family="{FONT_MAIN}" font-size="15" font-weight="700" fill="{sym_col}">{sym}</text>')
    if label:
        parts.append(f'<text x="{cx}" y="{y1 + 17}" text-anchor="middle" class="lbl-xs-bold">{label}</text>')
    if sub_txt:
        parts.append(f'<text x="{cx}" y="{y1 + 30}" text-anchor="middle" class="micro-muted">{sub_txt}</text>')
    return "".join(parts)


def repeat_cycle_icon(cx, cy):
    """Crisp, symmetric green + orange dual circular-arc repeat arrows straddling the right dashed border."""
    # Exact circular arcs of radius R=14.5 with generous arrowheads, fully inside [-23..+23, -23..+23]
    return f'''<g transform="translate({cx},{cy})">
      <circle cx="0" cy="0" r="23.5" fill="#FFFFFF"/>
      <!-- Upper-right to lower-right clockwise orange arc -->
      <path d="M 3.2,-14.6 A 15,15 0 0,1 13.4,6.8" fill="none" stroke="#EA580C" stroke-width="4.8" stroke-linecap="round"/>
      <polygon points="8.0,15.4 19.8,8.4 9.2,2.2" fill="#EA580C"/>
      <!-- Lower-left to upper-left clockwise green arc -->
      <path d="M -3.2,14.6 A 15,15 0 0,1 -13.4,-6.8" fill="none" stroke="#059669" stroke-width="4.8" stroke-linecap="round"/>
      <polygon points="-8.0,-15.4 -19.8,-8.4 -9.2,-2.2" fill="#059669"/>
    </g>'''


def score_dot(cx, cy, state, r=7.8, extra_txt=None):
    """EssenceBench sage-green check / coral-peach cross circular cell tokens."""
    if state == "pass":
        return (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#9FD3A0"/>'
            f'<path d="M{cx-3.2},{cy+0.3} L{cx-0.8},{cy+2.8} L{cx+3.6},{cy-2.6}" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>'
        )
    elif state == "fail":
        if extra_txt:
            return (
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#F2B495"/>'
                f'<text x="{cx}" y="{cy+3.5}" text-anchor="middle" font-family="{FONT_MAIN}" font-size="10.4" font-weight="700" fill="#7C2D12">{extra_txt}</text>'
            )
        return (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#F2B495"/>'
            f'<path d="M{cx-2.7},{cy-2.7} L{cx+2.7},{cy+2.7} M{cx+2.7},{cy-2.7} L{cx-2.7},{cy+2.7}" fill="none" stroke="#FFFFFF" stroke-width="1.7" stroke-linecap="round"/>'
        )
    elif state == "fail_eq":
        return (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FCD34D" stroke="#D97706" stroke-width="1.2"/>'
            f'<text x="{cx}" y="{cy+3.5}" text-anchor="middle" font-family="{FONT_MAIN}" font-size="10.4" font-weight="700" fill="#78350F">{extra_txt or "B"}</text>'
        )
    elif state == "fail_diff":
        return (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#FCA5A5" stroke="#DC2626" stroke-width="1.2"/>'
            f'<text x="{cx}" y="{cy+3.5}" text-anchor="middle" font-family="{FONT_MAIN}" font-size="10.4" font-weight="700" fill="#7F1D1D">{extra_txt or "C"}</text>'
        )
    elif state == "withdrawn":
        return (
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#E5E7EB"/>'
            f'<line x1="{cx-3.5}" y1="{cy}" x2="{cx+3.5}" y2="{cy}" stroke="#6B7280" stroke-width="1.8" stroke-linecap="round"/>'
        )
    return f'<text x="{cx}" y="{cy+3}" text-anchor="middle" class="lbl-xs">&#x22EF;</text>'


def draw_score_matrix(x0, y0, col_headers, grid, models=("violet_star", "blue_loop", "dots", "dark_knot"),
                      cw=26, ch=22, highlight_col=None, highlight_color="#F59E0B", show_models_lbl=True):
    """EssenceBench-style crisp white-grid matrix with model icons on left & circle tokens inside."""
    parts = []
    ncols = len(col_headers)
    nrows = len(grid)
    gw = ncols * cw
    gh = nrows * ch

    if show_models_lbl:
        parts.append(
            f'<text x="{x0 - 29}" y="{y0 + gh/2 + 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {x0-29} {y0+gh/2+2:.1f})" class="lbl-sm-bold">Models</text>'
        )

    for ci, chdr in enumerate(col_headers):
        cx = x0 + ci * cw + cw / 2
        if chdr == "...":
            parts.append(f'<text x="{cx:.1f}" y="{y0 - 6}" text-anchor="middle" class="lbl-xs">&#x22EF;</text>')
        else:
            parts.append(f'<text x="{cx:.1f}" y="{y0 - 6}" text-anchor="middle" class="lbl-xs-bold">{chdr}</text>')

    parts.append(f'<rect x="{x0}" y="{y0}" width="{gw}" height="{gh}" rx="2" fill="#FFFFFF" stroke="#9CA3AF" stroke-width="1.0"/>')
    for ci in range(1, ncols):
        lx = x0 + ci * cw
        parts.append(f'<line x1="{lx}" y1="{y0}" x2="{lx}" y2="{y0+gh}" stroke="#D1D5DB" stroke-width="0.9"/>')
    for ri in range(1, nrows):
        ly = y0 + ri * ch
        parts.append(f'<line x1="{x0}" y1="{ly}" x2="{x0+gw}" y2="{ly}" stroke="#D1D5DB" stroke-width="0.9"/>')

    for ri, m in enumerate(models):
        ry = y0 + ri * ch + ch / 2
        if m == "dots":
            parts.append(f'<text x="{x0 - 12}" y="{ry + 3:.1f}" text-anchor="middle" class="lbl-xs-bold">&#x22EE;</text>')
        else:
            parts.append(llm_icon(m, x0 - 12, ry, s=0.82))

    for ri, row in enumerate(grid):
        ry = y0 + ri * ch + ch / 2
        for ci, cell in enumerate(row):
            cx = x0 + ci * cw + cw / 2
            if isinstance(cell, tuple):
                parts.append(score_dot(cx, ry, cell[0], r=7.6, extra_txt=cell[1]))
            else:
                parts.append(score_dot(cx, ry, cell, r=7.6))

    if highlight_col is not None:
        hx = x0 + highlight_col * cw
        parts.append(
            f'<rect x="{hx+0.5}" y="{y0-1}" width="{cw-1}" height="{gh+2}" rx="4" '
            f'fill="{highlight_color}" fill-opacity="0.10" stroke="{highlight_color}" stroke-width="1.7" stroke-dasharray="4,2.5"/>'
        )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Main SVG Assembly
# ---------------------------------------------------------------------------

def build_svg() -> str:
    W, H = 1086, 624
    parts = []

    fx, fy, fw, fh = 12, 9, 1040, 606
    y_div1 = 209
    y_div2 = 417

    parts.append(
        f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="34" '
        f'fill="#FFFFFF" stroke="#1E3A5F" stroke-width="2.4" stroke-dasharray="10,7"/>'
    )
    parts.append(f'<line x1="{fx+1}" y1="{y_div1}" x2="{fx+fw-1}" y2="{y_div1}" stroke="#334155" stroke-width="1.8" stroke-dasharray="8,6"/>')
    parts.append(f'<line x1="{fx+1}" y1="{y_div2}" x2="{fx+fw-1}" y2="{y_div2}" stroke="#334155" stroke-width="1.8" stroke-dasharray="8,6"/>')

    # =========================================================================
    # LANE 1: STEP 1 — ARCHIVE ENCODING (y = 8..208)
    # =========================================================================
    parts.append(step_circle(34, 34, "1"))
    parts.append('<text x="54" y="33" class="step-hdr">Step 1: Archive</text>')
    parts.append('<text x="54" y="52" class="step-hdr">Encoding</text>')

    # Left: Custodian Benchmark Badge with private padlock
    parts.append(custodian_icon(78, 114))
    parts.append('<text x="78" y="159" text-anchor="middle" class="lbl-sm-bold">Frozen Benchmark</text>')
    parts.append('<text x="78" y="174" text-anchor="middle" class="lbl-xs-red">(Raw texts private)</text>')
    parts.append('<text x="78" y="189" text-anchor="middle" class="micro-muted">Scores c + parsed a</text>')

    # Arrow: Custodian -> Frozen Matrix
    parts.append(gray_block_arrow_right(124, 114, length=36, shaft_h=12, head_w=13, head_h=24))
    parts.append('<text x="140" y="99" text-anchor="middle" class="lbl-xs-bold">Extract</text>')

    # Frozen M x n Matrix (completely clear of Step 1 title!)
    parts.append(f'<text x="272" y="34" text-anchor="middle" class="lbl-sm-navy">Frozen Matrix ({m_it("M")}&#xD7;{m_it("n")})</text>')
    grid1 = [
        ["pass", ("fail_eq", "B"), "dots", "pass"],
        [("fail", None), ("fail_eq", "B"), "dots", ("fail_eq", "D")],
        ["dots", ("fail_diff", "C"), "dots", ("fail_eq", "D")],
        ["pass", "pass", "dots", ("fail_eq", "D")],
    ]
    parts.append(draw_score_matrix(
        x0=216, y0=60,
        col_headers=[f'i{sub("1")}', f'i{sub("2")}', "...", f'i{sub("n")}'],
        grid=grid1,
        cw=28, ch=25, highlight_col=1, highlight_color="#D97706"
    ))
    parts.append(f'<text x="266" y="178" text-anchor="middle" class="lbl-xs-amber">Wrong block i{sub("2")}:</text>')
    parts.append('<text x="266" y="193" text-anchor="middle" class="lbl-xs-amber-bold">A=B ("B") &#x2260; C ("C")</text>')

    # Split Curved Gray Arrows (EssenceBench Step 1 dual branches!)
    parts.append(curved_gray_arrow("M334,94 Q358,72 384,66", "391,65 378,58 380,73"))
    parts.append(curved_gray_arrow("M334,126 Q358,148 384,154", "391,155 380,147 378,162"))
    parts.append('<text x="362" y="52" text-anchor="middle" class="lbl-xs-green">1-bit flag</text>')
    parts.append('<text x="364" y="175" text-anchor="middle" class="lbl-xs-purp">Full packet</text>')

    # Center: Two Nested Tier Coding Cards (x = 398..614, w = 216 -> generous space on right!)
    # Upper box: One-flag (0.30-0.50 b/item)
    parts.append('<rect x="398" y="24" width="218" height="74" rx="11" fill="#F0FDF4" stroke="#6EE7B7" stroke-width="1.3" stroke-dasharray="5,3"/>')
    parts.append('<text x="408" y="42" class="lbl-sm-green">One-flag Tier</text>')
    parts.append('<rect x="530" y="29" width="79" height="17" rx="8.5" fill="#D1FAE5"/>')
    parts.append('<text x="569.5" y="41" text-anchor="middle" class="micro-green-bold">0.30&#x2013;0.50 b/i</text>')
    # Mini visual inside One-flag (native SVG subscripts!)
    parts.append(f'<text x="408" y="66" class="lbl-xs">i{sub("2")}:</text>')
    parts.append('<rect x="424" y="54" width="17" height="16" rx="4" fill="#FFFFFF" stroke="#9CA3AF"/>')
    parts.append('<text x="432.5" y="66" text-anchor="middle" class="lbl-xs-muted">0</text>')
    parts.append('<text x="445" y="66" class="micro-muted">mixed</text>')
    parts.append(f'<text x="486" y="66" class="lbl-xs">i{sub("n")}:</text>')
    parts.append('<rect x="503" y="54" width="17" height="16" rx="4" fill="#059669"/>')
    parts.append('<text x="511.5" y="66" text-anchor="middle" class="micro-white-bold">1</text>')
    parts.append('<rect x="524" y="54" width="84" height="16" rx="8" fill="#FFFFFF" stroke="#10B981" stroke-width="1.2"/>')
    parts.append('<text x="566" y="66" text-anchor="middle" class="micro-green-bold">unanimous (=)</text>')
    parts.append('<text x="507" y="89" text-anchor="middle" class="micro-green">Prop. 1&#x2013;2: zero-FP 1-bit normal form</text>')

    # Lower box: Full equality (311-1,564 B lossless packet)
    parts.append('<rect x="398" y="108" width="218" height="86" rx="11" fill="#F5F3FF" stroke="#A78BFA" stroke-width="1.3" stroke-dasharray="5,3"/>')
    parts.append('<text x="408" y="126" class="lbl-sm-purp">Full Equality</text>')
    parts.append('<rect x="534" y="113" width="75" height="17" rx="8.5" fill="#EDE9FE"/>')
    parts.append('<text x="571.5" y="125" text-anchor="middle" class="micro-purp-bold">311&#x2013;1,564 B</text>')
    # Mini visual inside Full equality (native SVG subscripts!)
    parts.append(f'<text x="408" y="150" class="lbl-xs">i{sub("2")}:</text>')
    parts.append('<rect x="424" y="138" width="46" height="17" rx="8.5" fill="#FEF3C7" stroke="#D97706" stroke-width="1.2"/>')
    parts.append('<text x="447" y="150" text-anchor="middle" class="micro-amber-bold">A = B</text>')
    parts.append('<rect x="474" y="138" width="22" height="17" rx="8.5" fill="#FEE2E2" stroke="#DC2626" stroke-width="1.2"/>')
    parts.append('<text x="485" y="150" text-anchor="middle" class="micro-red-bold">C</text>')
    parts.append(f'<text x="505" y="150" class="lbl-xs">i{sub("n")}:</text>')
    parts.append('<rect x="522" y="138" width="86" height="17" rx="8.5" fill="#D1FAE5" stroke="#10B981" stroke-width="1.2"/>')
    parts.append('<text x="565" y="150" text-anchor="middle" class="micro-green-bold">A = B = C</text>')
    parts.append('<text x="507" y="172" text-anchor="middle" class="micro-purp">Lossless anonymous partition</text>')
    parts.append(f'<text x="507" y="187" text-anchor="middle" class="math-xs-purp">{m_it("C")}{sub("i","8")}{sup("eq","8")} &#x2286; {m_it("C")}{sub("i","8")}{sup("flag","8")} &#x2286; {m_it("C")}{sub("i","8")}{sup("bits","8")}</text>')

    # Converging Gray Arrows (x = 622..688 — completely clear of right box!)
    parts.append(curved_gray_arrow("M622,68 Q656,78 676,101", "682,107 679,94 668,101"))
    parts.append(curved_gray_arrow("M622,148 Q656,138 676,117", "682,111 668,117 679,124"))
    parts.append('<text x="654" y="45" text-anchor="middle" class="micro-bold">Shared</text>')
    parts.append('<text x="654" y="58" text-anchor="middle" class="micro-bold">Grader</text>')
    parts.append('<text x="654" y="170" text-anchor="middle" class="micro-muted">Admissible</text>')
    parts.append(f'<text x="654" y="183" text-anchor="middle" class="micro-muted">sets {m_it("C")}{sub("i","8")}</text>')

    # Right Output of Lane 1: Per-Item Bounds Contraction Card (x=692..1034, w=342)
    parts.append('<rect x="692" y="24" width="342" height="170" rx="14" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.3"/>')
    parts.append(shield_badge_icon(732, 41, s=0.95))
    parts.append('<text x="872" y="46" text-anchor="middle" class="lbl-sm-navy">Public Per-Item Integer Bounds</text>')
    parts.append('<rect x="708" y="55" width="310" height="27" rx="7" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    parts.append(
        f'<text x="863" y="73" text-anchor="middle" class="math-sm">'
        f'{m_it("z")}{sub("ip","9")} = {m_it("r")}{sub("i","9")}(1000&#x2009;{m_it("d")}{sub("ip","9")} &#x2212; 10),&#xA0;&#xA0;'
        f'{m_it("d")}{sub("ip","9")} &#x2208; {{&#x2212;1, 0, +1}}</text>'
    )

    l1_ax0, l1_ax1 = 808, 1016
    l1_mid = (l1_ax0 + l1_ax1) / 2
    parts.append(f'<line x1="{l1_mid}" y1="90" x2="{l1_mid}" y2="158" stroke="#64748B" stroke-width="1.2" stroke-dasharray="3,2"/>')
    parts.append(f'<text x="706" y="110" class="lbl-xs-green">Equal (a{sub("A","8")}=a{sub("B","8")})</text>')
    parts.append(f'<line x1="{l1_ax0}" y1="106" x2="{l1_ax1}" y2="106" stroke="#E2E8F0" stroke-width="1.6"/>')
    parts.append(f'<rect x="{l1_mid-6}" y="99" width="7" height="14" rx="3" fill="#10B981" stroke="#047857" stroke-width="1.2"/>')
    parts.append(f'<rect x="{l1_mid+8}" y="96" width="92" height="20" rx="10" fill="#D1FAE5" stroke="#34D399" stroke-width="1"/>')
    parts.append(f'<text x="{l1_mid+54}" y="110" text-anchor="middle" class="micro-green-bold">[&#x2212;10, 0] (200&#xD7;)</text>')

    parts.append('<text x="706" y="143" class="lbl-xs-red">Diff / unknown</text>')
    parts.append(f'<rect x="{l1_ax0}" y="132" width="{l1_ax1-l1_ax0}" height="15" rx="6" fill="#FEE2E2" stroke="#EF4444" stroke-width="1.4"/>')
    parts.append(f'<circle cx="{l1_ax0}" cy="139.5" r="3.2" fill="#DC2626"/>')
    parts.append(f'<circle cx="{l1_ax1}" cy="139.5" r="3.2" fill="#DC2626"/>')
    parts.append(f'<text x="{l1_ax0+6}" y="143.5" class="micro-red-bold">&#x2212;1010</text>')
    parts.append(f'<text x="{l1_ax1-6}" y="143.5" text-anchor="end" class="micro-red-bold">+990</text>')
    parts.append(f'<text x="{l1_mid}" y="170" text-anchor="middle" class="micro-muted">0 (strict &gt;1 pp margin)</text>')
    parts.append('<text x="863" y="186" text-anchor="middle" class="micro-navy-bold">Scores: 0 b &#xB7; One-flag: 0.3&#x2013;0.5 b &#xB7; Full: lossless</text>')

    # =========================================================================
    # LANE 2: STEP 2 — SHARED-BUDGET PLANNING (y = 208..416)
    # =========================================================================
    parts.append(step_circle(34, 236, "2"))
    parts.append('<text x="54" y="235" class="step-hdr">Step 2: Shared</text>')
    parts.append('<text x="54" y="254" class="step-hdr">Planning</text>')

    # Left: Active Eligible Pairs Stack (zero underscore, clean SVG subscripts!)
    px_s, py_s = 46, 276
    pair_rows = [
        (f'p{sub("1","8")}', [(0, "#DBEAFE"), (1, "#BFDBFE"), (2, "#FFFFFF"), (3, "#93C5FD")]),
        (f'p{sub("2","8")}', [(0, "#FEF3C7"), (1, "#FFFFFF"), (2, "#FDE68A"), (3, "#FFFFFF")]),
        ("...", None),
        (f'p{sub("k","8")}', [(0, "#EDE9FE"), (1, "#C4B5FD"), (2, "#FFFFFF"), (3, "#DDD6FE")]),
    ]
    for idx, (plbl, cells) in enumerate(pair_rows):
        yy = py_s + idx * 23
        if cells is None:
            parts.append(f'<text x="{px_s + 54}" y="{yy + 11}" text-anchor="middle" class="lbl-xs-muted">&#x22EF;</text>')
            continue
        parts.append(f'<text x="{px_s + 14}" y="{yy + 13}" text-anchor="end" class="lbl-xs-bold">{plbl}</text>')
        is_hl = (idx == 3)
        for ci, fc in cells:
            parts.append(f'<rect x="{px_s + 22 + ci*20}" y="{yy}" width="18" height="15" rx="2.5" fill="{fc}" stroke="#94A3B8" stroke-width="0.9"/>')
        if is_hl:
            parts.append(f'<rect x="{px_s + 19}" y="{yy - 2.5}" width="84" height="20" rx="4" fill="none" stroke="#6366F1" stroke-width="1.5" stroke-dasharray="4,2"/>')
    parts.append('<text x="96" y="383" text-anchor="middle" class="lbl-xs-bold">Active Pairs <tspan font-family="Georgia, serif" font-style="italic">&#x1D49C;</tspan></text>')
    parts.append('<text x="96" y="398" text-anchor="middle" class="micro-muted">(Undecided L &#x2264; 0 &lt; U)</text>')

    # Arrow -> Dashed Inner Computation Frame
    parts.append(gray_block_arrow_right(158, 318, length=32, shaft_h=12, head_w=12, head_h=22))

    # CENTER DASHED COMPUTATION FRAME (pack_width clearly in header — zero collision with Step 2!)
    parts.append('<text x="444" y="232" text-anchor="middle" class="lbl-sm-bold">Empirical-Bayes Scoring &amp; Pair Projection (<tspan font-family="Menlo, monospace" font-size="12.5" fill="#4C1D95">pack_width</tspan>)</text>')
    parts.append('<rect x="196" y="240" width="496" height="164" rx="16" fill="#FFFFFF" stroke="#9CA3AF" stroke-width="1.5" stroke-dasharray="6,4"/>')

    # Inside dashed box: Left mini subset matrix
    grid2 = [
        ["pass", ("fail_eq", "B")],
        [("fail", None), ("fail_eq", "B")],
        ["dots", "dots"],
        ["pass", "pass"],
    ]
    parts.append(draw_score_matrix(
        x0=240, y0=266,
        col_headers=["S", "R"],
        grid=grid2,
        cw=25, ch=22, highlight_col=0, highlight_color="#F59E0B", show_models_lbl=False
    ))
    parts.append('<text x="265" y="372" text-anchor="middle" class="lbl-xs-bold">Paid S +</text>')
    parts.append('<text x="265" y="386" text-anchor="middle" class="lbl-xs">Public Tiers</text>')

    # Warm orange EB rate arrows
    for idx, ay_r in enumerate([277, 299, 343]):
        parts.append(f'<line x1="294" y1="{ay_r}" x2="326" y2="{ay_r}" stroke="#F59E0B" stroke-width="1.8"/>')
        parts.append(f'<polygon points="331,{ay_r} 323,{ay_r-3.8} 323,{ay_r+3.8}" fill="#F59E0B"/>')
        if idx == 0:
            parts.append(f'<text x="311" y="{ay_r - 5}" text-anchor="middle" class="micro-amber-bold">EB</text>')

    # Dashed vertical capsule: Posterior Rates (with crisp vector circumflex hats!)
    parts.append('<text x="362" y="258" text-anchor="middle" class="lbl-xs-bold">Posterior Rates</text>')
    parts.append('<rect x="335" y="266" width="54" height="88" rx="9" fill="#F9FAFB" stroke="#9CA3AF" stroke-width="1.1" stroke-dasharray="4,2"/>')
    parts.append(hat_mark(345, 271.5, "#1F2937"))
    parts.append(f'<text x="362" y="284" text-anchor="middle" class="lbl-xs-bold">p{sub("iA","8")}=.72</text>')
    parts.append(hat_mark(345, 291.5, "#1F2937"))
    parts.append(f'<text x="362" y="304" text-anchor="middle" class="lbl-xs-bold">p{sub("iB","8")}=.64</text>')
    parts.append('<text x="362" y="322" text-anchor="middle" class="lbl-xs-muted">&#x22EE;</text>')
    parts.append(hat_mark(348.5, 331.5, "#047857"))
    parts.append('<text x="362" y="344" text-anchor="middle" class="lbl-xs-green">&#x3C1;=.97</text>')
    parts.append('<text x="362" y="372" text-anchor="middle" class="lbl-xs">Stratum +</text>')
    parts.append('<text x="362" y="386" text-anchor="middle" class="lbl-xs">group mass</text>')

    # Neural/Estimator Node Icon
    parts.append(neural_predictor_icon(434, 310, label="EB Projector"))

    # Dashed vertical capsule: Pair Propensity & Deficit
    parts.append('<text x="512" y="258" text-anchor="middle" class="lbl-xs-bold">Pair Scores</text>')
    parts.append('<rect x="479" y="266" width="66" height="88" rx="9" fill="#F9FAFB" stroke="#9CA3AF" stroke-width="1.1" stroke-dasharray="4,2"/>')
    parts.append(f'<text x="512" y="284" text-anchor="middle" class="lbl-xs-purp">&#x3C0;{sub("1","8")} = .84</text>')
    parts.append(f'<text x="512" y="304" text-anchor="middle" class="lbl-xs-blue">&#x3C0;{sub("2","8")} = .61</text>')
    parts.append('<text x="512" y="322" text-anchor="middle" class="lbl-xs-muted">&#x22EE;</text>')
    parts.append(f'<text x="512" y="344" text-anchor="middle" class="lbl-xs-muted">&#x3C0;{sub("48","8")} = .12</text>')
    parts.append(f'<text x="512" y="372" text-anchor="middle" class="lbl-xs">Propensity &#x3C0;{sub("p","8")}</text>')
    parts.append(f'<text x="512" y="386" text-anchor="middle" class="lbl-xs">&amp; deficit &#x394;{sub("p","8")}</text>')

    # Priority formula + Mini Bar Chart for Top-48 Active Pairs
    parts.append('<text x="618" y="266" text-anchor="middle" class="lbl-xs-navy">Priority Weight</text>')
    parts.append('<rect x="554" y="274" width="128" height="28" rx="6" fill="#F5F3FF" stroke="#C4B5FD" stroke-width="1"/>')
    parts.append(f'<text x="618" y="292" text-anchor="middle" class="math-xs-purp">{m_it("w")}{sub("p","8")} = (.015+&#x3C0;{sub("p","8")})/(1+&#x394;{sub("p","8")}){sup("1.6","8")}</text>')

    bx_m, by_m = 568, 352
    parts.append(f'<line x1="{bx_m}" y1="{by_m}" x2="{bx_m+102}" y2="{by_m}" stroke="#374151" stroke-width="1.2"/>')
    parts.append(f'<line x1="{bx_m}" y1="{by_m}" x2="{bx_m}" y2="{by_m-40}" stroke="#374151" stroke-width="1.2"/>')
    for bi, (bh, bc) in enumerate([(34, "#7C3AED"), (28, "#8B5CF6"), (23, "#A78BFA"), (17, "#C4B5FD"), (10, "#CBD5E1"), (6, "#E2E8F0")]):
        parts.append(f'<rect x="{bx_m + 6 + bi*15}" y="{by_m - bh}" width="11" height="{bh}" rx="2" fill="{bc}"/>')
    parts.append('<line x1="628" y1="312" x2="628" y2="354" stroke="#DC2626" stroke-width="1.2" stroke-dasharray="3,2"/>')
    parts.append('<text x="618" y="370" text-anchor="middle" class="lbl-xs-purp">Top-48 Active Pairs</text>')
    parts.append('<text x="618" y="385" text-anchor="middle" class="micro-muted">enter greedy packing</text>')

    # RIGHT SIDE OF LANE 2: Stacked White Boxes + 5% Batch Purchase
    parts.append('<rect x="706" y="234" width="128" height="28" rx="6" fill="#FFFFFF" stroke="#64748B" stroke-width="1.2"/>')
    parts.append('<text x="770" y="253" text-anchor="middle" class="lbl-xs-bold">Buy 5% Batch (b)</text>')
    parts.append(gray_block_arrow_up(770, 284, length=18))

    parts.append('<rect x="706" y="286" width="128" height="28" rx="6" fill="#FFFFFF" stroke="#64748B" stroke-width="1.2"/>')
    parts.append('<text x="770" y="305" text-anchor="middle" class="lbl-xs-bold">Shared Bonus (+3)</text>')
    parts.append(gray_block_arrow_up(770, 336, length=18))

    parts.append('<rect x="706" y="338" width="128" height="32" rx="6" fill="#FFFFFF" stroke="#64748B" stroke-width="1.2"/>')
    parts.append('<text x="770" y="352" text-anchor="middle" class="lbl-xs-bold">Whole-Cert. Pack</text>')
    parts.append('<text x="770" y="365" text-anchor="middle" class="micro-muted">within budget k&#x2212;|S|</text>')

    parts.append(curved_gray_arrow("M694,382 Q736,398 764,378", "770,373 756,375 764,387"))
    parts.append(curved_gray_arrow("M836,248 Q872,248 896,268", "903,275 897,260 886,270"))
    parts.append('<text x="876" y="238" text-anchor="middle" class="lbl-xs-green">Purchase</text>')

    # Rightmost Mini Matrix in Lane 2: 1 Paid Item Column -> Reveals All M Systems!
    rmx, rmy = 886, 282
    rcw, rch = 22, 16
    for rr in range(4):
        for cc in range(5):
            if cc == 1:
                fc, sc = "#FEF08A", "#D97706"
            elif cc == 3:
                fc, sc = "#DBEAFE", "#3B82F6"
            else:
                fc, sc = "#F8FAFC", "#CBD5E1"
            parts.append(f'<rect x="{rmx + cc*(rcw+2)}" y="{rmy + rr*(rch+2)}" width="{rcw}" height="{rch}" rx="3" fill="{fc}" stroke="{sc}" stroke-width="1"/>')
    parts.append(f'<rect x="{rmx + 1*(rcw+2) - 2}" y="{rmy - 2}" width="{rcw + 4}" height="{4*(rch+2) + 2}" rx="4" fill="none" stroke="#D97706" stroke-width="1.8"/>')
    parts.append('<text x="945" y="370" text-anchor="middle" class="lbl-xs-amber-bold">1 Paid Row &#x2192; All M Systems</text>')
    parts.append(f'<text x="945" y="384" text-anchor="middle" class="micro-muted">Reveals (r{sub("i","8")}, y{sub("i1","8")},&#x2026;,y{sub("iM","8")})</text>')
    parts.append('<text x="1020" y="402" text-anchor="end" class="lbl-xs-bold">Repeat 5%</text>')

    # SIGNATURE ESSENCEBENCH DUAL-COLOR CURVED REPEAT ICON ON RIGHT DASHED BORDER (fully unclipped!)
    parts.append(repeat_cycle_icon(fx + fw, y_div2))

    # =========================================================================
    # LANE 3: STEP 3 — EXACT VERIFICATION (y = 416..614)
    # =========================================================================
    parts.append(step_circle(34, 444, "3"))
    parts.append('<text x="54" y="443" class="step-hdr">Step 3: Exact</text>')
    parts.append('<text x="54" y="462" class="step-hdr">Verification</text>')

    # Left: Observed Paid Rows S
    parts.append('<rect x="34" y="482" width="114" height="74" rx="10" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.2"/>')
    obs_cols = [
        ("r=1", ["pass", "fail", "pass"]),
        ("r=0", ["withdrawn", "withdrawn", "withdrawn"]),
        ("r=1", ["pass", "pass", "fail"]),
    ]
    for ci, (rlbl, states) in enumerate(obs_cols):
        cx = 56 + ci * 34
        rcls = "micro-green-bold" if rlbl == "r=1" else "micro-muted-bold"
        parts.append(f'<text x="{cx}" y="496" text-anchor="middle" class="{rcls}">{rlbl}</text>')
        for ri, st in enumerate(states):
            parts.append(score_dot(cx, 510 + ri * 17, st, r=6.3))
    parts.append(f'<text x="91" y="574" text-anchor="middle" class="lbl-xs-bold">Paid Rows {m_it("S")}</text>')
    parts.append('<text x="91" y="589" text-anchor="middle" class="micro-muted">Zero planner leakage</text>')

    # Arrow -> Dashed Exact Verifier Core
    parts.append(gray_block_arrow_right(156, 519, length=32, shaft_h=12, head_w=12, head_h=22))

    # CENTER DASHED VERIFIER CORE (completely clear of Step 3 header!)
    parts.append('<text x="372" y="440" text-anchor="middle" class="lbl-sm-bold">Decoupled Integer Bounds Update (Eqs. 2&#x2013;3)</text>')
    parts.append('<rect x="194" y="448" width="356" height="150" rx="16" fill="#FFFFFF" stroke="#9CA3AF" stroke-width="1.5" stroke-dasharray="6,4"/>')

    # Equation card
    parts.append('<rect x="206" y="460" width="168" height="62" rx="9" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.1"/>')
    parts.append(f'<text x="290" y="478" text-anchor="middle" class="math-xs-green">{m_it("L")}{sub("p","8")}({m_it("S")}) = &#x2211;{m_it("&#x2113;")}{sub("ip","8")} + &#x2211;{sub("S","8")}({m_it("z")}{sub("ip","8")}&#x2212;{m_it("&#x2113;")}{sub("ip","8")})</text>')
    parts.append(f'<text x="290" y="499" text-anchor="middle" class="math-xs-red">{m_it("U")}{sub("p","8")}({m_it("S")}) = &#x2211;{m_it("u")}{sub("ip","8")} &#x2212; &#x2211;{sub("S","8")}({m_it("u")}{sub("ip","8")}&#x2212;{m_it("z")}{sub("ip","8")})</text>')
    parts.append('<text x="290" y="516" text-anchor="middle" class="micro-muted-bold">Exact integer arithmetic</text>')

    # Soundness check card
    parts.append('<rect x="206" y="532" width="168" height="52" rx="9" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.1"/>')
    parts.append('<text x="290" y="551" text-anchor="middle" class="lbl-xs-blue">Sound &amp; Tight Bounds</text>')
    parts.append('<text x="290" y="566" text-anchor="middle" class="micro-navy">Valid under any adaptive S</text>')
    parts.append('<text x="290" y="579" text-anchor="middle" class="micro-navy-bold">0 violations / 306k prefixes</text>')

    # Right inside verifier box: 3 Interval-vs-Zero Tracks
    ix0, ix1, iz = 392, 536, 460
    parts.append(f'<line x1="{iz}" y1="466" x2="{iz}" y2="578" stroke="#111827" stroke-width="1.6" stroke-dasharray="3.5,2.5"/>')
    parts.append(f'<text x="{iz}" y="592" text-anchor="middle" class="micro-bold">0 (&gt;1 pp)</text>')

    parts.append(f'<line x1="{ix0}" y1="484" x2="{ix1}" y2="484" stroke="#E5E7EB" stroke-width="1.5"/>')
    parts.append(f'<rect x="{iz+12}" y="476" width="52" height="16" rx="5" fill="#10B981" stroke="#047857" stroke-width="1.2"/>')
    parts.append(f'<text x="{iz+38}" y="488" text-anchor="middle" class="micro-white-bold">L &gt; 0 &#x2713;</text>')

    parts.append(f'<line x1="{ix0}" y1="523" x2="{ix1}" y2="523" stroke="#E5E7EB" stroke-width="1.5"/>')
    parts.append(f'<rect x="{iz-34}" y="515" width="74" height="16" rx="5" fill="#FDE68A" stroke="#D97706" stroke-width="1.2"/>')
    parts.append(f'<text x="{iz+3}" y="527" text-anchor="middle" class="micro-amber-bold">L &#x2264; 0 &lt; U ?</text>')

    parts.append(f'<line x1="{ix0}" y1="562" x2="{ix1}" y2="562" stroke="#E5E7EB" stroke-width="1.5"/>')
    parts.append(f'<rect x="{ix0+4}" y="554" width="54" height="16" rx="5" fill="#FCA5A5" stroke="#DC2626" stroke-width="1.2"/>')
    parts.append(f'<text x="{ix0+31}" y="566" text-anchor="middle" class="micro-red-bold">U &#x2264; 0 &#x2717;</text>')

    # Arrow -> 3 Decision Buckets (EssenceBench 3-Cylinder visual!)
    parts.append(gray_block_arrow_right(556, 519, length=32, shaft_h=12, head_w=12, head_h=22))

    parts.append('<text x="676" y="454" text-anchor="middle" class="lbl-sm-bold">3-Way Exact Decision Gate</text>')
    parts.append(cylinder_icon(614, 518, 34, 46, "#6EE7B7", "#A7F3D0", "#059669", label="Certified", sub_txt="L(S) &gt; 0", sym="&#x2713;", sym_col="#065F46"))
    parts.append(cylinder_icon(676, 518, 34, 46, "#FCD34D", "#FDE68A", "#D97706", label="Abstain", sub_txt="L &#x2264; 0 &lt; U", sym="?", sym_col="#92400E"))
    parts.append(cylinder_icon(738, 518, 34, 46, "#FCA5A5", "#FECACA", "#DC2626", label="Excluded", sub_txt="U(S) &#x2264; 0", sym="&#x2717;", sym_col="#991B1B"))

    # Arrow -> Final Certified Reversals & Results Card
    parts.append(gray_block_arrow_right(768, 519, length=32, shaft_h=12, head_w=12, head_h=22))

    # Right Output of Lane 3: Certified Reversals & Empirical Guarantee Box
    parts.append('<rect x="808" y="434" width="224" height="164" rx="14" fill="#F0FDF4" stroke="#10B981" stroke-width="1.6"/>')
    parts.append(medal_badge_icon(831, 451, s=0.92))
    parts.append('<text x="928" y="454" text-anchor="middle" class="lbl-sm-green">Certified Rank Reversals</text>')

    # Mini Rank-Swap diagram
    parts.append('<rect x="822" y="463" width="196" height="56" rx="9" fill="#FFFFFF" stroke="#A7F3D0" stroke-width="1.1"/>')
    parts.append('<text x="862" y="475" text-anchor="middle" class="micro-muted">Old Key</text>')
    parts.append('<text x="974" y="475" text-anchor="middle" class="micro-green-bold">Certified (&gt;1 pp)</text>')
    parts.append('<circle cx="862" cy="489" r="7.8" fill="#EDE9FE" stroke="#7C3AED" stroke-width="1.4"/>')
    parts.append('<text x="862" y="493" text-anchor="middle" class="micro-purp-bold">B</text>')
    parts.append('<circle cx="862" cy="508" r="7.8" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.4"/>')
    parts.append('<text x="862" y="512" text-anchor="middle" class="micro-blue-bold">A</text>')

    parts.append('<circle cx="974" cy="489" r="7.8" fill="#DBEAFE" stroke="#2563EB" stroke-width="1.8"/>')
    parts.append('<text x="974" y="493" text-anchor="middle" class="micro-blue-bold">A</text>')
    parts.append('<circle cx="974" cy="508" r="7.8" fill="#EDE9FE" stroke="#7C3AED" stroke-width="1.4"/>')
    parts.append('<text x="974" y="512" text-anchor="middle" class="micro-purp-bold">B</text>')

    parts.append('<line x1="874" y1="506" x2="959" y2="491" stroke="#059669" stroke-width="2.2" stroke-linecap="round"/>')
    parts.append('<polygon points="964,490 955,487 957,495" fill="#059669"/>')
    parts.append('<line x1="874" y1="491" x2="960" y2="506" stroke="#9CA3AF" stroke-width="1.4" stroke-dasharray="3,2"/>')

    # Bottom crisp dark-emerald guarantee seal (explicit white/mint CSS classes — high contrast!)
    parts.append('<rect x="822" y="526" width="196" height="33" rx="8" fill="#065F46"/>')
    parts.append('<text x="920" y="541" text-anchor="middle" class="lbl-xs-white">&#x2713; 0 False Decisions</text>')
    parts.append('<text x="920" y="554" text-anchor="middle" class="micro-mint">5.55M conclusive / 8.23M eval.</text>')

    parts.append('<text x="920" y="576" text-anchor="middle" class="lbl-xs-green">50% cost: MMLU 82/94</text>')
    parts.append('<text x="920" y="591" text-anchor="middle" class="lbl-xs-green">Platinum 43/104 (vs. B*=26)</text>')

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" shape-rendering="geometricPrecision" text-rendering="geometricPrecision">
  <defs>
    <linearGradient id="grayArrowH" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#D1D5DB"/>
      <stop offset="100%" stop-color="#94A3B8"/>
    </linearGradient>
    <style>
      .step-num {{ font-family: {FONT_MAIN}; font-size: 17px; font-weight: 700; fill: #FFFFFF; }}
      .step-hdr {{ font-family: {FONT_MAIN}; font-size: 15.4px; font-weight: 700; fill: #0F172A; }}
      .lbl-sm {{ font-family: {FONT_MAIN}; font-size: 13.0px; fill: #1E293B; }}
      .lbl-sm-bold {{ font-family: {FONT_MAIN}; font-size: 13.2px; font-weight: 700; fill: #0F172A; }}
      .lbl-sm-navy {{ font-family: {FONT_MAIN}; font-size: 13.2px; font-weight: 700; fill: #1E3A5F; }}
      .lbl-sm-green {{ font-family: {FONT_MAIN}; font-size: 13.2px; font-weight: 700; fill: #065F46; }}
      .lbl-sm-purp {{ font-family: {FONT_MAIN}; font-size: 13.2px; font-weight: 700; fill: #5B21B6; }}
      .lbl-xs {{ font-family: {FONT_MAIN}; font-size: 11.8px; fill: #1F2937; }}
      .lbl-xs-bold {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #0F172A; }}
      .lbl-xs-white {{ font-family: {FONT_MAIN}; font-size: 12.2px; font-weight: 700; fill: #FFFFFF; }}
      .lbl-xs-muted {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #475569; }}
      .lbl-xs-red {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #B91C1C; }}
      .lbl-xs-green {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #047857; }}
      .lbl-xs-purp {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #5B21B6; }}
      .lbl-xs-blue {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #1D4ED8; }}
      .lbl-xs-navy {{ font-family: {FONT_MAIN}; font-size: 11.8px; font-weight: 700; fill: #1E3A5F; }}
      .lbl-xs-amber {{ font-family: {FONT_MAIN}; font-size: 11.6px; fill: #92400E; }}
      .lbl-xs-amber-bold {{ font-family: {FONT_MAIN}; font-size: 11.6px; font-weight: 700; fill: #78350F; }}
      .micro-bold {{ font-family: {FONT_MAIN}; font-size: 10.9px; font-weight: 700; fill: #0F172A; }}
      .micro-muted {{ font-family: {FONT_MAIN}; font-size: 10.8px; fill: #334155; }}
      .micro-muted-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #334155; }}
      .micro-white-bold {{ font-family: {FONT_MAIN}; font-size: 10.9px; font-weight: 700; fill: #FFFFFF; }}
      .micro-mint {{ font-family: {FONT_MAIN}; font-size: 10.5px; fill: #D1FAE5; }}
      .micro-green {{ font-family: {FONT_MAIN}; font-size: 10.7px; fill: #065F46; }}
      .micro-green-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #065F46; }}
      .micro-purp {{ font-family: {FONT_MAIN}; font-size: 10.7px; fill: #4C1D95; }}
      .micro-purp-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #5B21B6; }}
      .micro-blue-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #1D4ED8; }}
      .micro-amber-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #78350F; }}
      .micro-red-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #991B1B; }}
      .micro-navy {{ font-family: {FONT_MAIN}; font-size: 10.7px; fill: #1E3A8A; }}
      .micro-navy-bold {{ font-family: {FONT_MAIN}; font-size: 10.8px; font-weight: 700; fill: #1E3A5F; }}
      .math-sm {{ font-family: {FONT_MATH}; font-size: 13.6px; fill: #0F172A; }}
      .math-xs-purp {{ font-family: {FONT_MATH}; font-size: 11.8px; fill: #4C1D95; }}
      .math-xs-green {{ font-family: {FONT_MATH}; font-size: 11.7px; fill: #065F46; }}
      .math-xs-red {{ font-family: {FONT_MATH}; font-size: 11.7px; fill: #991B1B; }}
    </style>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  {''.join(parts)}
</svg>
'''
    return svg


def main():
    svg_path = os.path.join(HERE, "fig1_workflow.svg")
    pdf_path = os.path.join(HERE, "fig1_workflow.pdf")
    png_path = os.path.join(HERE, "fig1_workflow.png")

    svg = build_svg()
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", "-o", pdf_path, svg_path], check=True)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "png", "-w", "3600", "-o", png_path, svg_path], check=True)
    print("Rendered ultra-sharp EssenceBench-style Figure 1 (3600px PNG + lossless vector PDF)!")


if __name__ == "__main__":
    main()
