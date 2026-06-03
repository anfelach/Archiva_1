# evaluation_charts/architecture_diagram.py
"""
SynergisticAI System Architecture Diagram — v3
Professional research-paper quality (ACL / JAMIA / Nature Medicine style)
  - Shaded background panels group related components
  - Vertical collector bar eliminates crossing arrows between domains and tools
  - No diagonal crossing arrows anywhere
  - Bold section headers above each panel
Run from project root:
  python evaluation_charts/architecture_diagram.py
"""

import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.patheffects as pe

OUT = Path(__file__).resolve().parent / "SynergisticAI_Architecture.png"
FONT = "DejaVu Sans"

# ── Colours ───────────────────────────────────────────────────────────────────
C = {
    "user":       {"face": "#dce8f5", "edge": "#2a6099", "panel": "#eef4fa"},
    "safety":     {"face": "#fde8e8", "edge": "#b52b2b", "panel": "#fff2f2"},
    "routing":    {"face": "#ece4ff", "edge": "#5b32b8", "panel": "#f5f0ff"},
    "domain":     {"face": "#ddf5e7", "edge": "#196e35", "panel": "#edfff4"},
    "tools":      {"face": "#ddeeff", "edge": "#1055a8", "panel": "#eff7ff"},
    "validation": {"face": "#fff3d0", "edge": "#9a6c00", "panel": "#fffbef"},
    "output":     {"face": "#ddf5e7", "edge": "#196e35", "panel": "#edfff4"},
    "response":   {"face": "#dce8f5", "edge": "#2a6099", "panel": "#eef4fa"},
}

FIG_W, FIG_H = 28, 14


def make_fig():
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("white")
    return fig, ax


# ── Primitives ────────────────────────────────────────────────────────────────

def panel(ax, x, y, w, h, color_key, alpha=0.55, zorder=0):
    """Shaded background panel."""
    col = C[color_key]
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.15",
        facecolor=col["panel"], edgecolor=col["edge"],
        linewidth=1.4, alpha=alpha, zorder=zorder,
        linestyle="--",
    )
    ax.add_patch(rect)


def box(ax, cx, cy, w, h, title, sub="", color_key="routing",
        tsize=11.0, ssize=9.2, zorder=3):
    col = C[color_key]
    rect = FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h,
        boxstyle="round,pad=0.14",
        facecolor=col["face"], edgecolor=col["edge"],
        linewidth=2.2, zorder=zorder,
    )
    ax.add_patch(rect)
    if sub:
        ax.text(cx, cy + h * 0.16, title,
                ha="center", va="center",
                fontsize=tsize, fontweight="bold",
                fontfamily=FONT, color="#111111", zorder=zorder+1)
        ax.text(cx, cy - h * 0.22, sub,
                ha="center", va="center",
                fontsize=ssize, fontfamily=FONT,
                color="#333333", zorder=zorder+1, linespacing=1.55)
    else:
        ax.text(cx, cy, title,
                ha="center", va="center",
                fontsize=tsize, fontweight="bold",
                fontfamily=FONT, color="#111111", zorder=zorder+1)


def panel_header(ax, cx, y, label, color_key, fsize=9.5):
    col = C[color_key]
    ax.text(cx, y, label,
            ha="center", va="center",
            fontsize=fsize, fontweight="bold",
            fontfamily=FONT, color=col["edge"],
            bbox=dict(facecolor=col["panel"], edgecolor=col["edge"],
                      linewidth=1.2, pad=3.5,
                      boxstyle="round,pad=0.25"),
            zorder=6)


def h_arrow(ax, x0, y0, x1, y1, color="#444444", lw=1.8,
            label="", conn="arc3,rad=0.0", label_dy=0.22):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="->,head_width=0.32,head_length=0.22",
            color=color, lw=lw,
            connectionstyle=conn,
        ), zorder=4,
    )
    if label:
        mx = (x0 + x1) / 2
        my = (y0 + y1) / 2
        ax.text(mx, my + label_dy, label,
                ha="center", va="bottom",
                fontsize=9.0, fontfamily=FONT,
                fontweight="bold", color=color,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
                zorder=7)


def v_line(ax, x, y0, y1, color="#444444", lw=1.8, ls="-"):
    ax.plot([x, x], [y0, y1], color=color, lw=lw,
            linestyle=ls, zorder=4, solid_capstyle="round")


def h_line(ax, x0, x1, y, color="#444444", lw=1.8):
    ax.plot([x0, x1], [y, y], color=color, lw=lw,
            zorder=4, solid_capstyle="round")


def arrowhead(ax, x, y, direction="right", color="#444444", size=0.22):
    """Draw a standalone arrowhead at (x,y)."""
    if direction == "right":
        ax.annotate("", xy=(x, y), xytext=(x - 0.01, y),
                    arrowprops=dict(
                        arrowstyle=f"->,head_width={size},head_length={size*0.7}",
                        color=color, lw=0.1), zorder=5)
    elif direction == "down":
        ax.annotate("", xy=(x, y), xytext=(x, y + 0.01),
                    arrowprops=dict(
                        arrowstyle=f"->,head_width={size},head_length={size*0.7}",
                        color=color, lw=0.1), zorder=5)
    elif direction == "up":
        ax.annotate("", xy=(x, y), xytext=(x, y - 0.01),
                    arrowprops=dict(
                        arrowstyle=f"->,head_width={size},head_length={size*0.7}",
                        color=color, lw=0.1), zorder=5)


def draw():
    fig, ax = make_fig()

    # ── Layout constants ──────────────────────────────────────────────────────
    Ymid  = 7.10    # main pipeline y
    Ydia  = 9.50    # Diabetes agent
    Yhtn  = 7.10    # Hypertension agent
    Ychol = 4.70    # Cholesterol agent

    Yrules = 9.00   # Rules Engine
    Yret   = 5.20   # Retrieval Engine

    # X centres
    Xu   = 1.40
    Xg   = 3.65
    Xc   = 6.10
    Xo   = 8.65
    Xd   = 11.50
    Xcol = 13.55   # vertical collector bar x
    Xt   = 15.70
    Xci  = 18.40
    Xs   = 20.80
    Xou  = 23.10
    Xr   = 25.70

    # Box dims
    BH   = 1.55
    BHr  = 3.60    # response box (tall)
    BWu  = 1.75    # user
    BWg  = 2.10    # gatekeeper
    BWc  = 2.10    # coordinator
    BWo  = 2.30    # orchestrator
    BWd  = 2.30    # domain agents
    BWt  = 2.55    # tools
    BWci = 2.10    # citation
    BWs  = 2.10    # safety
    BWou = 2.10    # output
    BWr  = 1.65    # response

    # ── Background panels ─────────────────────────────────────────────────────

    # Gatekeeper panel
    panel(ax, Xg - BWg/2 - 0.25, Ymid - BH/2 - 0.45,
          BWg + 0.50, BH + 0.90, "safety", alpha=0.35)

    # Domain agents panel
    panel(ax, Xd - BWd/2 - 0.35, Ychol - BH/2 - 0.55,
          BWd + 0.70, (Ydia - Ychol) + BH + 1.10, "domain", alpha=0.30)

    # Tools panel
    panel(ax, Xt - BWt/2 - 0.35, Yret - BH/2 - 0.55,
          BWt + 0.70, (Yrules - Yret) + BH + 1.10, "tools", alpha=0.30)

    # Routing panel (Coordinator + Orchestrator)
    panel(ax, Xc - BWc/2 - 0.25, Ymid - BH/2 - 0.45,
          (Xo + BWo/2) - (Xc - BWc/2) + 0.50, BH + 0.90,
          "routing", alpha=0.30)

    # Citation + Safety panel
    panel(ax, Xci - BWci/2 - 0.25, Ymid - BH/2 - 0.45,
          (Xs + BWs/2) - (Xci - BWci/2) + 0.50, BH + 0.90,
          "validation", alpha=0.25)

    # ── Panel headers ─────────────────────────────────────────────────────────
    panel_header(ax, Xg,                   Ymid + BH/2 + 0.78, "Safety Gate",       "safety")
    panel_header(ax, (Xc + Xo) / 2,        Ymid + BH/2 + 0.78, "Routing & Control", "routing")
    panel_header(ax, Xd,                   Ydia + BH/2 + 0.78, "Domain Agents",     "domain")
    panel_header(ax, Xt,                   Yrules + BH/2 + 0.78, "Tools Layer",      "tools")
    panel_header(ax, (Xci + Xs) / 2,       Ymid + BH/2 + 0.78, "Validation",        "validation")

    # ── Component boxes ───────────────────────────────────────────────────────

    # 1. User Query
    box(ax, Xu, Ymid, BWu, BH,
        "User\nQuery",
        "Natural language\nmedical question",
        "user", tsize=11.5)

    # 2. Gatekeeper
    box(ax, Xg, Ymid, BWg, BH,
        "Gatekeeper Agent",
        "Medical relevance\nEmergency detection",
        "safety")

    # 3. Coordinator
    box(ax, Xc, Ymid, BWc, BH,
        "Coordinator Agent",
        "Domain classification\nQuery routing",
        "routing")

    # 4. Orchestrator
    box(ax, Xo, Ymid, BWo, BH,
        "Orchestrator Agent",
        "Pipeline execution\nOpenAI Agents SDK",
        "routing")

    # 5. Domain agents
    box(ax, Xd, Ydia,  BWd, BH,
        "Diabetes Agent",
        "HbA1c · Fasting glucose · OGTT\nADA 2025 thresholds",
        "domain")
    box(ax, Xd, Yhtn,  BWd, BH,
        "Hypertension Agent",
        "Systolic / Diastolic BP\nESH · AHA thresholds",
        "domain")
    box(ax, Xd, Ychol, BWd, BH,
        "Cholesterol Agent",
        "LDL-C extraction\nACC/AHA · ESC/EAS thresholds",
        "domain")

    # 6. Tools
    box(ax, Xt, Yrules, BWt, BH,
        "Rules Engine",
        "Deterministic threshold classification\nNo LLM — pure clinical logic",
        "tools")
    box(ax, Xt, Yret, BWt, BH,
        "Retrieval Engine",
        "FAISS IndexFlatIP · text-embedding-3-large\n26 guideline PDFs · 1000+ synthetic cases",
        "tools")

    # 7. Citation Validator
    box(ax, Xci, Ymid, BWci, BH,
        "Citation Validator",
        "Inline citation extraction\nHallucination detection",
        "validation")

    # 8. Safety Layer
    box(ax, Xs, Ymid, BWs, BH,
        "Safety Layer",
        "Remove diagnostic language\nEmergency pattern detection",
        "safety")

    # 9. Output Agent
    box(ax, Xou, Ymid, BWou, BH,
        "Output Agent",
        "Pydantic JSON schema\nResponse formatting",
        "output")

    # 10. Structured Response
    box(ax, Xr, Ymid, BWr, BHr,
        "Structured\nResponse",
        "· Classification\n· Reasoning\n· Evidence citations\n· Recommendations\n· Follow-up Qs",
        "response", tsize=10.5, ssize=9.0)

    # ── URGENT / REDIRECT branches from Gatekeeper ───────────────────────────
    red  = C["safety"]["edge"]
    grey = "#777777"

    # URGENT — upward
    v_line(ax, Xg, Ymid + BH/2, Ymid + 2.20, red, lw=1.6)
    arrowhead(ax, Xg, Ymid + 2.20, "up", red)
    ax.text(Xg, Ymid + 2.45,
            "⚠  URGENT — Emergency referral",
            ha="center", va="bottom", fontsize=9.2, fontfamily=FONT,
            fontweight="bold", color=red,
            bbox=dict(facecolor="#fff0f0", edgecolor=red,
                      linewidth=1.3, pad=4, boxstyle="round,pad=0.28"))

    # REDIRECT — downward
    v_line(ax, Xg, Ymid - BH/2, Ymid - 2.00, grey, lw=1.6, ls="--")
    arrowhead(ax, Xg, Ymid - 2.00, "down", grey)
    ax.text(Xg, Ymid - 2.22,
            "REDIRECT — Out-of-scope",
            ha="center", va="top", fontsize=9.2, fontfamily=FONT,
            color=grey,
            bbox=dict(facecolor="#f4f4f4", edgecolor=grey,
                      linewidth=1.0, pad=4, boxstyle="round,pad=0.28"))

    # ── Main pipeline arrows ──────────────────────────────────────────────────
    dark = "#333333"
    pur  = C["routing"]["edge"]
    grn  = C["domain"]["edge"]
    blu  = C["tools"]["edge"]
    amb  = C["validation"]["edge"]

    # User → Gatekeeper
    h_arrow(ax, Xu + BWu/2, Ymid, Xg - BWg/2, Ymid, dark)

    # Gatekeeper → Coordinator  (ALLOW)
    h_arrow(ax, Xg + BWg/2, Ymid, Xc - BWc/2, Ymid, red,
            label="ALLOW", label_dy=0.20)

    # Coordinator → Orchestrator
    h_arrow(ax, Xc + BWc/2, Ymid, Xo - BWo/2, Ymid, pur)

    # ── Orchestrator fans out to 3 domain agents via elbow routing ───────────
    # Use a vertical spine at x = Xo + BWo/2 + 0.55
    Xspine_left = Xo + BWo/2 + 0.42
    h_line(ax, Xo + BWo/2, Xspine_left, Ymid, pur)        # stub from orch
    v_line(ax, Xspine_left, Ychol, Ydia, pur)              # vertical spine

    for yd in [Ydia, Yhtn, Ychol]:
        h_line(ax,  Xspine_left, Xd - BWd/2, yd, pur)
        arrowhead(ax, Xd - BWd/2, yd, "right", pur)

    # ── Domain agents → vertical collector bar → tools ───────────────────────
    # Collector bar x
    col_x = Xcol

    # Horizontal stubs: each domain agent → collector
    for yd in [Ydia, Yhtn, Ychol]:
        h_line(ax, Xd + BWd/2, col_x, yd, grn)

    # Vertical collector bar (full height spanning all agents)
    v_line(ax, col_x, Ychol, Ydia, grn, lw=2.2)

    # Two branches from collector → each tool box
    for yt in [Yrules, Yret]:
        h_line(ax, col_x, Xt - BWt/2, yt, grn)
        arrowhead(ax, Xt - BWt/2, yt, "right", grn)

    # ── Tools → Citation Validator via right-side collector ───────────────────
    Xcol_r = Xt + BWt/2 + 0.45
    for yt in [Yrules, Yret]:
        h_line(ax, Xt + BWt/2, Xcol_r, yt, blu)
    v_line(ax, Xcol_r, Yret, Yrules, blu, lw=2.2)

    # Vertical collector → horizontal stub to main Ymid
    v_line(ax, Xcol_r, Ymid, Yrules, blu, lw=2.0)
    h_line(ax, Xcol_r, Xci - BWci/2, Ymid, blu)
    arrowhead(ax, Xci - BWci/2, Ymid, "right", blu)

    # Citation → Safety → Output → Response
    h_arrow(ax, Xci + BWci/2, Ymid, Xs  - BWs/2,  Ymid, dark)
    h_arrow(ax, Xs  + BWs/2,  Ymid, Xou - BWou/2, Ymid, dark)
    h_arrow(ax, Xou + BWou/2, Ymid, Xr  - BWr/2,  Ymid, dark)

    # ── Legend ────────────────────────────────────────────────────────────────
    items = [
        ("User Input / Output",      "user"),
        ("Safety & Emergency",       "safety"),
        ("Routing & Orchestration",  "routing"),
        ("Domain Agents",            "domain"),
        ("Tools Layer",              "tools"),
        ("Validation",               "validation"),
    ]

    lx0 = 1.20
    ly  = 1.05
    gap = 4.30
    bw  = 0.52
    bh  = 0.40

    ax.text(lx0 - 0.10, ly, "Legend:",
            ha="left", va="center", fontsize=10.0,
            fontfamily=FONT, fontweight="bold", color="#222222")

    for k, (label, ck) in enumerate(items):
        col = C[ck]
        lx  = lx0 + 0.90 + k * gap
        r   = FancyBboxPatch(
            (lx - bw/2, ly - bh/2), bw, bh,
            boxstyle="round,pad=0.07",
            facecolor=col["face"], edgecolor=col["edge"],
            linewidth=1.8, zorder=6,
        )
        ax.add_patch(r)
        ax.text(lx + bw/2 + 0.22, ly, label,
                ha="left", va="center",
                fontsize=9.5, fontfamily=FONT, color="#222222", zorder=6)

    # Separator
    ax.plot([0.5, 27.5], [1.65, 1.65], color="#cccccc", lw=0.9)

    # ── Title ─────────────────────────────────────────────────────────────────
    ax.text(14.0, 13.35,
            "SynergisticAI — Multi-Agent Healthcare RAG System Architecture",
            ha="center", va="center", fontsize=16.0,
            fontfamily=FONT, fontweight="bold", color="#111111")
    ax.text(14.0, 12.80,
            "OpenAI Agents SDK  ·  Azure OpenAI text-embedding-3-large  "
            "·  FAISS IndexFlatIP  ·  26 Clinical Guideline PDFs  ·  1,000+ Synthetic Cases",
            ha="center", va="center", fontsize=10.0,
            fontfamily=FONT, color="#555555")

    fig.savefig(str(OUT), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {OUT.name}")


if __name__ == "__main__":
    draw()
