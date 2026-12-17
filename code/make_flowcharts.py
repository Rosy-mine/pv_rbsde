"""Generate two separated flowcharts: (A) RBSDE pricing chain, (B) ISR design loop."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle

INK = "#1F1F1F"
C_BLUE_FC, C_BLUE_EC = "#DCE9F7", "#3F72AF"
C_GRAY_FC, C_GRAY_EC = "#F1F1F1", "#8C8C8C"
C_RED_FC, C_RED_EC = "#FBE2DF", "#B85450"
C_GREEN_FC, C_GREEN_EC = "#E2EFDB", "#6AA84F"
C_PURPLE_FC, C_PURPLE_EC = "#EDE4F6", "#8E6BB0"
C_YELLOW_FC, C_YELLOW_EC = "#FFF6DA", "#BF9B30"

FS = 9.0


def box(ax, cx, cy, w, h, text, fc, ec, fs=FS, lw=1.1, bold=False, z=2):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.9",
        fc=fc, ec=ec, lw=lw, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=INK, zorder=z + 1, linespacing=1.42,
            fontweight="bold" if bold else "normal")


def diamond(ax, cx, cy, w, h, text, fc, ec, fs=8.6, z=2):
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.1, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=z + 1)


def arrow(ax, p1, p2, color="#555555", lw=1.25, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=11, lw=lw, color=color,
        linestyle=ls, shrinkA=1.5, shrinkB=1.5,
        connectionstyle=f"arc3,rad={rad}", zorder=1.5))


def save(fig, name):
    base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures_flow", name))
    fig.savefig(base + ".png", dpi=300, facecolor="white")
    fig.savefig(base + ".pdf", facecolor="white")
    fig.savefig(base + ".svg", facecolor="white")
    plt.close(fig)
    print("wrote", base + ".{png,pdf,svg}")


# =====================================================================
# Figure A: RBSDE chain
# =====================================================================
fig, ax = plt.subplots(figsize=(12.6, 7.0))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(1.5, 99.0)
ax.set_ylim(16.0, 70.2)
ax.axis("off")

box(ax, 34, 67.0, 58, 4.0,
    "Hourly meteorological data  ·  NASA POWER / station (Table 2)", C_GRAY_FC, C_GRAY_EC, 8.6)
box(ax, 34, 61.2, 58, 4.0,
    "Preprocessing and SDE calibration (§4.2–4.3)", C_GRAY_FC, C_GRAY_EC, 8.6)
arrow(ax, (34, 65.0), (34, 63.2))

ax.add_patch(Rectangle((4, 47.6), 60, 10.6, fc=C_BLUE_FC, ec="none", alpha=0.55, zorder=0))
ax.text(5.6, 56.9, "1  RANDOMNESS  (forward SDEs)", fontsize=8.0, color=C_BLUE_EC, fontweight="bold")

box(ax, 14.6, 52.3, 17.0, 5.2,
    "Clear-sky index $k_t$\nOU + compound\nPoisson jumps", C_BLUE_FC, C_BLUE_EC, 7.6)
box(ax, 33.4, 52.3, 17.0, 5.2,
    "Ambient temperature\n$T_a$: OU / thermal\ninertia", C_BLUE_FC, C_BLUE_EC, 7.6)
box(ax, 52.2, 52.3, 17.0, 5.2,
    "Wind speed $v$\nOU process\n(3 correlated BMs)", C_BLUE_FC, C_BLUE_EC, 7.6)
arrow(ax, (34, 59.2), (34, 58.2))
ax.text(34, 48.9,
        "correlated Brownian noise · $M=3000$ paths · $\\Delta t=0.25$ h · $N=96$",
        ha="center", va="center", fontsize=7.1, color=INK)

arrow(ax, (34, 47.6), (34, 46.0))
box(ax, 34, 43.6, 58, 4.6,
    "Deterministic power chain (§2.3)\n"
    "$G=k_tG_{\\mathrm{clear}}\\ \\to\\ T_{\\mathrm{cell}}\\ (\\mathrm{NOCT})\\ \\to\\ P_{\\mathrm{PV}}\\ (\\mathrm{Evans})\\ \\to\\ P_{\\mathrm{AC}}\\ (\\eta_{10},\\eta_{50},\\eta_{100})$",
    C_GRAY_FC, C_GRAY_EC, 7.8)
arrow(ax, (34, 41.3), (34, 39.7))
box(ax, 34, 37.4, 58, 4.4,
    "Inverter-capacity obstacle (§2.4)\n"
    "$\\Phi(t)=P_{\\mathrm{max}}(T-t)$,   $P_{\\mathrm{max}}=P_{\\mathrm{STC}}\\,n_{\\mathrm{mod}}/R_S$",
    C_YELLOW_FC, C_YELLOW_EC, 8.2)

ax.add_patch(Rectangle((66, 16.4), 31.5, 42.6, fc=C_GREEN_FC, ec="none", alpha=0.55, zorder=0))
ax.text(67.6, 57.9, "2  BACKWARD RECURSION  (LSMC)", fontsize=8.0,
        color=C_GREEN_EC, fontweight="bold")

box(ax, 82.0, 52.6, 27.0, 4.2,
    "Driver\n$f=+P_{\\mathrm{AC}}-\\frac{\\gamma}{2}\\Vert Z_s\\Vert^{2}$", C_GREEN_FC, C_GREEN_EC, 8.0)
box(ax, 82.0, 46.0, 27.0, 4.6,
    "Sensitivity $Z_n$\nregress $Y_{n+1}\\Delta W_n$ on $X_n$", C_GREEN_FC, C_GREEN_EC, 7.8)
box(ax, 82.0, 39.4, 27.0, 4.6,
    "Value $V_n$\nregress $V_{n+1}+f_{n+1}\\Delta t$ on $X_n$", C_GREEN_FC, C_GREEN_EC, 7.8)
box(ax, 82.0, 31.2, 27.0, 5.6,
    "3  REFLECTION  (upper obstacle)\n$Y_n=\\mathrm{min}(V_n,\\Phi_n)$\n$K_n=(V_n-\\Phi_n)^{+}$",
    C_RED_FC, C_RED_EC, 7.9)
box(ax, 82.0, 20.4, 27.0, 6.4,
    "Outputs\n$Y_0$ and $K_{\\mathrm{path}}$ law\n(mean, VaR95, CVaR95)\n$Z$-shares (G / T / v) + jump term",
    C_PURPLE_FC, C_PURPLE_EC, 7.6)

arrow(ax, (82.0, 50.5), (82.0, 48.3))
arrow(ax, (82.0, 43.7), (82.0, 41.7))
arrow(ax, (82.0, 37.1), (82.0, 34.0))
arrow(ax, (82.0, 28.4), (82.0, 23.6))
arrow(ax, (63.0, 42.5), (68.4, 45.0), color=C_BLUE_EC, lw=1.1, ls="--")
arrow(ax, (63.0, 36.4), (68.4, 32.4), color=C_YELLOW_EC, lw=1.1, ls="--")

save(fig, "fig_rbsde_flowchart")

# =====================================================================
# Figure B: ISR design loop
# =====================================================================
fig, ax = plt.subplots(figsize=(10.6, 9.42))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(15.5, 99.5)
ax.set_ylim(8.0, 82.6)
ax.axis("off")

box(ax, 50, 78.0, 64, 4.6,
    "Inputs: $n_{\\mathrm{mod}}$, $P_{\\mathrm{STC}}$, inverter catalogue,\n"
    "load / price, discount rate", C_GRAY_FC, C_GRAY_EC, 8.2)
arrow(ax, (50, 75.7), (50, 73.3))
box(ax, 50, 70.7, 34, 4.4,
    "Sweep $R_S\\in\\{0.8,\\ldots,1.5\\}$\n(next value from the grid)", C_BLUE_FC, C_BLUE_EC, 8.2)
arrow(ax, (50, 68.5), (50, 66.2))
box(ax, 50, 63.6, 34, 4.4,
    "$P_{\\mathrm{max}}=P_{\\mathrm{STC}}\\,n_{\\mathrm{mod}}/R_S$", C_YELLOW_FC, C_YELLOW_EC, 8.6)
arrow(ax, (50, 61.4), (50, 59.1))
box(ax, 50, 56.4, 40, 5.0,
    "RBSDE evaluation  (Figure A)\n$Y_0$, clipping law, $Z$-shares", C_BLUE_FC, C_BLUE_EC, 8.2, bold=True)
arrow(ax, (50, 53.9), (50, 51.6))
box(ax, 50, 48.9, 40, 4.8,
    "Clipping statistics\nmean of $(P_{\\mathrm{AC}}-P_{\\mathrm{max}})^{+}$, VaR95, CVaR95", C_GRAY_FC, C_GRAY_EC, 7.8)
arrow(ax, (50, 46.5), (50, 44.2))
box(ax, 50, 41.5, 40, 4.8,
    "LCOE$(R_S)$ from Eq. (18)\n(CAPEX, OPEX, discounting)", C_YELLOW_FC, C_YELLOW_EC, 8.0)
arrow(ax, (50, 39.1), (50, 36.8))
box(ax, 50, 34.1, 40, 4.8,
    "Store $(R_S,\\ \\mathrm{LCOE},\\ \\mathrm{CVaR95},\\ E_{\\mathrm{clip}})$", C_GRAY_FC, C_GRAY_EC, 8.0)
arrow(ax, (50, 31.7), (50, 29.6))
diamond(ax, 50, 24.4, 24, 9.0,
        "all $R_S$\nevaluated?", "#FFFFFF", "#8C8C8C", 8.2)

# loop back (No)
ax.plot([38, 21, 21], [24.4, 24.4, 70.7], color="#555555", lw=1.25, zorder=1.5)
arrow(ax, (21, 70.7), (32.6, 70.7))
ax.text(19.0, 47.5, "No — next $R_S$", rotation=90, ha="center", va="center",
        fontsize=8.0, color="#555555")

# Yes -> optimum
arrow(ax, (50, 19.9), (50, 15.4))
ax.text(52.2, 17.6, "Yes", fontsize=8.2, color="#555555")
box(ax, 50, 12.4, 44, 5.4,
    "$R_S^{\\ast}=\\mathrm{argmin}_{R_S}\\,\\mathrm{LCOE}(R_S)$\n"
    "$P_{\\mathrm{max}}^{\\ast}$, LCOE$^{\\ast}$, CVaR95$^{\\ast}$", C_PURPLE_FC, C_PURPLE_EC, 8.2, bold=True)

# side note
box(ax, 85.0, 56.4, 25, 14.0,
    "Monotone trade-off\n\n$R_S\\!\\uparrow$ $\\Rightarrow$ $P_{\\mathrm{max}}\\!\\downarrow$\n"
    "$\\Rightarrow$ clipping $\\uparrow$, $Y_0\\!\\downarrow$\n"
    "$\\Rightarrow$ LCOE changes\nnon-monotonically",
    "#FFFFFF", "#BFBFBF", 6.8)
arrow(ax, (70.2, 56.4), (72.4, 56.4), color="#999999", lw=0.9, ls=":")

save(fig, "fig_isr_flowchart")

# =====================================================================
# Figure C: combined architecture -- ISR loop containing the RBSDE chain
# =====================================================================
fig, ax = plt.subplots(figsize=(12.6, 11.6))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(1.5, 99.0)
ax.set_ylim(-1.2, 88.5)
ax.axis("off")

# ---- left chain ------------------------------------------------------
box(ax, 33, 85.2, 56, 4.2,
    "Hourly meteorological data  ·  NASA POWER / station (Table 2)", C_GRAY_FC, C_GRAY_EC, 8.6)
box(ax, 33, 79.2, 56, 4.2,
    "Preprocessing and SDE calibration (§4.2–4.3)", C_GRAY_FC, C_GRAY_EC, 8.6)
arrow(ax, (33, 83.1), (33, 81.3))

ax.add_patch(Rectangle((5, 63.0), 54, 11.8, fc=C_BLUE_FC, ec="none", alpha=0.55, zorder=0))
ax.text(6.4, 73.4, "1  RANDOMNESS  (forward SDEs)", fontsize=8.0, color=C_BLUE_EC, fontweight="bold")
arrow(ax, (33, 77.1), (33, 74.8))

box(ax, 14.1, 68.4, 16.8, 5.0,
    "Clear-sky index $k_t$\nOU + compound\nPoisson jumps", C_BLUE_FC, C_BLUE_EC, 7.6)
box(ax, 33.0, 68.4, 16.8, 5.0,
    "Ambient temperature\n$T_a$: OU / thermal\ninertia", C_BLUE_FC, C_BLUE_EC, 7.6)
box(ax, 51.9, 68.4, 16.8, 5.0,
    "Wind speed $v$\nOU process\n(3 correlated BMs)", C_BLUE_FC, C_BLUE_EC, 7.6)
ax.text(33, 64.4,
        "correlated Brownian noise · $M=3000$ paths · $\\Delta t=0.25$ h · $N=96$",
        ha="center", va="center", fontsize=7.1, color=INK)

arrow(ax, (33, 63.0), (33, 60.05))
box(ax, 33, 57.8, 56, 4.5,
    "Deterministic power chain (§2.3)\n"
    "$G=k_tG_{\\mathrm{clear}}\\ \\to\\ T_{\\mathrm{cell}}\\ (\\mathrm{NOCT})\\ \\to\\ P_{\\mathrm{PV}}\\ (\\mathrm{Evans})\\ \\to\\ P_{\\mathrm{AC}}\\ (\\eta_{10},\\eta_{50},\\eta_{100})$",
    C_GRAY_FC, C_GRAY_EC, 7.8)
arrow(ax, (33, 55.55), (33, 53.0))
box(ax, 33, 50.4, 56, 5.2,
    "Inverter-capacity obstacle (§2.4)\n"
    "$\\Phi(t)=P_{\\mathrm{max}}(T-t)$,   $P_{\\mathrm{max}}=P_{\\mathrm{STC}}\\,n_{\\mathrm{mod}}/R_S$",
    C_YELLOW_FC, C_YELLOW_EC, 8.2)

# ---- right chain (backward recursion) --------------------------------
ax.add_patch(Rectangle((66, 28.2), 30.5, 39.4, fc=C_GREEN_FC, ec="none", alpha=0.55, zorder=0))
ax.text(67.6, 66.6, "2  BACKWARD RECURSION  (LSMC)", fontsize=8.0,
        color=C_GREEN_EC, fontweight="bold")

box(ax, 81.5, 64.0, 27.0, 4.2,
    "Driver\n$f=+P_{\\mathrm{AC}}-\\frac{\\gamma}{2}\\Vert Z_s\\Vert^{2}$", C_GREEN_FC, C_GREEN_EC, 8.0)
box(ax, 81.5, 57.2, 27.0, 4.4,
    "Sensitivity $Z_n$\nregress $Y_{n+1}\\Delta W_n$ on $X_n$", C_GREEN_FC, C_GREEN_EC, 7.8)
box(ax, 81.5, 50.4, 27.0, 4.4,
    "Value $V_n$\nregress $V_{n+1}+f_{n+1}\\Delta t$ on $X_n$", C_GREEN_FC, C_GREEN_EC, 7.8)
box(ax, 81.5, 42.6, 27.0, 5.6,
    "3  REFLECTION  (upper obstacle)\n$Y_n=\\mathrm{min}(V_n,\\Phi_n)$\n$K_n=(V_n-\\Phi_n)^{+}$",
    C_RED_FC, C_RED_EC, 7.9)
box(ax, 81.5, 33.2, 27.0, 7.2,
    "Outputs\n$Y_0$ and $K_{\\mathrm{path}}$ law\n(mean, VaR95, CVaR95)\n$Z$-shares (G / T / v) + jump term",
    C_PURPLE_FC, C_PURPLE_EC, 7.5)

arrow(ax, (81.5, 61.9), (81.5, 59.4))
arrow(ax, (81.5, 55.0), (81.5, 52.6))
arrow(ax, (81.5, 48.2), (81.5, 45.4))
arrow(ax, (81.5, 39.8), (81.5, 36.8))
arrow(ax, (61.0, 57.8), (66.4, 61.4), color=C_BLUE_EC, lw=1.1, ls="--")
arrow(ax, (61.0, 50.4), (66.4, 44.8), color=C_YELLOW_EC, lw=1.1, ls="--")

# ---- ISR design loop -------------------------------------------------
ax.text(67.6, 26.9, "4  ISR DESIGN LOOP", fontsize=8.0, color=C_PURPLE_EC, fontweight="bold")
box(ax, 81.5, 23.4, 27.0, 4.6,
    "Clipping statistics\nmean of $(P_{\\mathrm{AC}}-P_{\\mathrm{max}})^{+}$, VaR95, CVaR95",
    C_GRAY_FC, C_GRAY_EC, 7.7)
arrow(ax, (81.5, 29.6), (81.5, 25.7))
box(ax, 81.5, 16.4, 27.0, 4.8,
    "LCOE$(R_S)$ from Eq. (18)\nstore $(R_S,\\ \\mathrm{LCOE},\\ \\mathrm{CVaR95},\\ E_{\\mathrm{clip}})$",
    C_YELLOW_FC, C_YELLOW_EC, 7.7)
arrow(ax, (81.5, 21.1), (81.5, 18.8))
diamond(ax, 81.5, 9.6, 24, 6.6, "all $R_S$\nevaluated?", "#FFFFFF", "#8C8C8C", 8.2)
arrow(ax, (81.5, 14.0), (81.5, 12.9))

arrow(ax, (81.5, 6.3), (81.5, 4.5))
ax.text(83.4, 5.4, "Yes", fontsize=8.2, color="#555555")
box(ax, 81.5, 2.0, 27.0, 5.0,
    "$R_S^{\\ast}=\\mathrm{argmin}_{R_S}\\,\\mathrm{LCOE}(R_S)$\n"
    "$P_{\\mathrm{max}}^{\\ast}$, LCOE$^{\\ast}$, CVaR95$^{\\ast}$",
    C_PURPLE_FC, C_PURPLE_EC, 8.2, bold=True)

# loop back (No) and next R_S
arrow(ax, (69.5, 9.6), (32.2, 9.6))
ax.text(50.5, 10.9, "No — next $R_S$", fontsize=8.0, color="#555555", ha="center")

box(ax, 20, 9.6, 24, 4.6,
    "Sweep $R_S\\in\\{0.8,\\ldots,1.5\\}$\n(next value)", C_BLUE_FC, C_BLUE_EC, 7.8)
arrow(ax, (20, 11.9), (20, 47.8), color=C_YELLOW_EC, lw=1.15, ls="--")
ax.text(21.3, 28.5, "ISR sets $P_{\\mathrm{max}}$", fontsize=7.3, color=C_YELLOW_EC, ha="left")

save(fig, "fig_rbsde_isr_combined")
