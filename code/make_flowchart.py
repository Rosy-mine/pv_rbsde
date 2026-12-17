"""Draw the RBSDE-augmented ISR architecture flowchart.

Adds the three ingredients missing from the deterministic ISR flowchart
(Paiva et al.): (1) randomness (forward SDE paths), (2) backward recursion
(LSMC), (3) constraint / reflection (obstacle Phi and the reflected term K).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# ---------------------------------------------------------------- colours
C_BLUE_FC, C_BLUE_EC = "#DCE9F7", "#3F72AF"
C_GRAY_FC, C_GRAY_EC = "#EFEFEF", "#7F7F7F"
C_RED_FC, C_RED_EC = "#FBE2DF", "#B85450"
C_GREEN_FC, C_GREEN_EC = "#E2EFDB", "#6AA84F"
C_PURPLE_FC, C_PURPLE_EC = "#EDE4F6", "#8E6BB0"
C_YELLOW_FC, C_YELLOW_EC = "#FFF6DA", "#BF9B30"
INK = "#222222"

FS = 8.0          # box text
FS_SM = 7.4       # formulas inside small boxes
FS_LBL = 8.0      # band labels


def box(ax, cx, cy, w, h, text, fc, ec, fs=FS, lw=1.1, bold=False, z=2):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.0,rounding_size=1.0",
        fc=fc, ec=ec, lw=lw, zorder=z))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            color=INK, zorder=z + 1, linespacing=1.45,
            fontweight="bold" if bold else "normal")


def arrow(ax, p1, p2, color="#555555", lw=1.25, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=11, lw=lw,
        color=color, linestyle=ls, shrinkA=1.5, shrinkB=1.5,
        connectionstyle=f"arc3,rad={rad}", zorder=1.5))


def label(ax, x, y, s, color=INK, fs=FS_SM, bold=False, ha="center"):
    ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va="center",
            fontweight="bold" if bold else "normal", zorder=4)


fig, ax = plt.subplots(figsize=(14, 9))
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
ax.set_xlim(0, 100)
ax.set_ylim(0, 64)
ax.axis("off")

# ---------------------------------------------------------------- title
label(ax, 50, 61.6, "RBSDE-augmented ISR analysis architecture", fs=13, bold=True)
label(ax, 50, 59.2, "randomness  ·  backward recursion  ·  constraint reflection", fs=8.5)

# ---------------------------------------------------------------- forward spine
box(ax, 28, 56.4, 50, 3.8,
    "Hourly meteorological data:  GHI,  $T_{2M}$,  $WS_{2M}$\n"
    "NASA POWER 2014–2023  ·  four sites", C_GRAY_FC, C_GRAY_EC)
arrow(ax, (28, 54.4), (28, 52.9))

box(ax, 28, 51.0, 50, 3.6,
    "Preprocessing and SDE calibration (§4.2–4.3)\n"
    "AR(1) fits  ·  Fourier mean $\\bar{T}(t)$  ·  correlation matrix $\\Sigma$",
    C_GRAY_FC, C_GRAY_EC)

# ----- band 1 : randomness
ax.add_patch(Rectangle((2.5, 38.0), 51, 9.1, fc=C_BLUE_FC, ec=C_BLUE_EC,
                       lw=1.0, alpha=0.55, zorder=0))
label(ax, 4.2, 46.4, "1  RANDOMNESS  (forward SDE)", color=C_BLUE_EC, fs=FS_LBL, bold=True, ha="left")
arrow(ax, (28, 49.1), (28, 47.2))

box(ax, 10.5, 42.4, 15.6, 5.0,
    "Clearness index $k_t$\n$dk_t=\\kappa_k(\\bar{k}-k_t)\\,dt$\n$+\\sigma_k\\sqrt{k_t(1-k_t)}\\,dW^G$\n$+J\\,dN_t$",
    C_BLUE_FC, C_BLUE_EC, fs=FS_SM, lw=1.3)
box(ax, 28.0, 42.4, 15.6, 5.0,
    "Ambient temperature\n$dT=\\kappa_T(\\bar{T}(t)-T)\\,dt$\n$+\\sigma_T\\,dW^T$",
    C_BLUE_FC, C_BLUE_EC, fs=FS_SM, lw=1.3)
box(ax, 45.5, 42.4, 15.6, 5.0,
    "Wind speed $v$ (OU)\n$dv=\\kappa_v(\\theta_v-v)\\,dt$\n$+\\sigma_v\\,dW^v$",
    C_BLUE_FC, C_BLUE_EC, fs=FS_SM, lw=1.3)
label(ax, 28, 39.2,
      "correlated noise $dW=(dW^G,dW^T,dW^v)$, $\\Sigma=(\\rho_{ij})$   ·   $M=3000$ paths, $\\Delta t=0.25$ h",
      fs=6.8, color="#33475b")

arrow(ax, (28, 37.9), (28, 35.5))

# ----- deterministic power chain
box(ax, 28, 32.6, 50, 5.4,
    "Deterministic power chain (§2.3)\n"
    "$G=k_t G_{clear}$  →  $T_{cell}$ (NOCT)  →  $P_{PV}$ (Evans)  →  $P_{AC}=\\eta_{inv}(P_{PV})\\,P_{PV}$\n"
    "inverter efficiency: Schmidt 3-point $\\eta_{10},\\eta_{50},\\eta_{100}$",
    C_GRAY_FC, C_GRAY_EC, fs=FS_SM)
arrow(ax, (28, 29.8), (28, 27.4))

# ----- obstacle (constraint) -- left
box(ax, 28, 25.0, 50, 4.6,
    "Inverter-capacity obstacle  (§2.4)\n"
    "$\\Phi(X_t)=P_{max}\\,(T-t)$ ,   $P_{max}=P_{STC}\\,n_{mod}/ISR$",
    C_RED_FC, C_RED_EC, fs=FS_SM, lw=1.5, bold=False)

# ---------------------------------------------------------------- right column
# band 2 : backward
ax.add_patch(Rectangle((58.5, 16.2), 40.5, 28.6, fc=C_GREEN_FC, ec=C_GREEN_EC,
                       lw=1.0, alpha=0.55, zorder=0))
label(ax, 60.2, 43.6, "2  BACKWARD  (LSMC)", color=C_GREEN_EC, fs=FS_LBL, bold=True, ha="left")

box(ax, 79, 39.2, 37, 3.6,
    "Driver\n$f=+P_{AC}-\\frac{\\gamma}{2}\\,\\Vert Z_s\\Vert^{2}$",
    C_GREEN_FC, C_GREEN_EC, fs=FS_SM, lw=1.3)
box(ax, 79, 32.3, 37, 4.4,
    "Sensitivity $Z_n$  (regression)\n"
    "regress $Y_{n+1}\\,\\Delta W_n$ on basis $B(X_n)$",
    C_GREEN_FC, C_GREEN_EC, fs=FS_SM, lw=1.3)
box(ax, 79, 25.8, 37, 4.4,
    "Backward value $V_n$\n"
    "regress $V_{n+1}+f_{n+1}\\Delta t$ on $B(X_n)$",
    C_GREEN_FC, C_GREEN_EC, fs=FS_SM, lw=1.3)

arrow(ax, (79, 37.4), (79, 34.6))
arrow(ax, (79, 30.1), (79, 28.1))

# band 3 : reflection
box(ax, 79, 19.4, 37, 5.2,
    "3  REFLECTION  (obstacle projection)\n"
    "$Y_n=\\min(V_n,\\Phi_n)=V_n-(V_n-\\Phi_n)^{+}$ ,   $K_n=(V_n-\\Phi_n)^{+}$\n"
    "$\\int_0^{T}(\\Phi-Y)\\,dK=0$ :  $K_t$ grows only at $\\Phi$",
    C_RED_FC, C_RED_EC, fs=FS_SM, lw=1.7)
arrow(ax, (79, 23.6), (79, 22.1))

# cross arrows : power chain -> driver ; obstacle -> reflection
arrow(ax, (53.2, 33.8), (60.3, 38.4), color=C_GREEN_EC, rad=0.05)
label(ax, 56.6, 37.2, "$P_{AC}$", color=C_GREEN_EC, fs=7.2)
arrow(ax, (53.2, 25.0), (60.3, 20.2), color=C_RED_EC, rad=0.05)
label(ax, 56.6, 22.0, "$\\Phi$", color=C_RED_EC, fs=7.2)

# ---------------------------------------------------------------- outputs
box(ax, 79, 11.4, 37, 5.6,
    "Outputs\n"
    "$Y_0$ expected energy  ·  $K_t$ clipped-energy law\n"
    "(mean, VaR$_{95\\%}$, CVaR$_{95\\%}$)  ·  $Z$ shares $C_G,C_T,C_v$",
    C_PURPLE_FC, C_PURPLE_EC, fs=FS_SM, lw=1.3)
arrow(ax, (79, 16.6), (79, 14.3))

# ----- ISR / LCOE feedback loop
box(ax, 24, 7.2, 36, 4.6,
    "ISR sweep + LCOE  (§5.5)\n"
    "$R_S\\in\\{0.8,\\dots,1.5\\}$ ,   $R_S^{*}=\\mathrm{arg\\,min}$ LCOE$(R_S)$",
    C_YELLOW_FC, C_YELLOW_EC, fs=FS_SM, lw=1.3)
arrow(ax, (60.3, 10.2), (42.2, 8.0), color=C_PURPLE_EC, rad=-0.05)

# dashed feedback: ISR -> P_max
arrow(ax, (24, 9.6), (24, 22.6), color=C_YELLOW_EC, lw=1.2, ls="--")
label(ax, 31.5, 15.8, "ISR sets $P_{max}$", color=C_YELLOW_EC, fs=7.2, ha="left")

# ---------------------------------------------------------------- legend
lx, ly = 3, 2.4
items = [(C_BLUE_FC, C_BLUE_EC, "randomness (new)"),
         (C_GREEN_FC, C_GREEN_EC, "backward recursion (new)"),
         (C_RED_FC, C_RED_EC, "constraint / reflection (new)"),
         (C_GRAY_FC, C_GRAY_EC, "deterministic chain"),
         (C_YELLOW_FC, C_YELLOW_EC, "sizing / economics")]
for i, (fc, ec, txt) in enumerate(items):
    x = lx + i * 19.5
    ax.add_patch(Rectangle((x, ly - 0.9), 2.2, 1.8, fc=fc, ec=ec, lw=1.0, zorder=3))
    ax.text(x + 3.0, ly, txt, fontsize=7.2, va="center", ha="left", color="#333333")

out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures_flow")
out_dir = os.path.abspath(out_dir)
os.makedirs(out_dir, exist_ok=True)
base = os.path.join(out_dir, "fig_rbsde_isr_architecture")
fig.savefig(base + ".png", dpi=300, facecolor="white")
fig.savefig(base + ".pdf", facecolor="white")
fig.savefig(base + ".svg", facecolor="white")
print("saved:", base + ".png")
