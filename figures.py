"""Draws every figure in the paper from results/ (run run_experiments.py first).
Files are named as in the paper (Figure1_... to Figure8_...), like paper_figs/."""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Wedge, Circle, Polygon
from matplotlib.lines import Line2D

DATA, RES, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, os.path.dirname(__file__))
from verify import betting_verifier

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.labelsize": 9.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.edgecolor": "#555555", "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
})
INK, MUTED = "#1f2430", "#6b7280"
C = {"peek": "#d1495b", "peek_ci": "#edae49", "sprt": "#3d5a80", "cusum": "#98c1d9", "fixed": "#8d99ae", "bet_naive": "#7b5ea7",
     "bet_cal": "#00798c", "truth": "#30638e", "neg": "#f4d6da"}
TIERS = ["A: Operator PM (hourly)", "B: Lab RAN (1 s)", "C: 6G testbed mobility (~0.1 s)",
         "D: Lab n41, persistent interference (1 s)"]
TSHORT = {TIERS[0]: "A  Operator PM\n(84 cells, hourly)", TIERS[1]: "B  Lab RAN n78\n(1 s)",
          TIERS[2]: "C  6G-SANDBOX mobility\n(~0.1 s)", TIERS[3]: "D  Lab n41, interference\n(1 s)"}
P0, ALPHA = 0.90, 0.05

E = pd.read_csv(f"{RES}/episodes.csv.gz")
P = pd.read_csv(f"{RES}/summary_pooled.csv")
M = json.load(open(f"{RES}/meta.json"))


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png")
    fig.savefig(f"{FIG}/{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: flowchart
def fig_flowchart():
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.set_xlim(0, 105); ax.set_ylim(0, 64); ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, title, body=None, fc="#ffffff", ec="#9aa3b2", lw=1.2, tc=INK, bold=True):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.4", fc=fc, ec=ec, lw=lw)
        ax.add_patch(p)
        if body:
            ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=9.6,
                    fontweight="bold" if bold else "normal", color=tc)
            ax.text(x + w / 2, y + h - 5.6, body, ha="center", va="top", fontsize=7.9, color=MUTED, linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.6,
                    fontweight="bold" if bold else "normal", color=tc)

    def arrow(x1, y1, x2, y2, color="#7a8494", text=None, tx=0, ty=0, style="-|>", ls="-", rad=0.0):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.3, ls=ls,
                                    shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, fontsize=7.8, color=color, ha="center", va="center",
                    bbox=dict(fc="white", ec="none", pad=0.6))

    ax.text(1, 62.5, "Agentic closed loop", fontsize=11, fontweight="bold", color=INK)
    ax.text(1, 59.8, "the agent architecture, specialised to intent-based 6G management", fontsize=8.2, color=MUTED)
    box(1, 45, 18, 11, "Operator intent", "\"P(DL thr. ≥ τ) ≥ 0.90\nover the next H\"")
    box(23, 45, 18, 11, "Understanding", "intent → KPI, τ, p₀,\nhorizon H")
    box(45, 45, 18, 11, "Reasoning engine", "LLM planner\n(ReAct / plan-execute)")
    box(67, 45, 18, 11, "Action / tool layer", "O1 / E2 config change,\nMCP tools")
    box(89, 45, 15, 11, "RAN", "cells, UEs,\ntraffic")
    for a, b in [(19, 23), (41, 45), (63, 67), (85, 89)]:
        arrow(a + 0.3, 50.5, b - 0.3, 50.5)
    box(78, 29, 26, 9.5, "KPI telemetry stream", "PM counters, MAC KPIs,\nprobes: v₁, v₂, …")
    arrow(96.5, 44.7, 96.5, 38.8)
    # decision
    dx, dy = 57, 33.5
    ax.add_patch(Polygon([[dx - 10, dy], [dx, dy + 6], [dx + 10, dy], [dx, dy - 6]], closed=True,
                         fc="#fbe3e6", ec=C["peek"], lw=1.8))
    ax.text(dx, dy + 0.6, "Goal\ncompleted?", ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK)
    arrow(77.7, 33.5, 67.3, 33.5, text="xₜ = 1[vₜ meets τ]", ty=1.8)
    arrow(dx, 39.6, dx, 44.7, color=C["peek"], text="no → keep acting", tx=-7.5)
    # baseline
    box(1, 27.5, 34, 12, "Usual agent: peek and declare", "declare at the first t with\nmean(x₁…xₜ) ≥ p₀  (or a fixed-n CI)\n→ 81–88 % false declarations",
        fc="#fdf1f2", ec=C["peek"], tc=C["peek"])
    arrow(46.7, 33.5, 35.4, 33.5, color=C["peek"])
    # proposed
    ax.text(1, 22.3, "Proposed completion verifier (replaces the diamond)", fontsize=10.2, fontweight="bold", color=C["bet_cal"])
    box(1, 3, 22, 16, "① Offline calibration", "held-out cells/files:\nτ_int → block length b,\nbet settings (c, prior)\nchosen with FDR ≤ α", fc="#eef7f8", ec=C["bet_cal"])
    box(27, 3, 22, 16, "② Block the stream", "Yⱼ = mean of xₜ\nover block j of length b\n(absorbs autocorrelation)", fc="#eef7f8", ec=C["bet_cal"])
    box(53, 3, 22, 16, "③ Test H₀: μ ≤ p₀", "Kⱼ = ∏ (1 + λᵢ(Yᵢ − p₀))\nλᵢ predictable, 0 ≤ λᵢ ≤ c / p₀\nanytime-valid (Ville)", fc="#eef7f8", ec=C["bet_cal"])
    box(79, 11.5, 25, 7.5, "Kⱼ ≥ 1/α  →  declare", None, fc=C["bet_cal"], ec=C["bet_cal"], tc="white")
    box(79, 2, 25, 7.5, "floor > horizon → abstain", None, fc="#ffffff", ec=C["bet_cal"], tc=C["bet_cal"])
    for a, b in [(23, 27), (49, 53)]:
        arrow(a + 0.3, 11, b - 0.3, 11, color=C["bet_cal"])
    arrow(75.3, 13, 78.7, 15, color=C["bet_cal"]); arrow(75.3, 9, 78.7, 6, color=C["bet_cal"])
    ax.text(104, 21, "earliest honest declaration ≥ b·⌈ln(1/α)/ln(1/p₀)⌉", fontsize=7.6, color=C["bet_cal"], ha="right")
    save(fig, "Figure1_flowchart")


# ---------------------------------------------------------------- Fig 2: one real episode
def capital_trace(x, p0, alpha, b, c, prior_mean):
    nb = len(x) // b
    Y = x[: nb * b].reshape(nb, b).mean(1)
    s1, s2, n, logK, out = prior_mean, prior_mean ** 2, 1, 0.0, []
    for y in Y:
        mu = s1 / n; var = max(s2 / n - mu * mu, 1e-4)
        lam = min(max((mu - p0) / (var + (mu - p0) ** 2), 0.0), c / p0)
        logK += np.log1p(lam * (y - p0)); out.append(logK)
        s1 += y; s2 += y * y; n += 1
    return np.arange(1, nb + 1) * b, np.array(out)


def fig_episode():
    k = pd.read_csv(f"{RES}/cooper_kpis.csv.gz")
    A = E[(E.tier == TIERS[0]) & (E.kpi == "DL throughput") & (~E.truth) & (E.peek == 1) &
          (E.bet_cal.isna()) & (E.true_frac.between(0.80, 0.88))]
    # the episode shown in the paper, fixed explicitly so every machine draws the same one
    pick = A[(A.unit == "Cell_38") & (A.q == 0.05) & (A.start == 132)]
    if len(pick):
        r = pick.iloc[0]
    else:  # fallback: a fully stable choice
        A = A.sort_values(["true_frac", "unit", "q", "start"], ascending=[False, True, True, True], kind="mergesort")
        r = A.iloc[len(A) // 3]
    v = k[k.LocalCellName == r.unit]["DL throughput"].dropna().values
    tau = np.quantile(v, r.q)
    if tau <= v.min():  # same rule as run_experiments.compliance
        tau = np.quantile(v[v > v.min()], r.q)
    seg = v[int(r.start): int(r.start) + 168]
    assert abs((seg >= tau).mean() - r.true_frac) < 1e-9
    x = (seg >= tau).astype(float)
    ch = M[TIERS[0]]["selected"]["DL throughput"]
    fig, axs = plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1, 1]})
    t = np.arange(1, 169)
    ax = axs[0]
    for i in np.nonzero(x == 0)[0]:
        ax.axvspan(i + 0.5, i + 1.5, color=C["neg"], lw=0)
    ax.plot(t, seg, color=C["truth"], lw=1.2)
    ax.axhline(tau, color=INK, ls="--", lw=1)
    ax.text(170, tau, f"τ = {tau:.1f} Mbit/s", va="center", fontsize=8, color=INK)
    ax.set_ylabel("DL user thr.\n(Mbit/s)")
    ax.set_title(f"A real episode from {r.unit}: the intent fails (true compliance {r.true_frac:.2f} < 0.90)", loc="left")
    ax = axs[1]
    run = np.cumsum(x) / t
    ax.plot(t, run, color=C["peek"], lw=1.6, label="running compliance seen by the agent")
    ax.axhline(P0, color=INK, ls="--", lw=1); ax.text(170, P0, "p₀", va="center", fontsize=8.5)
    ax.axhline(r.true_frac, color=MUTED, ls=":", lw=1); ax.text(170, r.true_frac, "truth", va="center", fontsize=8, color=MUTED)
    ax.scatter([1], [run[0]], s=70, color=C["peek"], zorder=5, edgecolor="white")
    ax.annotate("peeking agent declares\n\"intent fulfilled\" at hour 1", xy=(1, run[0]), xytext=(22, 0.62),
                fontsize=8.2, color=C["peek"], arrowprops=dict(arrowstyle="-|>", color=C["peek"], lw=1))
    ax.set_ylim(0.45, 1.05); ax.set_ylabel("compliance")
    ax = axs[2]
    tt, lk = capital_trace(x, P0, ALPHA, ch["b"], ch["c"], ch["prior_mean"])
    ax.plot(tt, lk, color=C["bet_cal"], lw=1.7, drawstyle="steps-post", label="log capital")
    ax.axhline(np.log(1 / ALPHA), color=C["bet_cal"], ls="--", lw=1)
    ax.text(170, np.log(1 / ALPHA), "ln(1/α)", va="center", fontsize=8, color=C["bet_cal"])
    ax.text(84, np.log(1 / ALPHA) - 0.65, "verifier never reaches the bar → no false declaration",
            ha="center", fontsize=8.2, color=C["bet_cal"])
    ax.set_ylim(min(-0.5, lk.min() - 0.3), 3.6)
    ax.set_ylabel("log Kⱼ"); ax.set_xlabel("hours since the agent's action")
    ax.set_xlim(0, 168)
    fig.align_ylabels(axs)
    save(fig, "Figure2_episode")
    return r


# ---------------------------------------------------------------- Fig 3: FDR by rule
def fig_fdr():
    rules = [("peek", "Peek & declare"), ("peek_ci", "Peek + fixed-n CI"), ("fixed_mid", "Single short look"),
             ("sprt", "SPRT (Wald)"), ("cusum", "CUSUM (Page)"),
             ("bet_naive", "Betting, no blocking"), ("bet_cal", "Proposed (calibrated)")]
    mids = {TIERS[0]: "fixed_24", TIERS[1]: "fixed_30", TIERS[2]: "fixed_120", TIERS[3]: "fixed_30"}
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    w = 0.118
    for i, tier in enumerate(TIERS):
        g = P[P.tier == tier].set_index("rule")
        for j, (rk, lab) in enumerate(rules):
            key = mids[tier] if rk == "fixed_mid" else rk
            val = g.loc[key, "FDR"] * 100
            col = C["fixed"] if rk == "fixed_mid" else C[rk]
            xpos = i + (j - 3) * w
            ax.bar(xpos, max(val, 0.15), w * 0.92, color=col, label=lab if i == 0 else None, zorder=3)
            ax.text(xpos, max(val, 0.15) + (1.5 if val >= 10 else 7.0), f"{val:.1f}" if val >= 0.05 else "0", ha="center", fontsize=7.4,
                    color=INK, rotation=90 if val >= 10 else 0, va="bottom", bbox=dict(fc="white", ec="none", pad=0.3) if val < 10 else None)
    ax.axhline(ALPHA * 100, color=INK, ls="--", lw=1, zorder=4)
    ax.text(3.62, ALPHA * 100 - 3.6, "α = 5 %", fontsize=8.3, ha="right")
    ax.set_xticks(range(4)); ax.set_xticklabels([TSHORT[t] for t in TIERS])
    ax.set_ylabel("false declarations among failing intents (%)")
    ax.set_ylim(0, 100)
    ax.set_title("How often each completion rule says \"done\" when the intent actually fails", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.2)
    ax.grid(axis="x", visible=False)
    save(fig, "Figure3_false_declarations")


# ---------------------------------------------------------------- Fig 4: power vs margin
def fig_power():
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    edges = np.array([0, 0.02, 0.04, 0.06, 0.08, 0.10])
    mid = (edges[:-1] + edges[1:]) / 2
    for ax, tier in zip(axs, TIERS[:2]):
        g = E[(E.tier == tier) & E.truth].copy()
        g["m"] = g.true_frac - P0
        g["bin"] = pd.cut(g.m, edges, include_lowest=True)
        for rk, lab, ls in [("peek_ci", "Peek + fixed-n CI", "-"), ("bet_naive", "Betting, no blocking", "-"),
                            ("bet_cal", "Proposed (α = 0.05)", "-"), ("bet_cal_a0.2", "Proposed (α = 0.20)", "--")]:
            pw = g.groupby("bin", observed=False)[rk].apply(lambda s: s.notna().mean()).values
            col = C["bet_cal"] if rk.startswith("bet_cal") else C[rk]
            ax.plot(mid * 100, pw * 100, ls, color=col, lw=2, marker="o", ms=4, label=lab)
        ax.set_title(TSHORT[tier].replace("\n", " "), loc="left")
        ax.set_xlabel("true compliance above p₀ (percentage points)")
        ax.set_ylim(-3, 103)
    axs[0].set_ylabel("intents correctly declared (%)")
    axs[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Power grows with the margin; near the boundary, nobody can tell honestly", x=0.06, ha="left",
                 fontweight="bold", fontsize=10.5, y=1.02)
    save(fig, "Figure5_power_vs_margin")


# ---------------------------------------------------------------- Fig 5: trade-off
def fig_tradeoff():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for ax, tier, unit in zip(axs, TIERS[:2], ["hours", "seconds"]):
        g = P[P.tier == tier].set_index("rule")
        pts = []
        H = {TIERS[0]: 168, TIERS[1]: 300}[tier]
        offs = {"bet_cal_a0.2": (6, 4), "bet_cal_a0.1": (6, -2), "bet_cal": (-6, 6), "bet_cal_a0.01": (-8, -3), "fixed_1": (6, -11),
                "bet_naive": (6, 2), "peek_ci": (6, 4)}
        for rk in g.index:
            if rk.startswith("bet_m") or rk == f"fixed_{H}":
                continue
            ttd, fdr = g.loc[rk, "median_ttd"], g.loc[rk, "FDR"] * 100
            if np.isnan(ttd):
                continue
            if rk.startswith("fixed"):
                col, lab = C["fixed"], f"fixed {rk.split('_')[1]}"
            elif rk.startswith("bet_cal"):
                col = C["bet_cal"]; a = rk.split("_a")[1] if "_a" in rk else "0.05"
                lab = f"proposed α={float(a):g}"
            else:
                col, lab = C[rk], {"peek": "peek", "peek_ci": "peek + CI", "bet_naive": "betting, b=1", "sprt": "SPRT", "cusum": "CUSUM"}[rk]
            ax.scatter(ttd, fdr, s=55, color=col, edgecolor="white", zorder=4)
            extra = {TIERS[0]: {"cusum": (6, -12)}, TIERS[1]: {"sprt": (-8, 6)}}[tier]
            dx, dy = extra.get(rk, offs.get(rk, (5, 4)))
            ax.annotate(lab, (ttd, fdr), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color=col,
                        ha="right" if dx < 0 else "left")
        ax.axhline(5, color=INK, ls="--", lw=0.9)
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1); ax.set_ylim(-0.05, 130)
        ax.set_yticks([0, 1, 5, 10, 25, 50, 100]); ax.set_yticklabels(["0", "1", "5", "10", "25", "50", "100"])
        ax.set_xlabel(f"median time to declare a fulfilled intent ({unit}, log)")
        ax.set_title(TSHORT[tier].replace("\n", " "), loc="left")
    axs[0].set_ylabel("false declarations (%)")
    fig.suptitle("Speed is bought with false declarations (the oracle that waits the full horizon is omitted)", x=0.06, ha="left",
                 fontweight="bold", fontsize=10.5, y=1.02)
    save(fig, "Figure6_tradeoff")


# ---------------------------------------------------------------- Fig 6: verification floor
def fig_floor():
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    eps = np.logspace(-8, -0.6, 300)
    for a, ls in [(0.01, ":"), (0.05, "-"), (0.10, "--")]:
        n = np.log(1 / a) / -np.log1p(-eps)
        ax.plot(eps, n, ls, color=C["bet_cal"], lw=2 if a == 0.05 else 1.3, label=f"α = {a:g}")
    ax.axvspan(1e-7, 1e-5, color="#fdebd0", lw=0, zorder=0)
    ax.text(1e-6, 60, "IMT-2030 reliability\ntargets 1−10⁻⁵ … 1−10⁻⁷", ha="center", fontsize=8.2, color="#9c6400")
    ax.scatter([0.1], [np.ceil(np.log(20) / np.log(1 / 0.9))], s=60, color=C["peek"], zorder=5)
    ax.annotate("this study: p₀ = 0.90 → 29 independent samples", (0.1, 29), xytext=(0.15, 1.5e5),
                fontsize=8.2, color=C["peek"], ha="left", arrowprops=dict(arrowstyle="-|>", color=C["peek"]))
    for e, lab in [(1e-5, "≈3.0×10⁵"), (1e-7, "≈3.0×10⁷")]:
        n = np.log(20) / -np.log1p(-e)
        ax.scatter([e], [n], s=35, color="#9c6400", zorder=5)
        ax.text(e * 0.75, n / 3.5, lab, fontsize=8.2, color="#9c6400", va="top", ha="left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("allowed violation share ε = 1 − p₀  (reliability target gets stricter →)")
    ax.set_ylabel("minimum independent samples\nbefore any honest \"done\"")
    ax.set_title("The verification floor: n ≥ ln(1/α) / ln(1/p₀), for any monotone level-α rule", loc="left")
    ax.legend(loc="upper left")
    save(fig, "Figure8_verification_floor")


# ---------------------------------------------------------------- Fig 7: spatial map
def fig_map():
    topo = pd.read_csv([f"{DATA}/{f}" for f in os.listdir(DATA) if f.endswith("topology.csv")][0])
    g = E[E.tier == TIERS[0]]
    fdr = g[~g.truth].groupby("unit").peek.apply(lambda s: s.notna().mean())
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    ax.set_aspect("equal"); ax.grid(False)
    cmap = plt.get_cmap("rocket_r") if "rocket_r" in plt.colormaps() else plt.get_cmap("magma_r")
    norm = matplotlib.colors.Normalize(0.6, 1.0)
    for _, r in topo.iterrows():
        cx, cy = r.distanceX, r.distanceY
        rad = 210 if "N28" in r.Band else 135
        rin = 140 if "N28" in r.Band else 50
        th1, th2 = 90 - r.Azimuth - 28, 90 - r.Azimuth + 28
        if r.LocalCellName in fdr.index:
            ax.add_patch(Wedge((cx, cy), rad, th1, th2, width=rad - rin, fc=cmap(norm(fdr[r.LocalCellName])), ec="white", lw=0.5))
        else:
            ax.add_patch(Wedge((cx, cy), rad, th1, th2, width=rad - rin, fc="#eceff3", ec="white", lw=0.5, hatch="////"))
    sites = topo.groupby("SiteLabel")[["distanceX", "distanceY"]].first()
    for s, r in sites.iterrows():
        ax.add_patch(Circle((r.distanceX, r.distanceY), 28, fc=INK, ec="white", lw=0.8, zorder=5))
        ax.text(r.distanceX, r.distanceY - 285, s.replace("Site_", "S"), ha="center", fontsize=7.6, color=MUTED)
    ax.set_xlim(-350, 4450); ax.set_ylim(-400, 4000)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, shrink=0.62, pad=0.02)
    cb.set_label("false declarations by a peeking agent")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(handles=[Line2D([], [], marker="s", ls="", color="#9aa3b2", ms=9, label="outer ring: n28 (700 MHz)"),
                       Line2D([], [], marker="s", ls="", color="#c4cbd6", ms=6, label="inner ring: n78 (3.5 GHz)"),
                       Line2D([], [], marker="s", ls="", color="#eceff3", ms=9, label="hatched: calibration cells")],
              loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor="none")
    ax.set_title("No cell is safe: peeking fails across the whole operator footprint", loc="left")
    save(fig, "Figure4_spatial_map")
    return fdr


# ---------------------------------------------------------------- Fig 8: block-length sensitivity
def fig_blocks():
    cal = pd.read_csv(f"{RES}/calibration.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.7))
    E2 = E[E.tier.isin(TIERS[:2])]
    for tier, mk in zip(TIERS[:2], ["o", "s"]):
        g = E2[E2.tier == tier]
        fd, pw, ms = [], [], []
        for m in [1, 2, 3, 4]:
            col = f"bet_m{m}"
            fd.append(g.loc[~g.truth, col].notna().mean() * 100); pw.append(g.loc[g.truth, col].notna().mean() * 100); ms.append(m)
        nb = g.loc[~g.truth, "bet_naive"].notna().mean() * 100
        nbp = g.loc[g.truth, "bet_naive"].notna().mean() * 100
        lab = tier.split(":")[0]
        axs[0].plot([0.5] + ms, [nb] + fd, marker=mk, color=C["bet_cal"] if lab == "A" else C["bet_naive"], lw=1.8, label=f"tier {lab}")
        axs[1].plot([0.5] + ms, [nbp] + pw, marker=mk, color=C["bet_cal"] if lab == "A" else C["bet_naive"], lw=1.8, label=f"tier {lab}")
    axs[0].axhline(5, color=INK, ls="--", lw=0.9)
    for ax in axs:
        ax.set_xticks([0.5, 1, 2, 3, 4]); ax.set_xticklabels(["b=1", "1·b₀", "2·b₀", "3·b₀", "4·b₀"])
        ax.set_xlabel("block length (b₀ = ⌈τ_int⌉ from calibration units)")
    axs[0].set_ylabel("false declarations (%)"); axs[0].set_title("Blocking restores validity", loc="left")
    axs[1].set_ylabel("power (%)"); axs[1].set_title("…and costs power beyond b₀", loc="left")
    axs[1].legend()
    save(fig, "Figure7_block_length")


if __name__ == "__main__":
    fig_flowchart()
    r = fig_episode()
    fig_fdr(); fig_power(); fig_tradeoff(); fig_floor()
    fdr = fig_map(); fig_blocks()
    json.dump({"episode": {k: (v.item() if hasattr(v, "item") else v) for k, v in r.to_dict().items()},
               "peek_fdr_per_cell": {"min": float(fdr.min()), "max": float(fdr.max()), "median": float(fdr.median()), "n": int(len(fdr))}},
              open(f"{RES}/figure_facts.json", "w"), indent=2, default=str)
    print(open(f"{RES}/figure_facts.json").read())
