import os, json, numpy as np, pandas as pd, geopandas as gpd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Patch
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image
R = os.environ["PROJECT_ROOT"].rstrip("/") + "/"; OUT = R + "원고/figs/"; N = json.load(open(R + "원고/out/numbers.json"))
W_IN = 15.9 / 2.54; PANEL_LABEL_PT = 48; AX_PT = 12; TICK_PT = 10
plt.rcParams.update({"font.family": "Arial", "font.size": TICK_PT, "axes.titlesize": AX_PT, "axes.labelsize": AX_PT, "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT,
                     "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True, "axes.linewidth": 1.0})
BL, OR, GR, PU, GY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#555555"
M = lambda x: f"{x:.1f}".replace("-", "−")
def letter(fig, ax, s, dx=0.0, dy=0.0):
    b = ax.get_position(); fig.text(b.x0 - 0.01 + dx, b.y1 + 0.005 + dy, s, fontsize=PANEL_LABEL_PT, fontweight="bold", ha="right", va="bottom")
def save(fig, name):
    fig.savefig(OUT + name + ".png", dpi=600); im = Image.open(OUT + name + ".png").convert("RGB"); im.save(OUT + name + ".png"); im.save(OUT + name + ".tiff", dpi=(600, 600), compression="tiff_lzw"); plt.close(fig)
T = pd.read_csv(R + "기술분석/01_전국_직접표준화율.csv")
fig, ax = plt.subplots(figsize=(W_IN, 5.0)); fig.subplots_adjust(left=0.10, right=0.98, top=0.97, bottom=0.36)
ax.axvspan(2019.5, 2021.5, color="#E8E8E8", zorder=0, label="2020–2021 (COVID-19)")
for sx, lab, c, ls, mk in (("남자", "Men", BL, "-", "s"), ("계", "Both sexes", "black", "--", "o"), ("여자", "Women", OR, ":", "^")):
    d = T[T.sex == sx]; k = {"계": "all", "남자": "men", "여자": "women"}[sx]; a = N["apc_" + k]
    ax.fill_between(d.year, d.lo, d.hi, color=c, alpha=.20, lw=0); ax.plot(d.year, d.dsr, ls=ls, marker=mk, color=c, ms=5, lw=2, label=f"{lab}: APC {M(a['apc'])}% (95% CI {M(a['lo'])} to {M(a['hi'])})")
ax.set_xlabel("Year of death"); ax.set_ylabel("Rate per 100,000 (95% CI)"); ax.set_xticks(range(2011, 2025, 1)); ax.tick_params(axis="x", labelrotation=60)
ax.set_ylim(0, None); ax.grid(axis="y", color="#DDDDDD", lw=.6)
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="lower center", ncol=1, fontsize=8.5)
save(fig, "Fig1")
D = pd.read_csv(R + "패널/TRANS_결과_E_v1.csv", dtype={"sigungu_cd": str}); A = pd.read_csv(R + "area_map_229.csv", dtype={"sigungu_cd": str})
g = gpd.read_file(os.environ["BOUNDARY_SHP"]); assert len(g) == 229; g["area"] = range(1, 230)
assert (g.region.str.normalize("NFC").values == A.sort_values("area").map_region.str.normalize("NFC").values).all()
g = g.set_crs(epsg=5179, allow_override=True)
def sir(y): x = D[D.year.isin(y)].groupby("sigungu_cd")[["cases", "E_sexage"]].sum(); return (x.cases / x.E_sexage).rename("sir")
g = g.drop(columns="sigungu_cd").merge(A[["sigungu_cd", "area"]], on="area").set_index("sigungu_cd"); g["s1"] = sir([2011, 2012, 2013]); g["s2"] = sir([2022, 2023, 2024]); assert g[["s1", "s2"]].notna().all().all()
BR = [0, 0.75, 1.0, 1.5, 2.0, 99]; LBL = ["<0.75", "0.75–0.99", "1.00–1.49", "1.50–1.99", "≥2.00"]
COL = ["#2166AC", "#92C5DE", "#FDDBC7", "#EF8A62", "#B2182B"]; cmap = ListedColormap(COL); norm = BoundaryNorm(BR, cmap.N)
fig, axs = plt.subplots(1, 2, figsize=(W_IN, 4.4)); fig.subplots_adjust(left=0.07, right=0.995, top=0.80, bottom=0.14, wspace=0.02)
for ax, col, L in ((axs[0], "s1", "A"), (axs[1], "s2", "B")):
    g.plot(column=col, cmap=cmap, norm=norm, ax=ax, edgecolor="#9A9A9A", linewidth=0.15); ax.set_axis_off(); letter(fig, ax, L, dx=0.05)
x0, y0, x1, y1 = g.total_bounds; W = x1 - x0
for a in axs: a.set_xlim(x0 - 0.16 * W, x1 + 0.01 * W); a.set_ylim(y0 - 0.01 * (y1 - y0), y1 + 0.01 * (y1 - y0))
ax = axs[0]
tx, ty, h = x0 - 0.07 * W, y0 + 0.62 * (y1 - y0), 0.07 * (y1 - y0)
ax.add_patch(Polygon([[tx, ty + h], [tx - 0.28 * h, ty], [tx + 0.28 * h, ty]], closed=True, color="black")); ax.text(tx, ty + h * 1.08, "N", ha="center", va="bottom", fontsize=14, fontweight="bold")
sx, sy = x0 - 0.145 * W, y0 + 0.47 * (y1 - y0)
for i, c in enumerate(("black", "white")): ax.add_patch(Rectangle((sx + i * 50000, sy), 50000, 0.012 * (y1 - y0), facecolor=c, edgecolor="black", lw=0.8))
for i, t in enumerate(("0", "50", "100")): ax.text(sx + i * 50000, sy - 0.012 * (y1 - y0), t, ha="center", va="top", fontsize=7)
ax.text(sx + 50000, sy + 0.022 * (y1 - y0), "km", ha="center", va="bottom", fontsize=7)
fig.legend(handles=[Patch(facecolor=c, edgecolor="#777777", label=l) for c, l in zip(COL, LBL)], loc="lower center", ncol=5, frameon=False, fontsize=9, title="Standardized mortality ratio", title_fontsize=10, handlelength=1.6)
save(fig, "Fig2")
Q = pd.read_csv(R + "기술분석/02_5분위_감소.csv"); Q["quintile"] = Q.quintile.astype(str)
fig, axs = plt.subplots(1, 3, figsize=(W_IN, 3.9)); fig.subplots_adjust(left=0.10, right=0.99, top=0.80, bottom=0.27, wspace=0.42)
for ax, sx, k, L in zip(axs, ("계", "남자", "여자"), ("all", "men", "women"), "ABC"):
    q = Q[(Q.sex == sx) & (Q.quintile != "all")].sort_values("quintile"); x = np.arange(1, 6)
    for per, c, dx, nm, mk in (("1113", BL, -.15, "2011–2013", "o"), ("2224", OR, .15, "2022–2024", "s")):
        r = q["rate_" + per]; d = q["deaths_" + per]; lo = r * np.exp(-1.96 / np.sqrt(d)); hi = r * np.exp(1.96 / np.sqrt(d))
        ax.errorbar(x + dx, r, yerr=[r - lo, hi - r], fmt=mk, color=c, mfc=c, ms=8, lw=2.2, capsize=3.5, label=nm)
    gp = N["gap_" + k]; letter(fig, ax, L, dx=0.02); ax.set_xticks(x); ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"]); ax.grid(axis="y", color="#DDDDDD", lw=.6)
axs[0].set_ylabel("Rate per 100,000 (95% CI)"); axs[1].set_xlabel("District quintile of 2011–2013 SMR (Q1 lowest, Q5 highest)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9); save(fig, "Fig3")
from matplotlib.lines import Line2D
C = pd.read_csv(R + "요약/모형별_계수.csv"); V = [("urban_population_share_xt", "Urban population\n(% of residents)"), ("general_recipient_rate_xt", "Livelihood recipients\n(% of residents)"), ("university_graduate_share_xt", "University graduates\n(% aged 6+)"), ("pop80_share_xt", "Population aged 80+\n(% of residents)")]
GC = {"구조": ("Structure", GR, "o"), "민감도": ("Sensitivity", PU, "s"), "연도제외": ("Leave-one-year-out", GY, "^"), "대안": ("Alternative specification", OR, "D")}
fig, ax = plt.subplots(figsize=(W_IN, 5.4)); fig.subplots_adjust(left=0.26, right=0.73, top=0.92, bottom=0.27)
for j, (v, lab) in enumerate(V):
    y0 = len(V) - j; c = C[C.variable == v]
    for k, (gk, (gl, col, mk)) in enumerate(GC.items()):
        z = c[c.group == gk]; yy = y0 - .34 + .13 * k
        for cr in (1, 0):
            zz = z[z.credible == cr]; ax.scatter(zz.irr, np.full(len(zz), yy), s=40, marker=mk, facecolors=col if cr else "white", edgecolors=col, linewidths=1.5, zorder=2)
    m = c[c.id == "MAIN"].iloc[0]; cr = int(m.credible)
    ax.errorbar(m.irr, y0 + .25, xerr=[[m.irr - m.irr_lo], [m.irr_hi - m.irr]], fmt="none", ecolor="black", lw=2, capsize=4, zorder=3)
    ax.scatter([m.irr], [y0 + .25], s=70, marker="D", facecolors="black" if cr else "white", edgecolors="black", linewidths=1.5, zorder=4)
    lab_txt = f"{m.irr:.3f} ({m.irr_lo:.3f}–{m.irr_hi:.3f})".replace("-", "−")
    ax.text(1.03, y0 + .25, lab_txt, va="center", ha="left", fontsize=8.5, transform=ax.get_yaxis_transform(), clip_on=False)
ax.axvline(1, color="0.4", ls="--", lw=1); ax.set_yticks([len(V) - j for j in range(len(V))]); ax.set_yticklabels([l for _, l in V]); ax.set_xlabel("IRR per decade per 1 SD higher district mean")
ax.text(1.03, 1.0, "Main model\nIRR (95% CrI)", va="bottom", ha="left", fontsize=8.5, fontweight="bold", transform=ax.transAxes, clip_on=False)
ax.set_ylim(.4, len(V) + .7); ax.grid(axis="x", color="#DDDDDD", lw=.6)
H = [Line2D([], [], marker="D", ls="-", color="black", mfc="black", ms=7, lw=2, label="Main model (95% CrI)")] + [Line2D([], [], marker=mk, ls="", color=col, mfc=col, ms=6, label=gl) for gl, col, mk in GC.values()] +\
    [Line2D([], [], marker="o", ls="", color="0.2", mfc="0.2", ms=6, label="Filled: 95% CrI excludes 1"), Line2D([], [], marker="o", ls="", color="0.2", mfc="white", ms=6, label="Open: 95% CrI includes 1")]
fig.legend(handles=H, frameon=False, fontsize=8.5, loc="lower center", ncol=3); save(fig, "Fig4")
for f in ("Fig1", "Fig2", "Fig3", "Fig4"):
    a = np.asarray(Image.open(OUT + f + ".png").convert("RGB"), dtype=float); s = (a.max(2) - a.min(2)) / 255; p = float((s > 0.10).mean() * 100)
    assert p >= 1, (f, p); print(f, "채도 픽셀 %.2f%%" % p, Image.open(OUT + f + ".tiff").mode)
