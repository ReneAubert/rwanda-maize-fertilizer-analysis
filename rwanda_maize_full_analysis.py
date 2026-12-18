"""
Full workflow for: Fertilizer coverage and maize yields across Rwandan districts
(NISR Seasonal Agricultural Survey 2025, 30 districts x 2 seasons, n = 60).

Usage:  python rwanda_maize_full_analysis.py [path/to/rwanda_sas2025_district_maize_panel.csv] [output_dir]
Needs:  numpy, pandas, scipy, matplotlib
Writes: table2_descriptives.csv, table3_pooled.csv, table4_differenced.csv,
        figure1_yield_vs_fertilizer_coverage.png, figure2_seasonal_change.png,
        diagnostics.txt  (everything else printed in Section 4 of the paper)
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = sys.argv[1] if len(sys.argv) > 1 else "rwanda_sas2025_district_maize_panel.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "diagnostics.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.write(s + "\n")


# ---------------------------------------------------------------- 1. data
df = pd.read_csv(CSV)
assert len(df) == 60 and df.district.nunique() == 30, "expected 30 districts x 2 seasons"

# variables (coverage, seed and pure stand in tens of percentage points)
df["ly"] = np.log(df.maize_yield_kg_ha)
df["F10"] = df.inorg_fert_farmers_pct / 10
df["FL10"] = df.inorg_fert_land_pct / 10
df["S10"] = df.improved_seed_farmers_pct / 10
df["IR"] = df.irrigated_share_pct
df["PS10"] = df.pure_stand_pct / 10
df["B"] = (df.season == "B").astype(float)
PROV = ["Kigali", "North", "West", "East"]  # South = reference
for p in PROV:
    df["p_" + p] = (df.province == p).astype(float)
PCOLS = ["p_" + p for p in PROV]
df["FxB"] = df.F10 * df.B

# data-integrity checks quoted in Section 3.2 (area-weighted yield vs national figures)
for s, nat in [("A", 1985), ("B", 1266)]:
    g = df[df.season == s]
    say(f"Season {s}: area-weighted mean yield = {np.average(g.maize_yield_kg_ha, weights=g.maize_harvested_ha):.0f} kg/ha (report: {nat})")


# ------------------------------------------------------- 2. estimators
def ols_cluster(X, y, cluster, w=None):
    """OLS/WLS with CR1 cluster-robust SEs; t(G-1) inference (Cameron & Miller, 2015)."""
    X = np.asarray(X, float); y = np.asarray(y, float); n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float) / np.mean(w)
    inv = np.linalg.inv(X.T @ (w[:, None] * X))
    b = inv @ X.T @ (w * y)
    e = y - X @ b
    cl = np.asarray(cluster); ids = np.unique(cl); G = len(ids)
    meat = np.zeros((k, k))
    for g in ids:
        i = cl == g
        s = X[i].T @ (w[i] * e[i])
        meat += np.outer(s, s)
    V = inv @ meat @ inv * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V)); t = b / se; p = 2 * stats.t.sf(abs(t), G - 1)
    tc = stats.t.ppf(.975, G - 1)
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * e ** 2) / np.sum(w * (y - ybar) ** 2)
    return dict(b=b, se=se, p=p, ci=np.c_[b - tc * se, b + tc * se], r2=r2, n=n, G=G)


def ols_hc(X, y, w=None):
    """OLS/WLS with HC1 and HC3 heteroskedasticity-robust SEs (one row per district)."""
    X = np.asarray(X, float); y = np.asarray(y, float); n, k = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float) / np.mean(w)
    inv = np.linalg.inv(X.T @ (w[:, None] * X))
    b = inv @ X.T @ (w * y); e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, inv, X * w[:, None])
    res = {}
    for name, adj in [("HC1", np.full(n, n / (n - k))), ("HC3", 1 / (1 - h) ** 2)]:
        Z = X * (w * e * np.sqrt(adj))[:, None]
        se = np.sqrt(np.diag(inv @ (Z.T @ Z) @ inv))
        res[name] = (se, 2 * stats.t.sf(abs(b / se), n - k))
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * e ** 2) / np.sum(w * (y - ybar) ** 2)
    return dict(b=b, HC1=res["HC1"], HC3=res["HC3"], r2=r2, n=n)


def design(d, cols):
    return np.column_stack([np.ones(len(d))] + [d[c] for c in cols]), ["const"] + cols


def show(label, r, names):
    say(f"\n{label} | N = {r['n']}" + (f" clusters = {r['G']}" if "G" in r else "") + f" R2 = {r['r2']:.3f}")
    for i, nm in enumerate(names):
        if "ci" in r:
            say(f"  {nm:10s} b={r['b'][i]:8.4f} se={r['se'][i]:7.4f} p={r['p'][i]:6.3f}  95%CI [{r['ci'][i][0]:.4f},{r['ci'][i][1]:.4f}]")
        else:
            say(f"  {nm:10s} b={r['b'][i]:8.4f} seHC1={r['HC1'][0][i]:.4f} pHC1={r['HC1'][1][i]:.3f} | seHC3={r['HC3'][0][i]:.4f} pHC3={r['HC3'][1][i]:.3f}")


# ---------------------------------------------- 3. Table 2: descriptives
V = ["maize_yield_kg_ha", "inorg_fert_farmers_pct", "inorg_fert_land_pct", "improved_seed_farmers_pct",
     "irrigated_share_pct", "pure_stand_pct", "maize_harvested_ha"]
rows = []
for v in V:
    row = {"variable": v}
    for s in "AB":
        g = df.loc[df.season == s, v]
        row[f"{s}_mean"], row[f"{s}_sd"], row[f"{s}_min"], row[f"{s}_max"] = g.mean(), g.std(), g.min(), g.max()
    rows.append(row)
t2 = pd.DataFrame(rows).round(2)
t2.to_csv(os.path.join(OUT, "table2_descriptives.csv"), index=False)
say("\nTABLE 2\n" + t2.to_string(index=False))
prov_means = df.groupby("province")[["maize_yield_kg_ha", "inorg_fert_farmers_pct"]].mean().round(1)
say("\nProvince means (both seasons)\n" + prov_means.to_string())

# ------------------------------------ 4. seasonal gap (Section 4.2)
a = df[df.season == "A"].set_index("district")
b = df[df.season == "B"].set_index("district")
t, p = stats.ttest_rel(a.maize_yield_kg_ha, b.maize_yield_kg_ha)
w_, pw = stats.wilcoxon(a.maize_yield_kg_ha, b.maize_yield_kg_ha)
lg = (np.log(a.maize_yield_kg_ha) - np.log(b.maize_yield_kg_ha)).mean()
say(f"\nSeasonal gap: mean diff = {(a.maize_yield_kg_ha - b.maize_yield_kg_ha).mean():.0f} kg/ha, "
    f"t(29) = {t:.2f}, p = {p:.2e}; Wilcoxon p = {pw:.2e}; A>B in {(a.maize_yield_kg_ha > b.maize_yield_kg_ha).sum()} of 30; "
    f"mean log gap = {lg:.3f} ({np.exp(lg) - 1:.0%})")

# -------------------------------------- 5. Spearman (Section 4.3)
say("\nSPEARMAN: yield vs variable, by season")
for s in "AB":
    g = df[df.season == s]
    for v in V[1:6]:
        r, pp = stats.spearmanr(g.maize_yield_kg_ha, g[v])
        say(f"  Season {s} {v:28s} rho = {r:6.3f}  p = {pp:6.3f}")

# --------------------------- 6. pooled models (Section 4.4, Table 3)
cl = df.district
CTRL = ["S10", "IR", "PS10"]
specs = {
    "M1": (["F10", "B"], None),
    "M2": (["F10"] + CTRL + ["B"], None),
    "M3": (["F10"] + CTRL + ["B"] + PCOLS, None),
    "M4": (["F10"] + CTRL + ["B"] + PCOLS, df.maize_harvested_ha),   # area-weighted
    "M5": (["FL10"] + CTRL + ["B"] + PCOLS, None),                  # land-share variant
    "M6": (["F10", "FxB"] + CTRL + ["B"] + PCOLS, None),            # season interaction (H2)
}
fits, t3 = {}, {}
for m, (cols, w) in specs.items():
    X, nm = design(df, cols)
    fits[m] = ols_cluster(X, df.ly, cl, w)
    show(m, fits[m], nm)
    t3[m] = {n_: f"{fits[m]['b'][i]:.3f} ({fits[m]['se'][i]:.3f}) [{fits[m]['p'][i]:.3f}]" for i, n_ in enumerate(nm)}
    t3[m]["R2"] = f"{fits[m]['r2']:.3f}"
pd.DataFrame(t3).fillna("").to_csv(os.path.join(OUT, "table3_pooled.csv"))
b1 = fits["M1"]["b"][1]; b3 = fits["M3"]["b"][1]
say(f"\nM1 coverage effect = {np.exp(b1) - 1:.1%} per 10 pp; M3 = {np.exp(b3) - 1:.1%}; M3 Season B = {np.exp(fits['M3']['b'][list(design(df, specs['M3'][0])[1]).index('B')]) - 1:.1%}")

# season-specific fits
for s in "AB":
    g = df[df.season == s].reset_index(drop=True)
    cols = ["F10"] + CTRL + PCOLS
    X, nm = design(g, cols)
    show(f"Season {s} separate", ols_cluster(X, g.ly, g.district), nm)

# --------- 7. leave-out sensitivity and VIF (Section 4.4)
for drop in [["Nyagatare"], ["Kirehe"], ["Nyagatare", "Kirehe"]]:
    g = df[~df.district.isin(drop)].reset_index(drop=True)
    X, nm = design(g, specs["M3"][0])
    r = ols_cluster(X, g.ly, g.district)
    say(f"\nDrop {drop}: F10 b={r['b'][1]:.4f} se={r['se'][1]:.4f} p={r['p'][1]:.3f} | S10 b={r['b'][2]:.4f} p={r['p'][2]:.3f}")

cols = specs["M3"][0]
Z = df[cols].values
say("")
for j, c in enumerate(cols):
    Xo = np.column_stack([np.ones(len(Z)), np.delete(Z, j, axis=1)])
    bb = np.linalg.lstsq(Xo, Z[:, j], rcond=None)[0]
    r2 = 1 - np.sum((Z[:, j] - Xo @ bb) ** 2) / np.sum((Z[:, j] - Z[:, j].mean()) ** 2)
    say(f"VIF {c:9s} {1 / (1 - r2):.2f}")

# --------------- 8. differenced models (Section 4.5, Table 4)
fd = pd.DataFrame({
    "dly": np.log(a.maize_yield_kg_ha) - np.log(b.maize_yield_kg_ha),
    "dF10": (a.inorg_fert_farmers_pct - b.inorg_fert_farmers_pct) / 10,
    "dFL10": (a.inorg_fert_land_pct - b.inorg_fert_land_pct) / 10,
    "dS10": (a.improved_seed_farmers_pct - b.improved_seed_farmers_pct) / 10,
    "dIR": a.irrigated_share_pct - b.irrigated_share_pct,
    "dPS10": (a.pure_stand_pct - b.pure_stand_pct) / 10,
    "w": (a.maize_harvested_ha + b.maize_harvested_ha) / 2})
DC = ["dS10", "dIR", "dPS10"]


def fd_fit(label, cols, data=fd):
    X, nm = design(data, cols)
    r = ols_hc(X, data.dly, None)
    show(label, r, nm)
    return r, nm


fd1, nm1 = fd_fit("FD1 coverage only, all districts", ["dF10"])
fd2, nm2 = fd_fit("FD2 coverage only, without Kirehe", ["dF10"], fd.drop("Kirehe"))
fd3, nm3 = fd_fit("FD3 full, all districts", ["dF10"] + DC)
fd4, nm4 = fd_fit("FD4 full, without Kirehe", ["dF10"] + DC, fd.drop("Kirehe"))
fd_fit("FD full, without Kirehe and Nyagatare", ["dF10"] + DC, fd.drop(["Kirehe", "Nyagatare"]))
t4 = {}
for lab, r, nm in [("(1) All", fd1, nm1), ("(2) No Kirehe", fd2, nm2), ("(3) All + controls", fd3, nm3), ("(4) No Kirehe + controls", fd4, nm4)]:
    t4[lab] = {n_: f"{r['b'][i]:.3f} ({r['HC1'][0][i]:.3f}) [{r['HC1'][1][i]:.3f}]" for i, n_ in enumerate(nm)}
    t4[lab]["n"] = r["n"]; t4[lab]["R2"] = f"{r['r2']:.3f}"
pd.DataFrame(t4).fillna("").to_csv(os.path.join(OUT, "table4_differenced.csv"))

# influence diagnostics for FD3 (Cook's distance)
X, _ = design(fd, ["dF10"] + DC)
H = X @ np.linalg.inv(X.T @ X) @ X.T
e = fd.dly.values - H @ fd.dly.values
k = X.shape[1]
cd = e ** 2 / (k * (e @ e / (len(e) - k))) * np.diag(H) / (1 - np.diag(H)) ** 2
say("\nCook's D (top 4):", sorted(zip(cd.round(3), fd.index), reverse=True)[:4])
say("Correlation of dF10 with dS10: %.2f" % fd.dF10.corr(fd.dS10))
rho, prho = stats.spearmanr(fd.dly, fd.dF10)
say(f"Spearman dly ~ dF10: rho = {rho:.3f}, p = {prho:.3f}")
say("Coverage lower in Season B in %d of 30 districts" % (fd.dF10 > 0).sum())

# --------------------------------------------------- 9. figures
BL, OR, INK, GR = "#2a78d6", "#eb6834", "#0b0b0b", "#d9d8d4"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#8a8985", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e"})
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
lab = {"A": ["Nyagatare", "Kirehe"], "B": ["Kirehe", "Ngoma", "Kicukiro"]}
for axx, (s, c, ttl) in zip(ax, [("A", BL, "Season A (Sept 2024 to Feb 2025)"), ("B", OR, "Season B (Mar to Jun 2025)")]):
    g = df[df.season == s]
    axx.scatter(g.inorg_fert_farmers_pct, g.maize_yield_kg_ha, s=18 + g.maize_harvested_ha / 220,
                color=c, alpha=.8, edgecolor="white", linewidth=1)
    bb = np.polyfit(g.inorg_fert_farmers_pct, g.maize_yield_kg_ha, 1)
    xs = np.linspace(20, 90, 10)
    axx.plot(xs, np.polyval(bb, xs), color=INK, lw=1.5)
    for _, r in g[g.district.isin(lab[s])].iterrows():
        axx.annotate(r.district, (r.inorg_fert_farmers_pct, r.maize_yield_kg_ha), xytext=(5, 5),
                     textcoords="offset points", fontsize=8.5, color="#52514e")
    axx.set_title(ttl, loc="left", fontsize=10.5, color=INK)
    axx.set_xlabel("Farmers applying inorganic fertilizer (%)"); axx.set_xlim(20, 92)
    axx.grid(axis="y", color=GR, lw=.6); axx.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Maize yield (kg/ha)"); ax[0].set_ylim(500, 3000)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figure1_yield_vs_fertilizer_coverage.png"), dpi=200); plt.close()

dx = a.inorg_fert_farmers_pct - b.inorg_fert_farmers_pct
dy = fd.dly
fig, axx = plt.subplots(figsize=(6.4, 4.6))
axx.scatter(dx, dy, s=30, color=BL, edgecolor="white", linewidth=1, zorder=3)
for mask, ls, lb in [(np.ones(30, bool), "-", "All 30 districts"), (dx.index != "Kirehe", "--", "Excluding Kirehe")]:
    bb = np.polyfit(dx[mask], dy[mask], 1)
    xs = np.linspace(-12, 32, 10)
    axx.plot(xs, np.polyval(bb, xs), color=INK if ls == "-" else OR, ls=ls, lw=1.6, label=lb)
for d in ["Kirehe", "Nyagatare", "Bugesera", "Ngoma"]:
    axx.annotate(d, (dx[d], dy[d]), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color="#52514e")
axx.set_xlabel("Season A minus Season B: farmers applying fertilizer (percentage points)")
axx.set_ylabel("Season A minus Season B: log maize yield")
axx.grid(color=GR, lw=.6); axx.spines[["top", "right"]].set_visible(False); axx.legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "figure2_seasonal_change.png"), dpi=200); plt.close()

LOG.close()
print("\nDone. Outputs written to", os.path.abspath(OUT))
