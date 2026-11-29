"""analyze.py - the pre-registered analysis (docs/preregistration.md).

Written BEFORE the experiment. Every number comes from the logged runs.

    python src/analyze.py --pilot-test    code test on the PILOT runs (split
                                          diag, discarded): every output is
                                          labelled and goes to results/pilot_test/
    python src/analyze.py                 the experiment (data/experiment_runs,
                                          run ids L2_* and L3_*): outputs to
                                          results/tables and results/figures

Level 2 (H1), mixed fields at 60 N
    primary outcome e_c (outcomes.py, D22); per-field contrast
    I_f = e_D - e_C - e_B + e_A.
    DECISION ANALYSIS (D22): I = mean of I_f over the complete fields, SE =
    SD(I_f) / sqrt(n), 95 % and 90 % confidence intervals with the t
    distribution (n - 1 df). This is the error term of the sample-size rule.
    The same on ln(e): interaction = ln(D A / (C B)).
    SESOI = 2 % of the Level 2 mean e of condition A.
    Decision: synergy if the upper 95 % limit of I < 0; antagonism if the lower
    95 % limit > 0; equivalence if the 90 % CI lies within +-SESOI; otherwise
    inconclusive.
    Main effects, same method: L_f = (e_B + e_D - e_A - e_C) / 2,
    P_f = (e_C + e_D - e_A - e_B) / 2 per field.
    REPORTED ALONGSIDE, not used for a decision: the mixed model
    e ~ L * P + (1 | field) (statsmodels MixedLM, REML, L and P coded 0 / 1,
    Wald intervals with normal quantiles). In a complete design its estimate
    of I equals the mean of I_f; its SE differs because a random intercept
    leaves the field-to-field variation of the L and P effects in the residual.
    If MixedLM cannot be fitted (all optimisers fail), ordinary least squares
    with a fixed effect per field is reported instead; the output says so.
Secondary outcomes (same model): E_progress, |along-track error|,
    |cross-track error|, true final goal error, mission time. Descriptive
    tables per condition: signed along / cross means, success within 1 m,
    metres in patches, statuses. Reference P1static: descriptive only.
Level 3 (H2), {sand, wet} x loads x the same 8 field geometries
    per (soil, load) cell: I_cell and its SE from the per-field contrasts of
    the cell (as in Level 2); x = mean measured TRUE slip in patches of the cell (mean over the
    runs of the 4 conditions that entered a patch). Weighted least squares of
    the SIGNED I_cell on x, weights 1 / SE^2; slope with 95 % CI (t).
    H2 supported if the slope CI excludes 0 AND sign(slope) = sign of the
    mean Level 3 I (unweighted mean of the cell estimates).
Fields with a missing run or with P_f <= 0 are excluded from the models and
listed. No outlier removal.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from logger import SPLIT_DIRS
from outcomes import CONDS, primary_outcome
from sim_core import ROOT

SESOI_FRACTION = 0.02
LP = {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (1, 1)}
REF = "P1static"
SECONDARY = [("E_progress", "E_progress [J/m]"), ("abs_along", "|along-track error| [m]"),
             ("abs_cross", "|cross-track error| [m]"), ("goal_err", "true final goal error [m]"),
             ("time_s", "mission time [s]")]
# fixed categorical order (never cycled): A, B, C, D, P1static
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", REF: "#ee7fac"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SOIL_COLORS = {"sand": "#257de0", "wet": "#f47230"}


# ------------------------------------------------------------------ loading
def cond_of(meta):
    return REF if meta["P"] == REF else meta["condition"]


def load_runs(data_dir: Path, prefix: str):
    out = []
    for p in sorted(data_dir.glob(prefix + "*.json")):
        m = json.load(open(p))
        if "outcome" in m:
            out.append(m)
    return out


def build_rows(metas, data_dir, level, cell_of):
    """One row per run with the primary and secondary outcomes.
    cell_of(meta) -> hashable cell key (Level 2: one cell)."""
    groups = {}
    for m in metas:
        groups.setdefault((cell_of(m), int(m["seed"])), {})[cond_of(m)] = m
    rows, excluded = [], []
    for (cell, seed), runs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        missing = [c for c in CONDS if c not in runs]
        prim = None
        if missing:
            excluded.append((cell, seed, f"missing runs {missing}"))
        else:
            prim = primary_outcome(runs, data_dir)
            if prim["excluded"]:
                excluded.append((cell, seed, f"P_f = {prim['P_f']:.3f} m <= 0"))
        for c, m in runs.items():
            o = m["outcome"]
            ok = prim is not None and not prim["excluded"]
            rows.append({
                "level": level, "cell": str(cell), "field": seed, "cond": c,
                "L": LP[c][0] if c in LP else 1, "P": LP[c][1] if c in LP else np.nan,
                "soil_mode": m["field_def"]["patch_soil_mode"], "drawbar_N": m["drawbar_N"],
                "run_id": m["run_id"], "status": o["status"],
                "field_ok": ok,
                "P_f": prim["P_f"] if prim else np.nan,
                "e": prim["e"][c] if ok and prim["e"][c] is not None else np.nan,
                "t_c": prim["t_c"][c] if ok and prim["t_c"][c] is not None else np.nan,
                "p_max": prim["p_max"][c] if prim else np.nan,
                "E_progress": o["E_progress"], "goal_err": o["true_goal_error_m"],
                "along": o["along_track_error_m"], "cross": o["cross_track_error_m"],
                "abs_along": abs(o["along_track_error_m"]), "abs_cross": abs(o["cross_track_error_m"]),
                "time_s": o["mission_time_s"], "success_1m": bool(o["success_true"]),
                "sand_m": o["true_path_in_patches_m"]["sand"], "wet_m": o["true_path_in_patches_m"]["wet"],
                "slip_patch": (np.nan if o["true_slip_mean_in_patches"] is None
                               else o["true_slip_mean_in_patches"]),
                "energy_J": o["energy_J"], "path_m": o["true_path_length_m"]})
    return pd.DataFrame(rows), excluded


# ------------------------------------------------------------------ models
def fit_lp(df, y):
    """Contrasts of outcome y on the 2 x 2 rows of the complete fields.
    Returns I, L_main, P_main from the per-field contrasts (t, n - 1 df: the
    decision analysis) and, under "mixed", the same three from the mixed model
    y ~ L * P + (1 | field) (reported alongside); None if < 2 fields."""
    d = df[df["cond"].isin(CONDS)].dropna(subset=[y]).copy()
    full = d.groupby("field")["cond"].nunique()
    d = d[d["field"].isin(full[full == 4].index)]
    n_f = d["field"].nunique()
    if n_f < 2:
        return None
    res, method = None, None
    for meth in ("lbfgs", "bfgs", "powell", "nm"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = smf.mixedlm(f"{y} ~ L * P", d, groups=d["field"]).fit(reml=True, method=[meth])
            if np.all(np.isfinite(r.bse_fe.to_numpy())) and np.all(np.isfinite(r.fe_params.to_numpy())):
                res, method = r, f"MixedLM REML ({meth})"
                break
        except Exception:
            continue
    names = ["Intercept", "L", "P", "L:P"]
    if res is not None:
        beta = res.fe_params[names].to_numpy()
        cov = res.cov_params().loc[names, names].to_numpy()
        var_field, var_res = float(res.cov_re.iloc[0, 0]), float(res.scale)
    else:                                        # pre-specified fallback
        r = smf.ols(f"{y} ~ L * P + C(field)", d).fit()
        beta = r.params[names].to_numpy()
        cov = r.cov_params().loc[names, names].to_numpy()
        method, var_field, var_res = "FALLBACK: OLS with field fixed effects", float("nan"), float(r.scale)

    def est(c):
        c = np.asarray(c, float)
        b, se = float(c @ beta), float(np.sqrt(c @ cov @ c))
        return {"est": b, "se": se, "ci95": (b - 1.959964 * se, b + 1.959964 * se),
                "ci90": (b - 1.644854 * se, b + 1.644854 * se)}
    w = d.pivot(index="field", columns="cond", values=y)
    i_f = (w["D"] - w["C"] - w["B"] + w["A"])

    def paired(v):
        v = v.to_numpy(float)
        b, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
        t95, t90 = stats.t.ppf(0.975, len(v) - 1), stats.t.ppf(0.95, len(v) - 1)
        return {"est": b, "se": se, "ci95": (b - t95 * se, b + t95 * se), "ci90": (b - t90 * se, b + t90 * se)}
    return {"y": y, "n_fields": n_f, "n_runs": len(d), "method": method,
            "I": paired(i_f), "L_main": paired((w["B"] + w["D"] - w["A"] - w["C"]) / 2.0),
            "P_main": paired((w["C"] + w["D"] - w["A"] - w["B"]) / 2.0),
            "mixed": {"I": est([0, 0, 0, 1]), "L_main": est([0, 1, 0, 0.5]), "P_main": est([0, 0, 1, 0.5])},
            "cond_means": {c: float(w[c].mean()) for c in CONDS},
            "I_f": i_f, "I_f_mean": float(i_f.mean()), "I_f_sd": float(i_f.std(ddof=1)),
            "var_field": var_field, "var_res": var_res}


def decide(I, sesoi):
    lo95, hi95 = I["ci95"]
    lo90, hi90 = I["ci90"]
    if hi95 < 0:
        return "SYNERGY (upper 95 % limit of I < 0)"
    if lo95 > 0:
        return "ANTAGONISM (lower 95 % limit of I > 0)"
    if lo90 > -sesoi and hi90 < sesoi:
        return "EQUIVALENCE (90 % CI within +-SESOI)"
    return "INCONCLUSIVE"


def fmt_est(e, d=3):
    return (f"{e['est']:+.{d}f} (SE {e['se']:.{d}f}; 95 % CI {e['ci95'][0]:+.{d}f} to {e['ci95'][1]:+.{d}f}; "
            f"90 % CI {e['ci90'][0]:+.{d}f} to {e['ci90'][1]:+.{d}f})")


# ------------------------------------------------------------------ figures
def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def fig_level2(df, fit, sesoi, path, tag):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    d = df[df["cond"].isin(CONDS) & df["field_ok"]]
    w = d.pivot(index="field", columns="cond", values="e")
    rng = np.random.default_rng(0)                       # jitter of the display only
    for k, c in enumerate(CONDS):
        a1.scatter(k + rng.uniform(-0.12, 0.12, len(w)), w[c], s=16, color=COLORS[c], alpha=0.55,
                   edgecolor="white", linewidth=0.6, zorder=2)
        a1.plot([k - 0.25, k + 0.25], [w[c].mean()] * 2, color=INK, linewidth=2, zorder=3)
        a1.annotate(f"{w[c].mean():.1f}", (k + 0.28, w[c].mean()), fontsize=9, color=INK, va="center")
    a1.set_xticks(range(4), [f"{c}\n(L{LP[c][0]}, P{LP[c][1]})" for c in CONDS])
    a1.set_xlim(-0.5, 3.8)
    a1.set_ylabel("e  [J per m of common progress]")
    a1.set_title("Primary outcome per field and condition (bar = mean)", fontsize=10, loc="left")
    style(a1)
    i_f = fit["I_f"].sort_values()
    a2.axhspan(-sesoi, sesoi, color="#efefef", zorder=0)
    a2.axhline(0, color=AXIS, linewidth=1)
    a2.scatter(range(len(i_f)), i_f.to_numpy(), s=22, color=COLORS["A"], edgecolor="white", linewidth=0.6,
               zorder=2)
    x_ci = len(i_f) + 0.8
    a2.plot([x_ci, x_ci], fit["I"]["ci95"], color=INK, linewidth=2, zorder=3)
    a2.scatter([x_ci], [fit["I"]["est"]], s=50, color=INK, zorder=4)
    a2.annotate(f"I = {fit['I']['est']:+.2f}\n95 % CI", (x_ci + 0.4, fit["I"]["est"]), fontsize=9, color=INK,
                va="center")
    a2.annotate("+-SESOI", (0, sesoi), xytext=(2, 3), textcoords="offset points", fontsize=8, color=INK2)
    a2.set_xlim(-1, len(i_f) + 4.5)
    a2.set_xticks([])
    a2.set_xlabel("fields, sorted by I_f")
    a2.set_ylabel("I_f = e_D - e_C - e_B + e_A  [J/m]")
    a2.set_title("Interaction contrast per field and model estimate", fontsize=10, loc="left")
    style(a2)
    fig.suptitle(tag + "Level 2: interaction of localisation and planner on the primary outcome",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def fig_level3(cells, wls, path, tag):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axhline(0, color=AXIS, linewidth=1)
    soils = list(dict.fromkeys(c["soil"] for c in cells))
    for k, s in enumerate(soils):
        cs = [c for c in cells if c["soil"] == s]
        col = SOIL_COLORS.get(s, list(COLORS.values())[k % 5])
        ax.errorbar([c["slip"] for c in cs], [c["I"] for c in cs],
                    yerr=[[c["I"] - c["lo95"] for c in cs], [c["hi95"] - c["I"] for c in cs]], fmt="o", color=col, markersize=7,
                    markeredgecolor="white", linewidth=1.5, capsize=0, label=str(s), zorder=3)
        for c in cs:
            ax.annotate(f"{c['load']:g} N", (c["slip"], c["I"]), xytext=(6, 5), textcoords="offset points",
                        fontsize=8, color=INK2)
    if wls is not None:
        xs = np.linspace(min(c["slip"] for c in cells), max(c["slip"] for c in cells), 50)
        ax.plot(xs, wls["intercept"] + wls["slope"] * xs, color=INK, linewidth=2, zorder=2)
    ax.set_xlabel("mean measured true slip in patches (cell)")
    ax.set_ylabel("I_cell  [J/m]  (bars: 95 % CI)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, title="patch soil", title_fontsize=9)
    ax.set_title(tag + "Level 3: interaction per (soil, load) cell against slip\n"
                 "line: weighted least squares (weights 1 / SE^2)", fontsize=10, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ reports
def report_level2(df, excluded, out, tag, P):
    P(f"\n{tag}LEVEL 2 (H1): {df['field'].nunique()} fields, {len(df)} runs "
      f"({', '.join(f'{c}: {int((df.cond == c).sum())}' for c in list(CONDS) + [REF])})")
    P(f"{tag}fields excluded from the models: {len(excluded)}" + "".join(f"\n{tag}  {e}" for e in excluded))
    st = df.groupby(["cond", "status"]).size().unstack(fill_value=0)
    P(f"{tag}run statuses per condition (left_field counts as a timeout = failure):")
    for line in st.to_string().splitlines():
        P(tag + "  " + line)
    fit = fit_lp(df, "e")
    if fit is None:
        P(f"{tag}fewer than 2 complete fields: no model")
        return None
    sesoi = SESOI_FRACTION * fit["cond_means"]["A"]
    P(f"{tag}PRIMARY outcome e [J/m]: {fit['n_fields']} complete fields, {fit['n_runs']} runs; decision analysis = "
      f"per-field contrasts, t with {fit['n_fields'] - 1} df")
    P(f"{tag}  condition means: " + ", ".join(f"{c} {v:.3f}" for c, v in fit["cond_means"].items()))
    P(f"{tag}  common progress P_f [m]: mean {df[df.field_ok].groupby('field').P_f.first().mean():.3f}, "
      f"min {df[df.field_ok].P_f.min():.3f}, max {df[df.field_ok].P_f.max():.3f}")
    P(f"{tag}  per-field I_f: mean {fit['I_f_mean']:+.4f}, SD {fit['I_f_sd']:.4f} (n - 1)")
    P(f"{tag}  I = {fmt_est(fit['I'])}")
    P(f"{tag}  SESOI = {100 * SESOI_FRACTION:g} % of the mean e of A = {sesoi:.4f} J/m")
    P(f"{tag}  DECISION: {decide(fit['I'], sesoi)}")
    P(f"{tag}  main effect of L (L1 - L0, averaged over P) = {fmt_est(fit['L_main'])}")
    P(f"{tag}  main effect of P (P1 - P0, averaged over L) = {fmt_est(fit['P_main'])}")
    P(f"{tag}  reported alongside, NOT used for the decision: {fit['method']}, var(field) {fit['var_field']:.4f}, "
      f"var(residual) {fit['var_res']:.4f}")
    for k, name in (("I", "I (L:P)"), ("L_main", "L main"), ("P_main", "P main")):
        P(f"{tag}    {name} = {fmt_est(fit['mixed'][k])}")
    d = df.copy()
    d["ln_e"] = np.log(d["e"])
    lf = fit_lp(d, "ln_e")
    P(f"{tag}  ln scale (per-field contrasts): ln(D A / (C B)) = {fmt_est(lf['I'], 5)}; "
      f"ratio D A / (C B) = {np.exp(lf['I']['est']):.5f} "
      f"(95 % CI {np.exp(lf['I']['ci95'][0]):.5f} to {np.exp(lf['I']['ci95'][1]):.5f})")
    def model_rows(f, y, label):
        return [{"outcome": y, "scale": label, "analysis": name, "n_fields": f["n_fields"],
                 **{f"mean_{c}": v for c, v in f["cond_means"].items()},
                 **{f"{k}_{q}": v for k in ("I", "L_main", "P_main")
                    for q, v in (("est", src[k]["est"]), ("se", src[k]["se"]), ("lo95", src[k]["ci95"][0]),
                                 ("hi95", src[k]["ci95"][1]), ("lo90", src[k]["ci90"][0]),
                                 ("hi90", src[k]["ci90"][1]))}}
                for name, src in (("per-field contrasts (decision)", f), (f["method"], f["mixed"]))]
    rows = model_rows(fit, "e", "J/m") + model_rows(lf, "ln_e", "ln(J/m)")
    P(f"{tag}SECONDARY outcomes (per-field contrasts; a field with an undefined value is left out; the mixed "
      f"model of each outcome is in level2_models.csv):")
    for y, label in SECONDARY:
        f2 = fit_lp(df, y)
        if f2 is None:
            P(f"{tag}  {label}: no model")
            continue
        P(f"{tag}  {label} ({f2['n_fields']} fields): means "
          + ", ".join(f"{c} {v:.3f}" for c, v in f2["cond_means"].items()))
        P(f"{tag}    I = {fmt_est(f2['I'])}")
        P(f"{tag}    L main = {fmt_est(f2['L_main'])}")
        P(f"{tag}    P main = {fmt_est(f2['P_main'])}")
        rows += model_rows(f2, y, label)
    pd.DataFrame(rows).to_csv(out / "level2_models.csv", index=False)
    desc = df.groupby("cond").agg(
        runs=("run_id", "size"), e_mean=("e", "mean"), e_n=("e", "count"), E_progress_mean=("E_progress", "mean"),
        goal_err_mean=("goal_err", "mean"), along_signed_mean=("along", "mean"),
        cross_signed_mean=("cross", "mean"), abs_along_mean=("abs_along", "mean"),
        abs_cross_mean=("abs_cross", "mean"), success_1m=("success_1m", "sum"), time_mean=("time_s", "mean"),
        sand_m_mean=("sand_m", "mean"), wet_m_mean=("wet_m", "mean"),
        not_success=("status", lambda s: int((s != "success").sum()))).reindex(list(CONDS) + [REF]).dropna(
        how="all")
    P(f"{tag}DESCRIPTIVE per condition (means over all runs; {REF} = reference, not part of the hypotheses; "
      f"its e uses the P_f of A-D and exists only where it reached P_f, count e_n):")
    for line in desc.to_string(float_format=lambda v: f"{v:.3f}").splitlines():
        P(tag + "  " + line)
    desc.to_csv(out / "level2_descriptive.csv")
    df.to_csv(out / "level2_runs.csv", index=False)
    fit["I_f"].rename("I_f").to_csv(out / "level2_I_per_field.csv")
    fig_level2(df, fit, sesoi, out / "level2_interaction.png", tag)
    P(f"{tag}written: level2_runs.csv, level2_I_per_field.csv, level2_models.csv, level2_descriptive.csv, "
      f"level2_interaction.png")
    return fit


def report_level3(df, excluded, out, tag, P):
    P(f"\n{tag}LEVEL 3 (H2): {df['cell'].nunique()} cells, {len(df)} runs")
    P(f"{tag}fields excluded from the models: {len(excluded)}" + "".join(f"\n{tag}  {e}" for e in excluded))
    cells = []
    P(f"{tag}{'cell':<22}{'fields':>7}{'not_succ':>9}{'slip':>8}{'I_cell':>10}{'SE':>9}{'lo95':>10}{'hi95':>10}   (per-field contrasts, t)")
    for cell, d in df.groupby("cell", sort=False):
        fit = fit_lp(d, "e")
        slip = float(d[d["cond"].isin(CONDS)]["slip_patch"].mean())
        ns = int((d["status"] != "success").sum())
        if fit is None:
            P(f"{tag}{cell:<22}{d['field'].nunique():>7}{ns:>9}{slip:>8.4f}   no model")
            continue
        c = {"cell": cell, "soil": d["soil_mode"].iloc[0], "load": float(d["drawbar_N"].iloc[0]),
             "n_fields": fit["n_fields"], "not_success": ns, "slip": slip, "I": fit["I"]["est"],
             "se": fit["I"]["se"], "lo95": fit["I"]["ci95"][0], "hi95": fit["I"]["ci95"][1],
             "mixed_I": fit["mixed"]["I"]["est"], "mixed_se": fit["mixed"]["I"]["se"],
             "mixed_method": fit["method"], **{f"mean_{k}": v for k, v in fit["cond_means"].items()}}
        cells.append(c)
        P(f"{tag}{cell:<22}{c['n_fields']:>7}{ns:>9}{slip:>8.4f}{c['I']:>+10.3f}{c['se']:>9.3f}"
          f"{c['lo95']:>+10.3f}{c['hi95']:>+10.3f}")
    pd.DataFrame(cells).to_csv(out / "level3_cells.csv", index=False)
    df.to_csv(out / "level3_runs.csv", index=False)
    wls = None
    ok = [c for c in cells if np.isfinite(c["slip"]) and c["se"] > 0]
    if len(ok) >= 3:
        x = np.array([c["slip"] for c in ok])
        y = np.array([c["I"] for c in ok])
        r = sm.WLS(y, sm.add_constant(x), weights=1.0 / np.array([c["se"] for c in ok]) ** 2).fit()
        lo, hi = r.conf_int(alpha=0.05)[1]
        mean_i = float(np.mean(y))
        wls = {"intercept": float(r.params[0]), "slope": float(r.params[1]), "slope_se": float(r.bse[1]),
               "slope_lo95": float(lo), "slope_hi95": float(hi), "df": int(r.df_resid),
               "mean_I_level3": mean_i, "n_cells": len(ok)}
        excl0 = lo > 0 or hi < 0
        same = np.sign(r.params[1]) == np.sign(mean_i)
        wls["H2_supported"] = bool(excl0 and same)
        P(f"{tag}H2 regression of the SIGNED I_cell on slip, weights 1 / SE^2, {len(ok)} cells: slope "
          f"{wls['slope']:+.3f} J/m per unit slip (SE {wls['slope_se']:.3f}; 95 % CI {lo:+.3f} to {hi:+.3f}, "
          f"t with {wls['df']} df), intercept {wls['intercept']:+.3f}")
        P(f"{tag}  mean Level 3 I (unweighted mean of the cell estimates) = {mean_i:+.4f}; slope CI excludes 0: "
          f"{excl0}; sign(slope) = sign(mean I): {bool(same)}; H2 SUPPORTED: {wls['H2_supported']}")
        pd.DataFrame([wls]).to_csv(out / "level3_h2_regression.csv", index=False)
    else:
        P(f"{tag}H2 regression: fewer than 3 usable cells - not computed")
    if cells:
        fig_level3(ok, wls, out / "level3_h2.png", tag)
    P(f"{tag}written: level3_runs.csv, level3_cells.csv, level3_h2_regression.csv, level3_h2.png")
    return cells, wls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot-test", action="store_true")
    a = ap.parse_args()
    buf = io.StringIO()

    def P(s=""):
        print(s)
        buf.write(s + "\n")

    if a.pilot_test:
        tag = "[PILOT - DISCARDED - CODE TEST] "
        out = ROOT / "results" / "pilot_test"
        out.mkdir(parents=True, exist_ok=True)
        data = SPLIT_DIRS["diag"]
        metas = load_runs(data, "pilot_")
        P(f"{tag}analyze.py code test on the {len(metas)} pilot runs (split diag). These runs are DISCARDED; "
          f"no number below is a result.")
        # stand-in for the reference: the D runs relabelled, ONLY to execute the P1static code path
        ref = [dict(m, P=REF, condition=f"L1_{REF}") for m in metas if m["condition"] == "D"]
        P(f"{tag}stand-in for {REF}: the {len(ref)} pilot D runs relabelled (the pilot has no {REF} runs)")
        df2, ex2 = build_rows(metas + ref, data, "pilot", lambda m: "pilot")
        report_level2(df2, ex2, out, tag, P)
        # stand-in for Level 3: the pilot fields grouped into artificial cells of 2 fields
        seeds = sorted({int(m["seed"]) for m in metas})
        grp = {s: k // 2 for k, s in enumerate(seeds)}
        P(f"\n{tag}stand-in for Level 3: ARTIFICIAL cells of 2 pilot fields each {grp} (the pilot has no "
          f"Level 3 runs); only to execute the code path")
        df3, ex3 = build_rows(metas, data, "pilot", lambda m: f"pseudo_cell_{grp[int(m['seed'])]}")
        report_level3(df3, ex3, out, tag, P)
        (out / "analysis_report.txt").write_text(buf.getvalue())
        P(f"{tag}report: results/pilot_test/analysis_report.txt")
        return 0

    data = SPLIT_DIRS["experiment"]
    tables, figs = ROOT / "results" / "tables", ROOT / "results" / "figures"
    work = ROOT / "results" / "tables" / "experiment"
    work.mkdir(parents=True, exist_ok=True)
    P("ANALYSIS OF THE EXPERIMENT (docs/preregistration.md)")
    df2, ex2 = build_rows(load_runs(data, "L2_"), data, "L2", lambda m: "L2")
    report_level2(df2, ex2, work, "", P)
    df3, ex3 = build_rows(load_runs(data, "L3_"), data, "L3",
                          lambda m: f"{m['field_def']['patch_soil_mode']}_{m['drawbar_N']:g}N")
    report_level3(df3, ex3, work, "", P)
    for f in work.glob("*.png"):
        f.replace(figs / f.name)
    (tables / "experiment" / "analysis_report.txt").write_text(buf.getvalue())
    P("tables: results/tables/experiment/, figures: results/figures/level2_interaction.png, level3_h2.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
