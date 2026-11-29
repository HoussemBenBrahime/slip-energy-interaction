"""train_slip.py - Step 4b: train, select and freeze the slip estimator.

Settings: configs/estimator.yaml. Data: data/training_runs/ only.

What it does
------------
1. Splits the training runs BY RUN (never by row): per group 70 % train,
   10 % validation, 20 % test (fixed seeded shuffle) and three
   leave-one-soil-out (LOSO) folds on the uniform-soil runs. The run-id lists
   are saved to models/split_<version>.json.
2. Trains one MLP per candidate window on the in-distribution train runs and
   picks the window with the lowest VALIDATION NLL. Test runs are never used
   for any choice.
3. Fits the ridge baseline on the same windowed inputs (alpha chosen on
   validation MSE).
4. Trains the three LOSO models (MLP + ridge) with the chosen window.
5. Freezes: models/slip_mlp_<version>.pt + .json (the estimator used by later
   steps) and models/slip_<version>_aux.pt (ridge baselines and LOSO models,
   needed only by verify_step4b.py).

Refuses to run on a dirty git tree (the frozen model records the commit).

Usage:  python src/train_slip.py
        python src/train_slip.py --allow-dirty --out <dir>     (smoke test)
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gen_training import load_training_config, build_run_list
from logger import SPLIT_DIRS, _git
from sim_core import ROOT
from slip_estimator import (MODELS_DIR, RAW_COLUMNS, INPUT_NAMES, N_BASE, SlipMLP,
                            base_features, gaussian_nll, load_estimator_config,
                            make_windows, sha256_of_list, slip_labels, window_len)

TRAIN_DIR = SPLIT_DIRS["training"]
STEADY_AFTER_S = 0.5      # evaluation only: "steady" = this long after a command change


# ====================================================================== data
def run_table():
    """All runs available to the estimator: DataFrame(run_id, group, soil,
    field, drawbar_N, source). source = "step" (the 150 step-command runs of
    gen_training.py) or "cl" (closed-loop-style runs of gen_training_cl.py,
    set given by data.cl_set in configs/estimator.yaml; purpose asserted)."""
    import gen_training_cl
    rows = []
    runs = [dict(r, source="step") for r in build_run_list(load_training_config())]
    data_cfg = load_estimator_config().get("data") or {}
    if data_cfg.get("cl_set"):
        cl_cfg = gen_training_cl.load_cl_config()
        purpose = cl_cfg["sets"][data_cfg["cl_set"]]["purpose"]
        assert purpose == "mlp_train_cl", "only the closed-loop TRAIN set may be used"
        runs += [dict(r, source="cl") for r in
                 gen_training_cl.build_run_list(cl_cfg, (data_cfg["cl_set"],))]
    for run in runs:
        meta = json.load(open(TRAIN_DIR / f"{run['run_id']}.json"))
        assert meta["split"] == "training" and meta["finished_normally"]
        if run["source"] == "cl":
            assert meta["purpose"] == "mlp_train_cl", f"{run['run_id']}: wrong purpose"
        rows.append({"run_id": run["run_id"], "group": run["group"], "soil": run["soil"],
                     "field": run["field"], "drawbar_N": meta["drawbar_N"],
                     "source": run["source"]})
    return pd.DataFrame(rows)


def edge_distance(df, meta_path):
    """Distance of the chassis to the nearest terrain edge [m] for every row
    (true position; used only to drop TRAINING LABELS near the edge, D15)."""
    size = json.load(open(meta_path))["terrain_size"]
    return np.minimum(size[0] / 2 - df.true_x.abs().to_numpy(),
                      size[1] / 2 - df.true_y.abs().to_numpy())


class RunCache:
    """Loads each run once: sensor inputs (N, 9), labels (N, 2) and, for
    evaluation only, time since the last command change and the true soil."""

    def __init__(self, label_cfg, folder=TRAIN_DIR, edge_min_m=None):
        """edge_min_m (D15, training only): labels of rows where the chassis is
        closer than this to the terrain edge are set to NaN, so these rows are
        never used as training / validation samples. None = no exclusion
        (evaluation scripts)."""
        self.label_cfg, self.folder, self._c = label_cfg, folder, {}
        self.edge_min_m = edge_min_m

    def get(self, run_id):
        if run_id not in self._c:
            df = pd.read_parquet(self.folder / f"{run_id}.parquet")
            cmd = df[["cmd_w_left", "cmd_w_right"]].to_numpy()
            change = np.ones(len(df), dtype=bool)
            change[1:] = np.any(cmd[1:] != cmd[:-1], axis=1)
            idx = np.arange(len(df))
            last = np.maximum.accumulate(np.where(change, idx, 0))
            y = slip_labels(df, self.label_cfg)                  # labels (true slip)
            n_edge = 0
            if self.edge_min_m is not None:
                near = edge_distance(df, self.folder / f"{run_id}.json") < self.edge_min_m
                n_edge = int((near & np.isfinite(y).all(axis=1)).sum())
                y[near] = np.nan
            self._c[run_id] = {
                "base": base_features(df),                       # sensors only
                "y": y,
                "n_rows": len(df), "n_edge_excluded": n_edge,
                "t": df["t"].to_numpy(),
                "since_change_s": (idx - last) / 100.0,
                "true_soil": df["true_soil"].to_numpy(),
            }
        return self._c[run_id]

    def dataset(self, run_ids, n, with_meta=False):
        """Windowed samples of the given runs. X (M, n*9) raw inputs, Y (M, 2)
        labels; only rows with a usable label. meta (evaluation only):
        run_id, t, steady flag, true soil of every sample."""
        X, Y, M = [], [], []
        for rid in run_ids:
            r = self.get(rid)
            y = r["y"][n - 1:]
            ok = np.isfinite(y).all(axis=1)
            X.append(make_windows(r["base"], n)[ok])
            Y.append(y[ok])
            if with_meta:
                M.append(pd.DataFrame({
                    "run_id": rid, "t": r["t"][n - 1:][ok],
                    "steady": r["since_change_s"][n - 1:][ok] >= STEADY_AFTER_S,
                    "true_soil": r["true_soil"][n - 1:][ok]}))
        X, Y = np.concatenate(X), np.concatenate(Y)
        return (X, Y, pd.concat(M, ignore_index=True)) if with_meta else (X, Y)


def make_splits(table, scfg, base_split=None):
    """Run-id lists, by run. In-distribution: per group train/val/test.
    LOSO: per held-out uniform soil, train/val on the other two soils.
    base_split (v2): the in-distribution lists of an earlier version are kept
    unchanged and the per-group rule is applied to the remaining (new) runs."""
    rng = np.random.default_rng(int(scfg["seed"]))
    indist = {"train": [], "val": [], "test": []}
    if base_split is not None:
        indist = {k: list(base_split["indist"][k]) for k in indist}
        known = set(indist["train"] + indist["val"] + indist["test"])
        assert known <= set(table.run_id), "base split contains unknown runs"
        new_table = table[~table.run_id.isin(known)]
    else:
        new_table = table
    for group, g in new_table.groupby("group", sort=False):
        ids = list(g.run_id)
        rng.shuffle(ids)
        n_tr = int(round(float(scfg["train_frac"]) * len(ids)))
        n_va = int(round(float(scfg["val_frac"]) * len(ids)))
        indist["train"] += ids[:n_tr]
        indist["val"] += ids[n_tr:n_tr + n_va]
        indist["test"] += ids[n_tr + n_va:]
    uniform = table[table.soil.notna()]
    loso = {}
    for held in uniform.soil.unique():
        ids = list(uniform[uniform.soil != held].run_id)
        rng.shuffle(ids)
        n_va = int(round(float(scfg["loso_val_frac"]) * len(ids)))
        loso[held] = {"train": ids[n_va:], "val": ids[:n_va],
                      "test": list(uniform[uniform.soil == held].run_id)}
    return {"indist": indist, "loso": loso}


# ====================================================================== models
def norm_stats(X):
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def train_mlp(Xtr, Ytr, Xva, Yva, mcfg, label=""):
    """Train one MLP with early stopping on validation NLL. Normalisation
    statistics come from Xtr (training runs) only."""
    torch.manual_seed(int(mcfg["torch_seed"]))
    gen = torch.Generator().manual_seed(int(mcfg["torch_seed"]))
    mean, std = norm_stats(Xtr)
    xt = torch.from_numpy((Xtr - mean) / std)
    yt = torch.from_numpy(Ytr)
    xv = torch.from_numpy((Xva - mean) / std)
    yv = torch.from_numpy(Yva)
    model = SlipMLP(Xtr.shape[1], mcfg["hidden"], mcfg["logvar_clamp"])
    opt = torch.optim.Adam(model.parameters(), lr=float(mcfg["lr"]))
    bs, patience = int(mcfg["batch"]), int(mcfg["patience"])
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    t0 = time.time()
    for epoch in range(1, int(mcfg["max_epochs"]) + 1):
        model.train()
        perm = torch.randperm(len(xt), generator=gen)
        for i in range(0, len(xt), bs):
            j = perm[i:i + bs]
            mu, logvar = model(xt[j])
            loss = gaussian_nll(mu, logvar, yt[j]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            mu, logvar = model(xv)
            val = float(gaussian_nll(mu, logvar, yv).mean())
        if val < best - 1e-6:
            best, best_epoch, bad = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_mae = float((model(xv)[0] - yv).abs().mean())
    print(f"  MLP {label}: train {len(xt)} / val {len(xv)} samples, best epoch {best_epoch} "
          f"of {epoch}, val NLL {best:.4f}, val MAE {val_mae:.4f}, {time.time() - t0:.0f} s",
          flush=True)
    return {"model": model, "mean": mean, "std": std, "val_nll": best, "val_mae": val_mae,
            "best_epoch": best_epoch, "epochs_run": epoch}


def fit_ridge(Xtr, Ytr, Xva, Yva, mean, std, alphas, label=""):
    """Ridge regression on the normalised windowed inputs (closed form).
    Penalty alpha * N; alpha chosen on validation MSE."""
    d = Xtr.shape[1]
    A, B = np.zeros((d, d)), np.zeros((d, 2))
    ybar = Ytr.mean(axis=0, dtype=np.float64)
    for i in range(0, len(Xtr), 50000):
        x = ((Xtr[i:i + 50000] - mean) / std).astype(np.float64)
        A += x.T @ x
        B += x.T @ (Ytr[i:i + 50000].astype(np.float64) - ybar)
    xv = ((Xva - mean) / std).astype(np.float64)
    best = None
    for alpha in alphas:
        W = np.linalg.solve(A + float(alpha) * len(Xtr) * np.eye(d), B)
        mse = float(np.mean((xv @ W + ybar - Yva) ** 2))
        if best is None or mse < best["val_mse"]:
            best = {"W": W, "b": ybar, "alpha": float(alpha), "val_mse": mse}
    best["val_mae"] = float(np.mean(np.abs(xv @ best["W"] + best["b"] - Yva)))
    print(f"  ridge {label}: alpha {best['alpha']:g}, val MSE {best['val_mse']:.5f}, "
          f"val MAE {best['val_mae']:.4f}", flush=True)
    return best


def ridge_tensors(r):
    return {"W": torch.from_numpy(r["W"]), "b": torch.from_numpy(r["b"]),
            "alpha": r["alpha"], "val_mse": r["val_mse"], "val_mae": r["val_mae"]}


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--allow-dirty", action="store_true", help="smoke test only")
    ap.add_argument("--out", default=None, help="output folder (default: models/)")
    args = ap.parse_args()

    cfg = load_estimator_config()
    version = cfg["version"]
    commit, status = _git("rev-parse", "HEAD"), _git("status", "--porcelain")
    dirty = status != ""
    if (dirty or commit == "unknown") and not args.allow_dirty:
        print(f"train_slip refuses to run: git working tree is dirty. Commit first.\n{status}")
        return 1
    out_dir = Path(args.out) if args.out else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg["mlp"]["torch_threads"]))
    wall0 = time.time()

    table = run_table()
    base_path = (cfg.get("data") or {}).get("base_split")
    base_split = json.load(open(ROOT / base_path)) if base_path else None
    splits = make_splits(table, cfg["splits"], base_split)
    ind = splits["indist"]
    assert not (set(ind["train"]) & set(ind["val"])) and not (set(ind["train"]) & set(ind["test"])) \
        and not (set(ind["val"]) & set(ind["test"]))
    json.dump({"version": version, "split_seed": int(cfg["splits"]["seed"]),
               "base_split": base_path, "n_runs_by_source": table.source.value_counts().to_dict(),
               "indist": ind, "loso": splits["loso"]},
              open(out_dir / f"split_{version}.json", "w"), indent=1)
    print(f"runs: {len(table)} total ({table.source.value_counts().to_dict()}); "
          f"in-distribution train/val/test = "
          f"{len(ind['train'])}/{len(ind['val'])}/{len(ind['test'])}", flush=True)

    edge_min = float(cfg["labels"]["edge_min_m"])
    cache = RunCache(cfg["labels"], edge_min_m=edge_min)
    # D15: rows closer than edge_min_m to the terrain edge are not used as labels
    print(f"rows excluded from the labels (chassis closer than {edge_min:g} m to the terrain "
          f"edge, D15), per run set:")
    for name, ids in (("in-distribution train", ind["train"]), ("in-distribution validation", ind["val"])) \
            + tuple((f"LOSO '{h}' {k}", f[k]) for h, f in splits["loso"].items() for k in ("train", "val")):
        rs = [(rid, cache.get(rid)) for rid in ids]
        hit = {rid: r["n_edge_excluded"] for rid, r in rs if r["n_edge_excluded"]}
        print(f"  {name:<28}{len(ids):>4} runs, {sum(r['n_rows'] for _, r in rs):>8} rows, "
              f"excluded {sum(hit.values()):>5}  {hit if hit else ''}", flush=True)
    print("  (test runs are not loaded here; evaluation scripts do not exclude rows)", flush=True)

    # ---- 1. window selection on validation NLL
    print("window search (in-distribution train -> validation NLL):", flush=True)
    search, fits = {}, {}
    for w in cfg["window_candidates_s"]:
        n = window_len(w)
        Xtr, Ytr = cache.dataset(ind["train"], n)
        Xva, Yva = cache.dataset(ind["val"], n)
        fit = train_mlp(Xtr, Ytr, Xva, Yva, cfg["mlp"], label=f"window {w} s")
        search[str(w)] = {"val_nll": fit["val_nll"], "val_mae": fit["val_mae"],
                          "best_epoch": fit["best_epoch"], "n_train": len(Xtr), "n_val": len(Xva)}
        fits[w] = fit
        del Xtr, Ytr, Xva, Yva
    window_s = min(fits, key=lambda w: fits[w]["val_nll"])
    n = window_len(window_s)
    best = fits[window_s]
    print(f"chosen window: {window_s} s ({n} samples, {n * N_BASE} inputs) by validation NLL",
          flush=True)

    # ---- 2. ridge baseline, same inputs and normalisation
    Xtr, Ytr = cache.dataset(ind["train"], n)
    Xva, Yva = cache.dataset(ind["val"], n)
    ridge = fit_ridge(Xtr, Ytr, Xva, Yva, best["mean"], best["std"], cfg["ridge_alphas"],
                      label="in-distribution")
    del Xtr, Ytr, Xva, Yva

    # ---- 3. leave-one-soil-out folds (uniform-soil runs only)
    aux = {"window_s": float(window_s), "ridge_indist": ridge_tensors(ridge), "loso": {}}
    for held, fold in splits["loso"].items():
        print(f"LOSO fold, held-out soil '{held}' (train {len(fold['train'])} runs, "
              f"val {len(fold['val'])}, test {len(fold['test'])}):", flush=True)
        Xtr, Ytr = cache.dataset(fold["train"], n)
        Xva, Yva = cache.dataset(fold["val"], n)
        f = train_mlp(Xtr, Ytr, Xva, Yva, cfg["mlp"], label=f"LOSO {held}")
        r = fit_ridge(Xtr, Ytr, Xva, Yva, f["mean"], f["std"], cfg["ridge_alphas"],
                      label=f"LOSO {held}")
        aux["loso"][held] = {"state": f["model"].state_dict(), "mean": torch.from_numpy(f["mean"]),
                             "std": torch.from_numpy(f["std"]), "val_nll": f["val_nll"],
                             "best_epoch": f["best_epoch"], "ridge": ridge_tensors(r)}
        del Xtr, Ytr, Xva, Yva

    # ---- 4. freeze
    model = best["model"]
    torch.save(model.state_dict(), out_dir / f"slip_mlp_{version}.pt")
    torch.save(aux, out_dir / f"slip_{version}_aux.pt")
    # reference outputs for the reload check
    ref_x = best["mean"] + best["std"] * np.random.default_rng(0).standard_normal(
        (4, n * N_BASE)).astype(np.float32)
    with torch.no_grad():
        mu, logvar = model(torch.from_numpy((ref_x - best["mean"]) / best["std"]))
    # test metrics of the frozen model: computed once, after every choice is made
    Xte, Yte = cache.dataset(ind["test"], n)
    with torch.no_grad():
        mte, lte = model(torch.from_numpy((Xte - best["mean"]) / best["std"]))
        yte = torch.from_numpy(Yte)
        test_metrics = {"mae": float((mte - yte).abs().mean()),
                        "rmse": float(((mte - yte) ** 2).mean().sqrt()),
                        "nll": float(gaussian_nll(mte, lte, yte).mean()), "n": len(Xte)}
    info = {
        "version": version, "window_s": float(window_s), "window_samples": n,
        "rate_hz": 100.0, "raw_columns": RAW_COLUMNS, "input_names": INPUT_NAMES,
        "input_layout": "window flattened oldest -> newest, 9 inputs per sample",
        "outputs": ["lambda_L", "lambda_R", "logvar_L", "logvar_R"],
        "hidden": list(cfg["mlp"]["hidden"]), "activation": cfg["mlp"]["activation"],
        "logvar_clamp": [float(v) for v in cfg["mlp"]["logvar_clamp"]],
        "labels": cfg["labels"],
        "norm_mean": best["mean"].tolist(), "norm_std": best["std"].tolist(),
        "metrics": {"window_search": search, "chosen_by": "validation NLL",
                    "val_nll": best["val_nll"], "val_mae": best["val_mae"],
                    "best_epoch": best["best_epoch"],
                    "test_indist_pooled": test_metrics,
                    "ridge_indist": {"alpha": ridge["alpha"], "val_mae": ridge["val_mae"]},
                    "loso_val_nll": {h: aux["loso"][h]["val_nll"] for h in aux["loso"]}},
        "split_file": f"split_{version}.json",
        "train_run_ids_sha256": sha256_of_list(ind["train"]),
        "n_train_runs": len(ind["train"]),
        "git_commit": commit, "git_dirty": dirty,
        "torch_version": torch.__version__,
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference_check": {"input": "norm_mean + norm_std * default_rng(0).standard_normal((4, n_in))",
                            "mu": mu.tolist(), "var": torch.exp(logvar).tolist()},
    }
    json.dump(info, open(out_dir / f"slip_mlp_{version}.json", "w"), indent=1)
    print(f"SUMMARY: frozen {out_dir / f'slip_mlp_{version}.pt'} | window {window_s} s | "
          f"val NLL {best['val_nll']:.4f} | val MAE {best['val_mae']:.4f} | "
          f"test MAE {test_metrics['mae']:.4f} (pooled, {test_metrics['n']} samples) | "
          f"git {commit[:10]} dirty={dirty} | {time.time() - wall0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
