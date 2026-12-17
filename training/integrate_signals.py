"""Day 4 (Member A): integrate the four signals into ONE feature matrix, check the data, make the first plots.

    python -m training.integrate_signals \
        --labels training/labels_split.csv \
        --ars features/ars_scores.csv --deviation features/deviation_scores.csv \
        --consistency features/consistency_scores.csv --causal features/causal_scores.csv \
        --output training/split_matrix.csv

What it does
  1. Reads the label table (sample_id, step_id, problem_id, split, label, verified, ...) and the four signal files
     (each: sample_id, step_id, <signal column>). Keys must be unique in every file.
  2. Merges them on (sample_id, step_id) with strict one-to-one checks.
  3. Keeps only COMPLETE trajectories: every step must have all four signals. (The schema needs steps 0..n-1
     with no gaps, and a half-scored trajectory would silently bias the matrix.) Reports what was dropped and why.
  4. Data-quality checks -> PASS / WARN / FAIL, written to a JSON report (exit code 1 on any FAIL).
  5. Exploratory diagnostics on TRAIN + VAL, VERIFIED steps only (the test split is never evaluated here):
     per-signal AUROC with trajectory-bootstrap CI, step-index baseline, position-controlled AUROC, correlations.
  6. Plots: signal distributions by label, correlation matrix.
Outputs: the matrix CSV (all splits, all four signals), artifacts/day4_report.json, evaluation/day4/*.png
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features.schema import (KEY_COLUMNS, SIGNAL_COLUMNS, TARGET_COLUMN, GROUP_COLUMN, SPLIT_COLUMN,
                             VERIFIED_COLUMN)
from features.validate_schema import validate_matrix

LABEL_COLS = KEY_COLUMNS + [GROUP_COLUMN, SPLIT_COLUMN, TARGET_COLUMN, VERIFIED_COLUMN]
OPTIONAL_COLS = ["source", "after_error", "subset"]


# ----------------------------------------------------------------------------- reading
def read_signal(path: str, col: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    need = KEY_COLUMNS + [col]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path}: missing column(s) {miss}; found {list(df.columns)}")
    df = df[need].copy()
    df["sample_id"] = df["sample_id"].astype(str)
    df["step_id"] = pd.to_numeric(df["step_id"], errors="raise").astype(int)
    if df.duplicated(KEY_COLUMNS).any():
        n = int(df.duplicated(KEY_COLUMNS).sum())
        raise ValueError(f"{path}: {n} duplicate (sample_id, step_id) rows. Aggregate the trial logs again.")
    return df


def read_labels(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    miss = [c for c in LABEL_COLS if c not in df.columns]
    if miss:
        raise ValueError(f"{path}: missing column(s) {miss}. Build it with training.build_labels.")
    df["sample_id"] = df["sample_id"].astype(str)
    if df.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"{path}: duplicate (sample_id, step_id) rows.")
    return df[LABEL_COLS + [c for c in OPTIONAL_COLS if c in df.columns]].copy()


# ----------------------------------------------------------------------------- integration
def integrate(labels: pd.DataFrame, signals: dict) -> tuple[pd.DataFrame, dict]:
    """labels + {signal_name: df} -> (matrix of COMPLETE trajectories, coverage report)."""
    m = labels.copy()
    cov = {"label_rows": int(len(m)), "label_trajectories": int(m["sample_id"].nunique()), "signals": {}}
    for name, df in signals.items():
        extra = len(df.merge(labels[KEY_COLUMNS], on=KEY_COLUMNS, how="left", indicator=True)
                    .query("_merge == 'left_only'"))
        m = m.merge(df, on=KEY_COLUMNS, how="left", validate="one_to_one")
        has = m[name].notna()
        per_traj = has.groupby(m["sample_id"]).all()
        cov["signals"][name] = {"signal_rows": int(len(df)), "rows_matched_to_labels": int(has.sum()),
                                "rows_not_in_labels": int(extra),
                                "label_rows_without_value": int((~has).sum()),
                                "trajectories_fully_covered": int(per_traj.sum())}
    sig = list(signals)
    ok_row = m[sig].notna().all(axis=1) & np.isfinite(m[sig].astype(float)).all(axis=1)
    ok_traj = ok_row.groupby(m["sample_id"]).all()
    keep = ok_traj[ok_traj].index
    cov["complete_trajectories"] = int(len(keep))
    cov["dropped_trajectories"] = int((~ok_traj).sum())
    cov["dropped_because_signal_incomplete"] = {
        name: int((~m[name].notna()).groupby(m["sample_id"]).any().sum()) for name in sig}
    out = m[m["sample_id"].isin(keep)].sort_values(KEY_COLUMNS).reset_index(drop=True)
    cov["matrix_rows"], cov["matrix_trajectories"] = int(len(out)), int(out["sample_id"].nunique())
    return out, cov


# ----------------------------------------------------------------------------- checks
def quality_checks(mx: pd.DataFrame, cov: dict, min_pos: int, allow_partial: bool) -> list:
    res = []

    def add(level, name, msg):
        res.append({"level": level, "check": name, "detail": msg})

    try:
        validate_matrix(mx, require_signals=True, require_verified=True, require_all_splits=not allow_partial)
        add("PASS", "schema", "keys unique, steps 0..n-1 contiguous, labels 0/1, no NaN/inf, no problem leakage across splits")
    except ValueError as e:
        add("FAIL", "schema", str(e))
        return res
    n_drop, n_all = cov["dropped_trajectories"], cov["label_trajectories"]
    frac = n_drop / max(n_all, 1)
    add("WARN" if frac > 0.2 else "PASS", "coverage",
        f"{cov['matrix_trajectories']} of {n_all} trajectories complete in all four signals ({frac:.0%} dropped)")
    for s in SIGNAL_COLUMNS:
        sd = float(mx[s].std())
        add("FAIL" if sd == 0 else "PASS", f"variance:{s}", f"std = {sd:.4g}" + ("  (constant column!)" if sd == 0 else ""))
    ver = mx[mx[VERIFIED_COLUMN] == 1]
    for sp in ["train", "val", "test"]:
        x = ver[ver[SPLIT_COLUMN] == sp]
        if x.empty:
            add("WARN" if allow_partial else "FAIL", f"split:{sp}", "no verified rows")
            continue
        pos, neg = int(x[TARGET_COLUMN].sum()), int((x[TARGET_COLUMN] == 0).sum())
        lvl = "FAIL" if pos == 0 or neg == 0 else ("WARN" if pos < min_pos else "PASS")
        add(lvl, f"verified_labels:{sp}", f"{pos} error vs {neg} correct verified steps, {x['sample_id'].nunique()} trajectories"
            + (f"  (fewer than {min_pos} positives: thresholds and calibration will be unreliable)" if lvl == "WARN" else ""))
    if "source" in mx.columns:
        sp_src = mx.groupby([SPLIT_COLUMN, "source"])["sample_id"].nunique().unstack(fill_value=0)
        add("PASS", "source_mix", "trajectories per split and source: " + json.dumps(sp_src.to_dict("index")))
    z = (mx[SIGNAL_COLUMNS] - mx[SIGNAL_COLUMNS].mean()) / mx[SIGNAL_COLUMNS].std()
    for s in SIGNAL_COLUMNS:
        n_out = int((z[s].abs() > 8).sum())
        add("WARN" if n_out > 0.01 * len(mx) else "PASS", f"outliers:{s}", f"{n_out} values beyond 8 standard deviations")
    return res


# ----------------------------------------------------------------------------- diagnostics
def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def diagnostics(mx: pd.DataFrame, boot: int, seed: int) -> dict:
    """Exploratory, TRAIN+VAL verified steps only. The test split is never touched."""
    rng = np.random.default_rng(seed)
    x = mx[(mx[VERIFIED_COLUMN] == 1) & mx[SPLIT_COLUMN].isin(["train", "val"])].reset_index(drop=True)
    rep = {"rows": int(len(x)), "trajectories": int(x["sample_id"].nunique()), "positives": int(x[TARGET_COLUMN].sum()),
           "note": "AUROC > 0.5: larger value = more likely an error step. Exploratory, not a result."}
    groups = [g for _, g in x.groupby("sample_id")]
    buckets = pd.cut(x["step_id"], [-1, 0, 2, 5, 10_000])

    def pos_ctrl(col):
        r, w = [], []
        for _, g in x.groupby(buckets, observed=True):
            if g[TARGET_COLUMN].nunique() == 2:
                r.append(_auc(g[TARGET_COLUMN], g[col])); w.append(len(g))
        return float(np.average(r, weights=w)) if r else float("nan")

    sig = {}
    for s in SIGNAL_COLUMNS + ["step_id"]:
        a = _auc(x[TARGET_COLUMN], x[s])
        v = []
        for _ in range(boot):
            t = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            if t[TARGET_COLUMN].nunique() == 2:
                v.append(_auc(t[TARGET_COLUMN], t[s]))
        lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) > 20 else (float("nan"),) * 2)
        e = {"auroc": a, "ci95": [float(lo), float(hi)],
             "mean_correct": float(x.loc[x[TARGET_COLUMN] == 0, s].mean()),
             "mean_error": float(x.loc[x[TARGET_COLUMN] == 1, s].mean())}
        if s != "step_id":
            e["auroc_within_step_position"] = pos_ctrl(s)
        sig[s] = e
    rep["per_signal"] = sig
    rep["spearman_correlation"] = x[SIGNAL_COLUMNS + ["step_id"]].corr(method="spearman").round(3).to_dict()
    return rep


# ----------------------------------------------------------------------------- plots
def make_plots(mx: pd.DataFrame, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    x = mx[(mx[VERIFIED_COLUMN] == 1) & mx[SPLIT_COLUMN].isin(["train", "val"])]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for a, s in zip(ax.ravel(), SIGNAL_COLUMNS):
        lo, hi = np.percentile(x[s], [1, 99])
        bins = np.linspace(lo, hi, 31) if hi > lo else 30
        for lab, col, name in [(0, "#4472C4", "correct step"), (1, "#C0504D", "error step")]:
            v = x.loc[x[TARGET_COLUMN] == lab, s].clip(lo, hi)
            a.hist(v, bins=bins, density=True, alpha=0.55, color=col, label=f"{name} (n={len(v)})")
            a.axvline(v.median(), color=col, ls="--", lw=1)
        a.set_title(f"{s}   (AUROC {_auc(x[TARGET_COLUMN], x[s]):.2f})"); a.set_xlabel(s); a.legend(fontsize=8)
    fig.suptitle("Signal distributions, verified steps, train + val (dashed = median)")
    fig.tight_layout(); fig.savefig(Path(out_dir) / "signal_distributions.png", dpi=150); plt.close(fig)

    cols = SIGNAL_COLUMNS + ["step_id"]
    c = x[cols].corr(method="spearman").to_numpy()
    fig, a = plt.subplots(figsize=(5.8, 5))
    im = a.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    a.set_xticks(range(len(cols))); a.set_xticklabels(cols, rotation=30, ha="right"); a.set_yticks(range(len(cols))); a.set_yticklabels(cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            a.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=a, fraction=0.046); a.set_title("Spearman correlation (verified, train + val)")
    fig.tight_layout(); fig.savefig(Path(out_dir) / "correlation_matrix.png", dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", default="training/labels_split.csv")
    p.add_argument("--ars", default="features/ars_scores.csv")
    p.add_argument("--deviation", default="features/deviation_scores.csv")
    p.add_argument("--consistency", default="features/consistency_scores.csv")
    p.add_argument("--causal", default="features/causal_scores.csv")
    p.add_argument("--output", default="training/split_matrix.csv")
    p.add_argument("--report", default="artifacts/day4_report.json")
    p.add_argument("--plots-dir", default="evaluation/day4")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--min-positives", type=int, default=30, help="warn if a split has fewer verified error steps")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--allow-partial-splits", action="store_true", help="tiny smoke tests only")
    a = p.parse_args(argv)

    labels = read_labels(a.labels)
    signals = {"ARS": read_signal(a.ars, "ARS"), "Deviation": read_signal(a.deviation, "Deviation"),
               "Consistency": read_signal(a.consistency, "Consistency"), "Causal": read_signal(a.causal, "Causal")}
    mx, cov = integrate(labels, signals)
    print(f"labels: {cov['label_trajectories']} trajectories, {cov['label_rows']} steps")
    for k, v in cov["signals"].items():
        print(f"  {k:12s} rows {v['signal_rows']:>6} | matched {v['rows_matched_to_labels']:>6} | not in labels {v['rows_not_in_labels']:>5} "
              f"| label rows without value {v['label_rows_without_value']:>6} | fully covered trajectories {v['trajectories_fully_covered']}")
    print(f"complete in all four: {cov['complete_trajectories']} trajectories "
          f"({cov['matrix_rows']} steps); dropped {cov['dropped_trajectories']}  "
          f"(incomplete signal -> {cov['dropped_because_signal_incomplete']})")
    if mx.empty:
        print("FAIL: no trajectory is complete in all four signals. Check sample_id formats and the sample list.")
        return 1

    checks = quality_checks(mx, cov, a.min_positives, a.allow_partial_splits)
    print("\nData-quality checks")
    for c in checks:
        print(f"  [{c['level']}] {c['check']}: {c['detail']}")
    n_fail = sum(c["level"] == "FAIL" for c in checks)
    report = {"coverage": cov, "checks": checks}
    if not n_fail:
        mx.to_csv(a.output, index=False)
        print(f"\nWrote {a.output}: {len(mx)} rows, {mx['sample_id'].nunique()} trajectories (all splits; test is NOT evaluated here)")
        d = diagnostics(mx, a.bootstrap, seed=0)
        report["diagnostics"] = d
        print("\nExploratory diagnostics (train + val, verified steps):")
        for s, e in d["per_signal"].items():
            extra = f" | within-position {e['auroc_within_step_position']:.3f}" if "auroc_within_step_position" in e else "  (baseline: position alone)"
            print(f"  {s:12s} AUROC {e['auroc']:.3f}  CI [{e['ci95'][0]:.2f}, {e['ci95'][1]:.2f}]{extra}")
        if not a.no_plots:
            make_plots(mx, a.plots_dir)
            print(f"Plots: {a.plots_dir}/signal_distributions.png, correlation_matrix.png")
    else:
        print("\nFAIL: matrix NOT written. Fix the failing checks above.")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=2, default=float))
    print(f"Report: {a.report}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
