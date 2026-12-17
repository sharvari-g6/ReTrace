"""CPU tests for the Day 4 integration. Run: python -m tests.test_integrate"""
import json, os, tempfile
import numpy as np
import pandas as pd
from training.integrate_signals import (read_signal, read_labels, integrate, quality_checks, diagnostics, main)


def synth(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        sid = f"PB_{i:05d}" if i % 2 == 0 else f"PR_{i:06d}"
        pid = f"{i // 2:016x}"                              # two trajectories per problem
        split = ["train", "train", "train", "train", "val", "test"][int(pid, 16) % 6]
        k = int(rng.integers(3, 8)); fe = int(rng.integers(1, k)) if rng.random() < 0.6 else k
        for t in range(k):
            lab = int(t >= fe)
            rows.append((sid, t, pid, split, lab, int(t <= fe), "processbench" if sid.startswith("PB") else "prm800k"))
    lab = pd.DataFrame(rows, columns=["sample_id", "step_id", "problem_id", "split", "label", "verified", "source"])
    sig = {}
    for name, eff in [("ARS", 0.3), ("Deviation", 1.0), ("Consistency", 0.5), ("Causal", -0.2)]:
        sig[name] = lab[["sample_id", "step_id"]].assign(**{name: rng.normal(size=len(lab)) + eff * lab["label"]})
    return lab, sig


def write(d, lab, sig):
    paths = {"labels": f"{d}/labels.csv"}
    lab.to_csv(paths["labels"], index=False)
    for k, v in sig.items():
        paths[k] = f"{d}/{k}.csv"; v.to_csv(paths[k], index=False)
    return paths


def argv(p, d, extra=()):
    return ["--labels", p["labels"], "--ars", p["ARS"], "--deviation", p["Deviation"], "--consistency", p["Consistency"],
            "--causal", p["Causal"], "--output", f"{d}/matrix.csv", "--report", f"{d}/rep.json",
            "--plots-dir", f"{d}/plots", "--bootstrap", "30", *extra]


def test_complete_trajectories_only():
    lab, sig = synth()
    ids = lab["sample_id"].drop_duplicates().tolist()
    sig["ARS"] = sig["ARS"][~((sig["ARS"].sample_id == ids[0]) & (sig["ARS"].step_id == 1))]        # one step missing
    sig["Causal"] = sig["Causal"][sig["Causal"].sample_id != ids[1]]                                  # whole trajectory missing
    sig["Deviation"].loc[sig["Deviation"].sample_id == ids[2], "Deviation"] = np.nan                  # NaN values
    mx, cov = integrate(lab, sig)
    assert cov["dropped_trajectories"] == 3 and cov["complete_trajectories"] == len(ids) - 3
    assert not set(ids[:3]) & set(mx.sample_id)
    assert cov["dropped_because_signal_incomplete"] == {"ARS": 1, "Deviation": 1, "Consistency": 0, "Causal": 1}
    g = mx.groupby("sample_id").step_id.agg(["min", "max", "count"])
    assert (g["min"] == 0).all() and ((g["max"] + 1) == g["count"]).all()           # no gaps survive


def test_bad_inputs_raise():
    lab, sig = synth()
    with tempfile.TemporaryDirectory() as d:
        p = write(d, lab, sig)
        pd.concat([sig["ARS"], sig["ARS"].iloc[:1]]).to_csv(p["ARS"], index=False)               # duplicate key
        try: read_signal(p["ARS"], "ARS"); raise AssertionError("duplicate not caught")
        except ValueError as e: assert "duplicate" in str(e)
        sig["Causal"].rename(columns={"Causal": "causal"}).to_csv(p["Causal"], index=False)       # wrong column name
        try: read_signal(p["Causal"], "Causal"); raise AssertionError("missing column not caught")
        except ValueError as e: assert "missing column" in str(e)
        lab.drop(columns="verified").to_csv(p["labels"], index=False)
        try: read_labels(p["labels"]); raise AssertionError("missing verified not caught")
        except ValueError as e: assert "verified" in str(e)


def test_end_to_end_and_test_split_untouched():
    lab, sig = synth(seed=1)
    with tempfile.TemporaryDirectory() as d:
        p = write(d, lab, sig)
        assert main(argv(p, d)) == 0
        mx = pd.read_csv(f"{d}/matrix.csv")
        assert set(mx.split) == {"train", "val", "test"} and mx[["ARS", "Deviation", "Consistency", "Causal"]].notna().all().all()
        rep = json.load(open(f"{d}/rep.json"))
        ver = mx[(mx.verified == 1) & mx.split.isin(["train", "val"])]
        assert rep["diagnostics"]["rows"] == len(ver)                      # diagnostics never use the test split
        assert rep["diagnostics"]["per_signal"]["Deviation"]["auroc"] > 0.6
        assert all(os.path.exists(f"{d}/plots/{f}") for f in ("signal_distributions.png", "correlation_matrix.png"))


def test_constant_signal_fails_and_writes_nothing():
    lab, sig = synth(seed=2)
    sig["ARS"]["ARS"] = 0.5
    with tempfile.TemporaryDirectory() as d:
        p = write(d, lab, sig)
        assert main(argv(p, d)) == 1
        assert not os.path.exists(f"{d}/matrix.csv")
        assert any(c["level"] == "FAIL" and "ARS" in c["check"] for c in json.load(open(f"{d}/rep.json"))["checks"])


def test_nothing_complete_is_reported():
    lab, sig = synth(seed=3)
    sig["Causal"] = sig["Causal"].iloc[:0]
    with tempfile.TemporaryDirectory() as d:
        assert main(argv(write(d, lab, sig), d)) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
