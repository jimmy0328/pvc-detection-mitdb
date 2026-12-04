"""端到端驗收（合成資料流程測試，規格 §8）。這裡的數字不是正式成績。"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg import config as C
from ecg.demo import beat_detail, load_run, missing_steps, record_beats
from ecg.evaluate import confusion, evaluate
from ecg.models import design_matrix, load_model, score_v
from ecg.prepare import apply_scaler, load_features, prepare
from ecg.report import build_report, run_status
from ecg.synthetic import make_dataset
from ecg.train import select_threshold, train


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("smoke")
    data = base / "data"
    make_dataset(data, n_records=12, seed=0, seconds=90)
    r = base / "run"
    prepare(data, r, seed=42)
    train(r, C.MODELS, "cpu", max_epochs=2)
    evaluate(r)
    return r


def test_threshold_tie_breaking():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])  # 0.21..0.80 皆 F1=1 → 取最接近 0.5
    assert select_threshold(y, s) == (0.5, 1.0)
    s = np.array([0.1, 0.2, 0.3, 0.9])  # 0.21..0.30 F1=1 → 最接近 0.5 為 0.30
    assert select_threshold(y, s)[0] == 0.3
    y = np.array([0, 1])
    s = np.array([0.4, 0.6])  # 0.41..0.60 → 0.5
    assert select_threshold(y, s)[0] == 0.5
    s = np.array([0.45, 0.55])  # 0.46..0.55 → |0.5| 最小即 0.5
    assert select_threshold(y, s)[0] == 0.5
    s = np.array([0.30, 0.49])  # 0.31..0.49 → 0.49
    assert select_threshold(y, s)[0] == 0.49


def test_audit_counts_consistent(run):
    a = pd.read_csv(run / "audit.csv", dtype={"record_id": str})
    reasons = ["missing_lead", "non_target", "insufficient_history", "nonpositive_rr",
               "window_out_of_bounds", "non_finite", "included"]
    assert (a[reasons].sum(axis=1) == a["raw"]).all()
    tot = a[a["record_id"] == "TOTAL"].iloc[0]
    assert tot["missing_lead"] > 0  # 902 無 MLII
    feat, rr, wave = load_features(run)
    assert len(feat) == tot["included"] == len(rr) == len(wave)
    assert wave.shape[1] == 216 and rr.shape[1] == 3
    beats = pd.read_csv(run / "beats.csv")
    assert set(beats["symbol"]) <= set(C.BEAT_SYMBOLS)


def test_rerun_prepare_keeps_split(run, tmp_path):
    before = (run / "split.csv").read_text()
    meta = json.loads((run / "run_meta.json").read_text())
    r2 = tmp_path / "run2"
    shutil.copytree(run, r2)
    (r2 / "split.csv").write_text(before)
    prepare(Path(meta["data_dir"]), r2, seed=999)  # 不同 seed 也沿用既有 split
    assert (r2 / "split.csv").read_text() == before


def test_scaler_from_train_only(run):
    feat, rr, wave = load_features(run)
    sc = json.loads((run / "scaler.json").read_text())
    tr = (feat["split"] == "train").to_numpy()
    np.testing.assert_allclose(sc["rr_mean"], rr[tr].mean(0))
    np.testing.assert_allclose(sc["wave_std"], wave[tr].std())
    assert not np.allclose(sc["rr_mean"], rr.mean(0))


def test_same_test_keys_across_models(run):
    p = pd.read_csv(run / "predictions.csv")
    keys = {m: set(zip(d["record_id"], d["sample_index"])) for m, d in p.groupby("model")}
    assert set(keys) == set(C.MODELS)
    assert keys["A"] == keys["B"] == keys["C"]
    s = pd.read_csv(run / "split.csv")
    assert keys["A"] == set(zip(s.loc[s["split"] == "test", "record_id"],
                                s.loc[s["split"] == "test", "sample_index"]))
    assert set(p.columns) >= {"record_id", "sample_index", "subject_group", "true_label", "model",
                              "score_V", "threshold", "pred_label"}


def test_B_wave_equals_C_input(run):
    feat, rr, wave = load_features(run)
    sc = json.loads((run / "scaler.json").read_text())
    rr_s, w_s = apply_scaler(sc, rr, wave)
    XB = design_matrix("B", rr_s, w_s)
    np.testing.assert_array_equal(XB[:, 3:], w_s)  # C 的波形輸入就是 w_s
    np.testing.assert_array_equal(XB[:, :3], design_matrix("A", rr_s, w_s))


def test_reload_and_spot_check(run):
    feat, rr, wave = load_features(run)
    sc = json.loads((run / "scaler.json").read_text())
    p = pd.read_csv(run / "predictions.csv")
    te = feat[feat["split"] == "test"].reset_index()
    pick = te.sample(5, random_state=0)
    for m in C.MODELS:
        model = load_model(run, m)
        for _, r in pick.iterrows():
            rr_s, w_s = apply_scaler(sc, rr[[r["index"]]], wave[[r["index"]]])
            s = score_v(m, model, rr_s, w_s)[0]
            row = p[(p["model"] == m) & (p["sample_id"] == r["sample_id"])].iloc[0]
            assert abs(s - row["score_V"]) < 1e-5
            assert ("V" if s >= row["threshold"] else "N") == row["pred_label"]


def test_threshold_selected_on_validation(run):
    feat, rr, wave = load_features(run)
    sc = json.loads((run / "scaler.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    va = (feat["split"] == "val").to_numpy()
    rr_s, w_s = apply_scaler(sc, rr[va], wave[va])
    for m in C.MODELS:
        s = score_v(m, load_model(run, m), rr_s, w_s)
        assert select_threshold(feat["y"].to_numpy()[va], s)[0] == cfg["models"][m]["threshold"]
    v = pd.read_csv(run / "validation.csv")
    assert v.groupby("model")["selected"].sum().to_dict() == {"A": 1, "B": 1, "C": 1}


def test_confusion_recomputable(run):
    p = pd.read_csv(run / "predictions.csv")
    met = pd.read_csv(run / "metrics.csv").set_index("model")
    s = pd.read_csv(run / "split.csv")
    n_test = int((s["split"] == "test").sum())
    n_v = int(((s["split"] == "test") & (s["true_label"] == "V")).sum())
    for m, d in p.groupby("model"):
        pred = np.where(d["score_V"] >= d["threshold"], "V", "N")
        assert (pred == d["pred_label"]).all()
        cm = confusion(d["true_label"], d["pred_label"])
        assert sum(cm.values()) == n_test
        assert cm["TP"] + cm["FN"] == n_v
        for k, v in cm.items():
            assert met.at[m, k] == v


def test_paired_consistent(run):
    ps = pd.read_csv(run / "paired_summary.csv").set_index("comparison")
    met = pd.read_csv(run / "metrics.csv").set_index("model")
    for a, b in (("A", "B"), ("B", "C")):
        r = ps.loc[f"{a}->{b}"]
        assert met.at[b, "TP"] - met.at[a, "TP"] == r["newly_caught_V"] - r["newly_missed_V"]
        assert met.at[b, "FP"] - met.at[a, "FP"] == r["new_false_alarm_N"] - r["removed_false_alarm_N"]
    pdf = pd.read_csv(run / "paired.csv")
    assert len(pdf) == ps[["newly_caught_V", "newly_missed_V", "new_false_alarm_N",
                           "removed_false_alarm_N"]].to_numpy().sum()


def test_by_subject_na_and_figures(run):
    b = pd.read_csv(run / "by_subject.csv")
    assert b.loc[b["V"] == 0, "recall_V"].isna().all()
    for f in ("confusion_A.png", "confusion_B.png", "confusion_C.png", "pr_curves.png",
              "recall_by_subject.png"):
        assert (run / "figures" / f).stat().st_size > 1000


def test_demo_values_match_csv(run):
    d = load_run(run)
    p = d["pred"]
    for m in C.MODELS:
        rid = p["record_id"].iloc[0]
        rb = record_beats(d, rid, m)
        ev = rb[rb["evaluated"]]
        assert len(ev) == ((p["model"] == m) & (p["record_id"] == rid)).sum()
        row = ev.iloc[len(ev) // 2]
        det = beat_detail(row)
        ref = p[(p["model"] == m) & (p["sample_id"] == row["sample_id"])].iloc[0]
        assert det["V 分數"] == pytest.approx(ref["score_V"])
        assert det["預測"] == ref["pred_label"] and det["真值"] == ref["true_label"]
        assert det["閾值"] == ref["threshold"]
        assert (rb.loc[~rb["evaluated"], "status"] == "other").all()


def test_demo_reports_missing_steps(tmp_path):
    steps = missing_steps(tmp_path)
    assert any("ecg.prepare" in s for s in steps) and any("ecg.evaluate" in s for s in steps)


def test_report_marks_smoke_test(run):
    formal, why = run_status(run)
    assert not formal and "合成資料" in why
    assert "流程測試（非正式成績）" in build_report(run)
