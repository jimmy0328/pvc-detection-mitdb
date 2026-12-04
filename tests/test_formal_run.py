"""正式 run（預設 runs/v1，可用 ECG_RUN 指定）的產物一致性檢查；尚未產生時跳過。"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg import config as C
from ecg.evaluate import confusion
from ecg.models import load_model, score_v
from ecg.prepare import apply_scaler, load_features, validate_split

RUN = Path(os.environ.get("ECG_RUN", Path(__file__).resolve().parents[1] / "runs" / "v1"))
pytestmark = pytest.mark.skipif(not (RUN / "predictions.csv").exists(),
                                reason=f"{RUN} 尚未完成 evaluate（正式實驗未執行）")


def test_formal_audit_and_split():
    a = pd.read_csv(RUN / "audit.csv", dtype={"record_id": str})
    tot = a[a["record_id"] == "TOTAL"].iloc[0]
    meta = json.loads((RUN / "run_meta.json").read_text())
    if not meta["synthetic"]:
        assert (tot["raw_N"], tot["raw_V"]) == (75052, 7130)  # 官方原始標註參考數
        assert set(a.loc[(a["missing_lead"] > 0) & (a["record_id"] != "TOTAL"), "record_id"]) == {"102", "104"}
    s = pd.read_csv(RUN / "split.csv", dtype={"record_id": str, "subject_group": str})
    validate_split(s)
    assert s.loc[s["record_id"].isin(["201", "202"]), "split"].nunique() <= 1


def test_formal_predictions_consistent():
    p = pd.read_csv(RUN / "predictions.csv", dtype={"record_id": str})
    s = pd.read_csv(RUN / "split.csv", dtype={"record_id": str})
    met = pd.read_csv(RUN / "metrics.csv").set_index("model")
    test = s[s["split"] == "test"]
    keys = None
    for m, d in p.groupby("model"):
        k = set(d["sample_id"])
        keys = k if keys is None else keys
        assert k == keys == set(test["sample_id"])
        cm = confusion(d["true_label"], d["pred_label"])
        assert sum(cm.values()) == len(test)
        assert cm["TP"] + cm["FN"] == int((test["true_label"] == "V").sum())
        assert all(met.at[m, kk] == v for kk, v in cm.items())
        assert ((d["score_V"] >= d["threshold"]) == (d["pred_label"] == "V")).all()


def test_formal_reload_spot_check():
    feat, rr, wave = load_features(RUN)
    sc = json.loads((RUN / "scaler.json").read_text())
    p = pd.read_csv(RUN / "predictions.csv").set_index(["model", "sample_id"])
    idx = np.flatnonzero((feat["split"] == "test").to_numpy())
    pick = np.random.default_rng(0).choice(idx, 20, replace=False)
    rr_s, w_s = apply_scaler(sc, rr[pick], wave[pick])
    for m in C.MODELS:
        s = score_v(m, load_model(RUN, m), rr_s, w_s)
        ref = p.loc[[(m, sid) for sid in feat["sample_id"].to_numpy()[pick]]]
        np.testing.assert_allclose(s, ref["score_V"].to_numpy(), atol=1e-5)
        assert ((s >= ref["threshold"].to_numpy()) == (ref["pred_label"] == "V").to_numpy()).all()
