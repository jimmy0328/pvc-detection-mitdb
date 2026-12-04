"""Streamlit 展示用的資料邏輯（與 UI 分離，方便測試展示值與 CSV 一致）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FS
from .data import INCLUDED, load_record

STATUS_COLORS = {"TP": "#2ca02c", "FN": "#d62728", "FP": "#ff7f0e", "TN": "#1f77b4",
                 "other": "#9e9e9e"}
STATUS_TEXT = {"TP": "V 判為 V（TP）", "FN": "V 漏判為 N（FN）", "FP": "N 誤判為 V（FP）",
               "TN": "N 判為 N（TN）", "other": "其他類別／未納入評估"}


def missing_steps(run: Path) -> list[str]:
    run = Path(run)
    steps = [("split.csv", f"python -m ecg.prepare --data data/mitdb --run {run}"),
             ("beats.csv", f"python -m ecg.prepare --data data/mitdb --run {run}"),
             ("config.json", f"python -m ecg.train --run {run} --models A B C"),
             ("models", f"python -m ecg.train --run {run} --models A B C"),
             ("predictions.csv", f"python -m ecg.evaluate --run {run}")]
    out = []
    for f, cmd in steps:
        if not (run / f).exists():
            out.append(f"缺少 `{f}` → 請執行 `{cmd}`")
    return list(dict.fromkeys(out))


def load_run(run: Path) -> dict:
    run = Path(run)
    pred = pd.read_csv(run / "predictions.csv", dtype={"record_id": str, "subject_group": str})
    beats = pd.read_csv(run / "beats.csv", dtype={"record_id": str})
    meta = json.loads((run / "run_meta.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    metrics = pd.read_csv(run / "metrics.csv") if (run / "metrics.csv").exists() else None
    return {"pred": pred, "beats": beats, "meta": meta, "cfg": cfg, "metrics": metrics}


def test_records(d: dict) -> list[str]:
    return sorted(d["pred"]["record_id"].unique(), key=lambda s: (len(s), s))


def load_signal(data_dir: str, record_id: str) -> np.ndarray:
    rec = load_record(data_dir, record_id)
    if rec.signal is None:
        raise ValueError(rec.lead_error)
    return rec.signal


def record_beats(d: dict, record_id: str, model: str) -> pd.DataFrame:
    """某紀錄全部白名單心搏，附上指定模型的正式預測（若為納入評估的測試拍）。"""
    b = d["beats"][d["beats"]["record_id"] == record_id].copy()
    b["sample_id"] = b["record_id"] + "_" + b["sample_index"].astype(str)
    p = d["pred"][(d["pred"]["model"] == model) & (d["pred"]["record_id"] == record_id)]
    b = b.merge(p[["sample_id", "true_label", "score_V", "threshold", "pred_label"]],
                on="sample_id", how="left", validate="1:1")
    b["time_s"] = b["sample_index"] / FS
    st = np.full(len(b), "other", dtype=object)
    has = b["pred_label"].notna().to_numpy()
    t, pr = b["true_label"].to_numpy(), b["pred_label"].to_numpy()
    st[has & (t == "V") & (pr == "V")] = "TP"
    st[has & (t == "V") & (pr == "N")] = "FN"
    st[has & (t == "N") & (pr == "V")] = "FP"
    st[has & (t == "N") & (pr == "N")] = "TN"
    b["status"] = st
    b["evaluated"] = has
    assert not (has & (b["reason"] != INCLUDED).to_numpy()).any()
    return b.reset_index(drop=True)


def beat_detail(row: pd.Series) -> dict:
    """單拍資訊卡內容。"""
    ev = bool(row["evaluated"])
    return {
        "sample_id": row["sample_id"], "位置 (sample)": int(row["sample_index"]),
        "位置 (秒)": round(float(row["time_s"]), 3), "原始符號": row["symbol"],
        "RR r_i (s)": None if pd.isna(row["rr"]) else round(float(row["rr"]), 4),
        "前5拍平均 h_i (s)": None if pd.isna(row["rr_hist"]) else round(float(row["rr_hist"]), 4),
        "r_i/h_i": None if pd.isna(row["rr_ratio"]) else round(float(row["rr_ratio"]), 4),
        "真值": row["true_label"] if ev else f"{row['symbol']}（非評估目標）",
        "預測": row["pred_label"] if ev else "—",
        "V 分數": float(row["score_V"]) if ev else None,
        "閾值": float(row["threshold"]) if ev else None,
        "狀態": STATUS_TEXT[row["status"]],
        "未納入原因": "" if ev else row["reason"],
    }
