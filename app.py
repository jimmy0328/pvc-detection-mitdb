"""本地互動展示：測試紀錄波形與 A/B/C 正式預測（規格 §6）。

執行：streamlit run app.py -- --run runs/v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg.config import FS, MODEL_DESC, MODELS  # noqa: E402
from ecg.demo import (STATUS_COLORS, STATUS_TEXT, beat_detail, load_run, load_signal,  # noqa: E402
                      missing_steps, record_beats, test_records)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v1")
    a, _ = ap.parse_known_args(sys.argv[1:])
    return a


st.set_page_config(page_title="PVC 辨識展示", layout="wide")
RUN = Path(parse_args().run)
st.title("心室早期收縮（PVC）辨識：RR 與波形")
st.caption(f"run：`{RUN}`　｜　離線分析：使用資料庫人工心搏位置，視窗需標註點後 0.35 秒波形")

miss = missing_steps(RUN)
if miss:
    st.error("尚無正式結果，無法展示。缺少的步驟：")
    for m in miss:
        st.markdown(f"- {m}")
    st.stop()


@st.cache_data(show_spinner="讀取預測表…")
def _load(run: str):
    return load_run(Path(run))


@st.cache_data(show_spinner="讀取波形…")
def _signal(data_dir: str, rid: str):
    return load_signal(data_dir, rid)


D = _load(str(RUN))
if D["meta"].get("synthetic"):
    st.warning("⚠️ 此 run 使用**合成資料**，僅為流程測試，不是正式成績。")

with st.sidebar:
    st.header("選擇")
    model = st.radio("模型", MODELS, format_func=lambda m: f"{m}：{MODEL_DESC[m]}")
    rec_ids = test_records(D)
    rid = st.selectbox("測試紀錄", rec_ids)
    try:
        sig = _signal(D["meta"]["data_dir"], rid)
    except Exception as e:  # noqa: BLE001
        st.error(f"無法讀取原始波形（{D['meta']['data_dir']}）：{e}")
        st.stop()
    dur = len(sig) / FS
    beats = record_beats(D, rid, model)
    win = st.number_input("視窗長度（秒）", 2.0, 30.0, 10.0, 1.0)
    jump = st.selectbox("跳到心搏（錯誤優先）", ["—"] + [
        f"{r.time_s:8.2f}s  {r.status}  {r.symbol}"
        for r in beats[beats["status"].isin(["FN", "FP", "TP"])].sort_values(
            "status", key=lambda s: s.map({"FN": 0, "FP": 1, "TP": 2})).itertuples()])
    default_t0 = 0.0
    if jump != "—":
        default_t0 = max(0.0, float(jump.split("s")[0]) - win / 2)
    t0 = st.slider("起始時間（秒）", 0.0, max(0.0, dur - win), min(default_t0, max(0.0, dur - win)),
                   0.5, key=f"t0_{rid}_{jump}")
    m = D["metrics"]
    if m is not None:
        st.subheader("測試集整體")
        st.dataframe(m.set_index("model")[["recall_V", "precision_V", "F1_V", "AP_V", "threshold"]]
                     .round(3), width="stretch")

t1 = t0 + win
lo, hi = int(t0 * FS), min(len(sig), int(t1 * FS))
tt = np.arange(lo, hi) / FS
vis = beats[(beats["time_s"] >= t0) & (beats["time_s"] < t1)].copy()

fig = go.Figure()
fig.add_trace(go.Scattergl(x=tt, y=sig[lo:hi], mode="lines", line=dict(color="#333", width=1),
                           name="MLII", hoverinfo="skip"))
for status, color in STATUS_COLORS.items():
    d = vis[vis["status"] == status]
    if d.empty:
        continue
    yy = sig[d["sample_index"].clip(0, len(sig) - 1).to_numpy()]
    hover = [f"{r.symbol} @ {r.time_s:.2f}s" + (f"<br>score_V={r.score_V:.3f} → {r.pred_label}"
                                                 if r.evaluated else "") for r in d.itertuples()]
    fig.add_trace(go.Scatter(
        x=d["time_s"], y=yy, mode="markers+text", text=d["symbol"], textposition="top center",
        marker=dict(color=color, size=11 if status != "other" else 8, line=dict(width=1, color="white")),
        name=STATUS_TEXT[status], customdata=d["sample_id"], hovertext=hover, hoverinfo="text"))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="時間（秒）",
                  yaxis_title="MLII（mV）", legend=dict(orientation="h", y=1.12), clickmode="event+select")
fig.update_xaxes(range=[t0, t1])
st.subheader(f"紀錄 {rid}｜模型 {model}｜{t0:.1f}–{t1:.1f} 秒")
event = st.plotly_chart(fig, width="stretch", on_select="rerun", selection_mode="points",
                        key=f"plot_{rid}_{model}_{t0}")

chosen = None
try:
    pts = event.selection.points if event else []
    ids = [p.get("customdata") for p in pts if p.get("customdata")]
    if ids:
        chosen = ids[0] if isinstance(ids[0], str) else ids[0][0]
except AttributeError:
    pass

opts = vis["sample_id"].tolist()
if opts:
    labels = {r.sample_id: f"{r.time_s:.2f}s  {r.symbol}  {r.status}" for r in vis.itertuples()}
    idx = opts.index(chosen) if chosen in opts else 0
    sel = st.selectbox("選取心搏（亦可直接點圖上的點）", opts, index=idx, format_func=labels.get,
                       key=f"sel_{rid}_{model}_{t0}_{chosen}")
    row = vis.set_index("sample_id").loc[sel].copy()
    row["sample_id"] = sel
    det = beat_detail(row)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**心搏資訊**")
        st.table(pd.DataFrame({"值": {k: ("—" if v is None else str(v)) for k, v in det.items()}}))
    with c2:
        st.markdown("**三模型對照（同一 sample_id，來自 predictions.csv）**")
        p = D["pred"][D["pred"]["sample_id"] == sel]
        if p.empty:
            st.info("此拍不在評估集合中（灰色）：" + str(det["未納入原因"]))
        else:
            st.dataframe(p[["model", "true_label", "score_V", "threshold", "pred_label"]]
                         .set_index("model"), width="stretch")
else:
    st.info("此視窗內沒有心搏。")

st.caption("顏色：綠=TP、紅=FN、橘=FP、藍=TN、灰=其他心搏類別或未納入評估（歷史不足／越界等）。"
           "分數與預測直接讀取正式 predictions.csv，未在展示中重新推論。")
