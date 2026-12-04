"""以凍結的模型與閾值在同一批測試心搏上評估（規格 §6）。

用法：python -m ecg.evaluate --run runs/v1

輸出：predictions.csv、metrics.csv、by_subject.csv、paired.csv、paired_summary.csv、figures/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

from . import config as C  # noqa: E402
from .models import load_config, load_model, score_v  # noqa: E402
from .prepare import apply_scaler, load_features  # noqa: E402

COLORS = {"A": "#4C78A8", "B": "#F58518", "C": "#54A24B"}
PRED_COLS = ["sample_id", "record_id", "subject_group", "sample_index", "true_label", "model",
             "score_V", "threshold", "pred_label"]


def safe_div(a: float, b: float):
    return a / b if b else np.nan


def confusion(true_label: pd.Series, pred_label: pd.Series) -> dict:
    t, p = true_label.to_numpy(), pred_label.to_numpy()
    return {"TP": int(np.sum((t == "V") & (p == "V"))), "FP": int(np.sum((t == "N") & (p == "V"))),
            "TN": int(np.sum((t == "N") & (p == "N"))), "FN": int(np.sum((t == "V") & (p == "N")))}


def metrics_row(df: pd.DataFrame) -> dict:
    cm = confusion(df["true_label"], df["pred_label"])
    tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]
    rec, prec = safe_div(tp, tp + fn), safe_div(tp, tp + fp)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    y = (df["true_label"] == "V").astype(int)
    ap = average_precision_score(y, df["score_V"]) if 0 < y.sum() < len(y) else np.nan
    notes = []
    if tp + fn == 0:
        notes.append("recall=NA：無 V 拍")
    if tp + fp == 0:
        notes.append("precision=NA：沒有任何拍被判為 V")
    return {"n_test": len(df), "N": int((df["true_label"] == "N").sum()),
            "V": int((df["true_label"] == "V").sum()), **cm,
            "recall_V": rec, "precision_V": prec, "F1_V": f1, "AP_V": ap,
            "accuracy": safe_div(tp + tn, len(df)), "threshold": float(df["threshold"].iloc[0]),
            "na_note": "；".join(notes)}


def predict(run: Path, models=C.MODELS) -> pd.DataFrame:
    cfg = load_config(run)
    scaler = json.loads((run / "scaler.json").read_text())
    if cfg.get("scaler") != scaler:
        raise SystemExit("scaler.json 與訓練時不一致；請重新訓練")
    feat, rr, wave = load_features(run)
    te = (feat["split"] == "test").to_numpy()
    rr_s, w_s = apply_scaler(scaler, rr[te], wave[te])
    base = feat.loc[te, ["sample_id", "record_id", "subject_group", "sample_index", "symbol"]]
    base = base.rename(columns={"symbol": "true_label"}).reset_index(drop=True)
    out = []
    for name in models:
        if name not in cfg["models"]:
            raise SystemExit(f"模型 {name} 尚未訓練：請先執行 python -m ecg.train --run {run} --models {name}")
        m = load_model(run, name)
        thr = float(cfg["models"][name]["threshold"])
        s = score_v(name, m, rr_s, w_s)
        d = base.copy()
        d["model"], d["score_V"], d["threshold"] = name, s, thr
        d["pred_label"] = np.where(s >= thr, "V", "N")
        out.append(d[PRED_COLS])
    return pd.concat(out, ignore_index=True)


def by_subject(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, g), d in pred.groupby(["model", "subject_group"], sort=True):
        cm = confusion(d["true_label"], d["pred_label"])
        rows.append({"model": m, "subject_group": g,
                     "records": " ".join(sorted(d["record_id"].astype(str).unique())),
                     "N": int((d["true_label"] == "N").sum()), "V": int((d["true_label"] == "V").sum()),
                     **cm, "recall_V": safe_div(cm["TP"], cm["TP"] + cm["FN"]),
                     "fp_rate_N": safe_div(cm["FP"], cm["FP"] + cm["TN"])})
    return pd.DataFrame(rows)


PAIRS = (("A", "B"), ("B", "C"))


def paired(pred: pd.DataFrame):
    wide = pred.pivot(index="sample_id", columns="model", values="pred_label")
    info = pred[pred["model"] == pred["model"].iloc[0]].set_index("sample_id")[
        ["record_id", "subject_group", "sample_index", "true_label"]].loc[wide.index]
    score = pred.pivot(index="sample_id", columns="model", values="score_V").loc[wide.index]
    rows, summ = [], []
    for a, b in PAIRS:
        if a not in wide or b not in wide:
            continue
        t = info["true_label"]
        cats = {
            "newly_caught_V": (t == "V") & (wide[a] == "N") & (wide[b] == "V"),
            "newly_missed_V": (t == "V") & (wide[a] == "V") & (wide[b] == "N"),
            "new_false_alarm_N": (t == "N") & (wide[a] == "N") & (wide[b] == "V"),
            "removed_false_alarm_N": (t == "N") & (wide[a] == "V") & (wide[b] == "N"),
        }
        s: dict = {"comparison": f"{a}->{b}"}
        for cat, mask in cats.items():
            s[cat] = int(mask.sum())
            for sid in mask[mask].index:
                rows.append({"comparison": f"{a}->{b}", "change": cat, "sample_id": sid,
                             **info.loc[sid].to_dict(),
                             **{f"score_{m}": score.at[sid, m] for m in score.columns},
                             "pred_from": wide.at[sid, a],
                             "pred_to": wide.at[sid, b]})
        s["net_V_caught"] = s["newly_caught_V"] - s["newly_missed_V"]
        s["net_false_alarm_change"] = s["new_false_alarm_N"] - s["removed_false_alarm_N"]
        s["both_correct"] = int(((wide[a] == t) & (wide[b] == t)).sum())
        s["both_wrong"] = int(((wide[a] != t) & (wide[b] != t)).sum())
        summ.append(s)
    cols = ["comparison", "change", "sample_id", "record_id", "subject_group", "sample_index",
            "true_label", "pred_from", "pred_to", "score_A", "score_B", "score_C"]
    df = pd.DataFrame(rows)
    df = df.reindex(columns=[c for c in cols if c in df.columns or not rows])
    return df, pd.DataFrame(summ)


def plot_confusions(metrics: pd.DataFrame, figdir: Path) -> None:
    for _, r in metrics.iterrows():
        cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        fig, ax = plt.subplots(figsize=(3.8, 3.4))
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["N", "V"])
        ax.set_yticks([0, 1], ["N", "V"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Model {r['model']} (thr={r['threshold']:.2f})")
        fig.tight_layout()
        fig.savefig(figdir / f"confusion_{r['model']}.png", dpi=150)
        plt.close(fig)


def plot_pr(pred: pd.DataFrame, metrics: pd.DataFrame, figdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for m, d in pred.groupby("model"):
        y = (d["true_label"] == "V").astype(int)
        p, r, _ = precision_recall_curve(y, d["score_V"])
        ap = metrics.set_index("model").at[m, "AP_V"]
        ax.plot(r, p, color=COLORS.get(m), label=f"{m} (AP={ap:.3f})")
        mr = metrics.set_index("model").loc[m]
        ax.scatter([mr["recall_V"]], [mr["precision_V"]], color=COLORS.get(m), zorder=3, s=30)
    prev = (pred[pred["model"] == pred["model"].iloc[0]]["true_label"] == "V").mean()
    ax.axhline(prev, ls="--", color="gray", lw=1, label=f"V prevalence={prev:.3f}")
    ax.set_xlabel("Recall (PVC)")
    ax.set_ylabel("Precision (PVC)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_title("Test precision–recall (dots = val-selected threshold)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "pr_curves.png", dpi=150)
    plt.close(fig)


def plot_by_subject(bys: pd.DataFrame, figdir: Path) -> None:
    subj = bys[bys["model"] == bys["model"].iloc[0]].sort_values("V", ascending=False)
    order = subj["subject_group"].tolist()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(6, 0.6 * len(order) + 2), 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    x = np.arange(len(order))
    models = sorted(bys["model"].unique())
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        d = bys[bys["model"] == m].set_index("subject_group").loc[order]
        ax1.bar(x + (k - (len(models) - 1) / 2) * w, d["recall_V"].fillna(0), w,
                color=COLORS.get(m), label=m)
    for i, nv in enumerate(subj["V"]):
        if nv == 0:
            ax1.text(i, 0.02, "NA", ha="center", fontsize=8, color="gray")
    ax1.set_ylabel("PVC recall")
    ax1.set_ylim(0, 1.05)
    ax1.legend(fontsize=8, ncol=3)
    ax1.set_title("Test recall by subject (NA = subject has no V beats)")
    ax2.bar(x, subj["V"], color="#888")
    ax2.set_ylabel("# V beats")
    ax2.set_xticks(x, order, rotation=60)
    ax2.set_xlabel("subject_group")
    fig.tight_layout()
    fig.savefig(figdir / "recall_by_subject.png", dpi=150)
    plt.close(fig)


def evaluate(run: Path, models=C.MODELS) -> pd.DataFrame:
    run = Path(run)
    pred = predict(run, models)
    pred.to_csv(run / "predictions.csv", index=False)
    rows = [{"model": m, "description": C.MODEL_DESC[m], **metrics_row(pred[pred["model"] == m])}
            for m in models]
    metrics = pd.DataFrame(rows)
    test = pred[pred["model"] == models[0]]
    metrics["baseline_all_N_accuracy"] = (test["true_label"] == "N").mean()
    metrics.to_csv(run / "metrics.csv", index=False)
    bys = by_subject(pred)
    bys.to_csv(run / "by_subject.csv", index=False)
    pdf, psum = paired(pred)
    pdf.to_csv(run / "paired.csv", index=False)
    psum.to_csv(run / "paired_summary.csv", index=False)
    figdir = run / "figures"
    figdir.mkdir(exist_ok=True)
    plot_confusions(metrics, figdir)
    plot_pr(pred, metrics, figdir)
    plot_by_subject(bys, figdir)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(metrics.drop(columns=["description", "na_note"]).to_string(index=False))
        print(psum.to_string(index=False))
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--models", nargs="+", default=list(C.MODELS), choices=C.MODELS)
    a = ap.parse_args(argv)
    evaluate(Path(a.run), a.models)


if __name__ == "__main__":
    main()
