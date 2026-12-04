"""由 run 目錄中的正式結果產生 report.md（規格 §6、§7）。

用法：python -m ecg.report --run runs/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    if isinstance(x, (int, np.integer)):
        return f"{x:,}"
    if isinstance(x, (float, np.floating)):
        return f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame, nd=3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines)


def run_status(run: Path) -> tuple[bool, str]:
    meta = json.loads((run / "run_meta.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    reasons = []
    if meta.get("synthetic"):
        reasons.append("使用合成資料")
    c = cfg["models"].get("C")
    if c and c["params"].get("max_epochs") != C.CNN_MAX_EPOCHS:
        reasons.append(f"C 只訓練最多 {c['params'].get('max_epochs')} epochs（正式為 {C.CNN_MAX_EPOCHS}）")
    missing = [m for m in C.MODELS if m not in cfg["models"]]
    if missing:
        reasons.append(f"缺少模型 {missing}")
    return (not reasons), "；".join(reasons)


def build_report(run: Path) -> str:
    run = Path(run)
    need = ["run_meta.json", "audit.csv", "split_summary.csv", "config.json", "validation.csv",
            "metrics.csv", "by_subject.csv", "paired_summary.csv", "predictions.csv"]
    miss = [f for f in need if not (run / f).exists()]
    if miss:
        raise SystemExit(f"缺少 {miss}；請依序執行 prepare → train → evaluate")
    meta = json.loads((run / "run_meta.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    audit = pd.read_csv(run / "audit.csv", dtype={"record_id": str})
    ssum = pd.read_csv(run / "split_summary.csv")
    val = pd.read_csv(run / "validation.csv")
    met = pd.read_csv(run / "metrics.csv")
    bys = pd.read_csv(run / "by_subject.csv", dtype={"subject_group": str})
    psum = pd.read_csv(run / "paired_summary.csv")
    formal, why = run_status(run)
    m = met.set_index("model")

    L = []
    L.append("# 心搏間隔與心電圖波形對心室早期收縮（PVC）辨識的影響\n")
    if formal:
        L.append(f"> **正式實驗結果**：{C.DATASET_NAME} v{C.DATASET_VERSION}，以下所有測試數字皆來自 "
                 "`predictions.csv`（凍結模型與驗證集選定閾值，同一批未見受試者的測試心搏）。\n")
    else:
        L.append(f"> ⚠️ **流程測試（非正式成績）**：{why}。以下數字只證明流程可執行，"
                 "不可作為研究結論；正式實驗請依 README 以完整 MIT-BIH 資料重跑。\n")
    L.append("離線教學實驗：使用資料庫既有的人工心搏標註位置定位與切窗，標籤僅用於建立目標與核對結果；"
             "波形視窗需要標註點之後 0.35 秒的資料，因此屬於**離線分析**，不是即時偵測。\n")

    # 1 資料
    tot = audit[audit["record_id"] == "TOTAL"].iloc[0]
    excl = audit[(audit["record_id"] != "TOTAL") & audit["note"].fillna("").ne("")]
    L.append("## 1. 資料與稽核\n")
    L.append(f"- 來源：{C.DATASET_NAME} v{C.DATASET_VERSION}（{C.DATASET_PAGE}），"
             f"資料目錄 `{meta['data_dir']}`；導程 MLII（依 `sig_name` 尋找），{C.FS} Hz，單位 mV。")
    L.append(f"- 紀錄數 {len(audit) - 1}；排除（缺 MLII）："
             + (", ".join(f"{r.record_id}（{r.sig_names.replace('|', '/')}）" for r in excl.itertuples())
                or "無") + "。")
    L.append("- 目標：WFDB 原始符號 N=0、V=1（正類）；L、R、F 等其他心搏不併入 N，但保留於時間軸供 RR 計算。")
    L.append("- RR 特徵：[r_i, h_i, r_i/h_i]，h_i 為前 5 個已完成 RR 平均（不含 r_i）；"
             "波形 x[t−90 : t+126]，216 點。\n")
    cols = ["raw", "raw_N", "raw_V", "missing_lead", "non_target", "insufficient_history",
            "nonpositive_rr", "window_out_of_bounds", "non_finite", "included", "included_N", "included_V"]
    L.append("逐層排除（每拍只計一次，各欄加總 = raw）：\n")
    L.append(md_table(pd.DataFrame([tot[cols].astype(int).to_dict()])))
    L.append(f"\n（另忽略非心搏事件註記 {int(tot['non_beat_events_ignored']):,} 筆，如 +、~、!、|）"
             "  逐紀錄明細見 `audit.csv`，逐拍原因見 `beats.csv`。\n")

    # 2 切分
    L.append("## 2. 受試者切分\n")
    L.append(f"StratifiedGroupKFold(n_splits={C.N_SPLITS}, shuffle=True, random_state={meta['seed']})，"
             f"群組為 subject_group（201、202 同組），第 {C.TEST_FOLD} 折測試、第 {C.VAL_FOLD} 折驗證，其餘訓練。"
             "三組受試者零交集，且皆含 N 與 V。\n")
    s2 = ssum[["split", "n_subjects", "n_records", "N", "V", "total", "pvc_ratio"]].copy()
    L.append(md_table(s2, 4))
    L.append("\n測試紀錄：" + str(ssum.set_index("split").at["test", "records"]) + "\n")

    # 3 模型
    L.append("## 3. 模型與選模（僅用驗證集）\n")
    rows = []
    for k in C.MODELS:
        if k not in cfg["models"]:
            continue
        c = cfg["models"][k]
        p = c["params"]
        hp = f"C={p['C']}" if "C" in p else f"lr={p['lr']}, epoch={c['selected_epoch']}"
        rows.append({"模型": k, "輸入與結構": C.MODEL_DESC[k], "選定超參數": hp,
                     "驗證 AP": c["val_ap"], "驗證選定閾值": c["threshold"],
                     "驗證 F1@閾值": c["val_f1_at_threshold"]})
    L.append(md_table(pd.DataFrame(rows), 4))
    L.append(f"\n候選與每 epoch 驗證 AP 見 `validation.csv`（共 {len(val)} 列）。訓練損失皆未加權；"
             f"裝置 `{cfg['device']}`，seed {cfg['seed']}。\n")

    # 4 結果
    L.append("## 4. 測試結果\n")
    base = float(met["baseline_all_N_accuracy"].iloc[0])
    t = met[["model", "N", "V", "TP", "FP", "TN", "FN", "recall_V", "precision_V", "F1_V", "AP_V",
             "accuracy", "threshold"]].rename(columns={"N": "測試N", "V": "測試V", "threshold": "閾值(驗證)"})
    L.append(md_table(t, 4))
    L.append(f"\n「一律猜 N」基準準確率 = {base:.4f}（測試集 N 比例）。混淆矩陣列為真實、欄為預測，軸 [N, V]。")
    notes = met["na_note"].dropna()
    notes = notes[notes != ""]
    if len(notes):
        L.append("NA 說明：" + "；".join(f"{mm}: {n}" for mm, n in zip(met.loc[notes.index, 'model'], notes)))
    L.append("\n| A | B | C |\n|---|---|---|\n| ![](figures/confusion_A.png) | ![](figures/confusion_B.png) "
             "| ![](figures/confusion_C.png) |\n")
    L.append("![PR curves](figures/pr_curves.png)\n")

    L.append("### 成對比較（同一 sample_id）\n")
    L.append(md_table(psum.rename(columns={
        "newly_caught_V": "新增抓到V", "newly_missed_V": "新增漏掉V", "new_false_alarm_N": "N誤報增加",
        "removed_false_alarm_N": "N誤報減少", "net_V_caught": "V淨增", "net_false_alarm_change": "誤報淨變化",
        "both_correct": "兩者皆對", "both_wrong": "兩者皆錯"})))
    L.append("\n改善與惡化的逐拍清單皆列於 `paired.csv`（不只列改善案例）。\n")

    L.append("### 按受試者\n")
    L.append("![recall by subject](figures/recall_by_subject.png)\n")
    piv = bys.pivot(index="subject_group", columns="model", values="recall_V")
    nv = bys.drop_duplicates("subject_group").set_index("subject_group")[["records", "N", "V"]]
    tab = nv.join(piv.add_prefix("recall_")).reset_index().sort_values("V", ascending=False)
    L.append(md_table(tab))
    L.append("\n沒有 V 的受試者召回率記為 NA。\n")

    # 5 問題回答
    L.append("## 5. 研究問題回答\n")

    def pr(a, b):
        r = psum.set_index("comparison").loc[f"{a}->{b}"]
        return (f"recall {fmt(m.at[a, 'recall_V'])} → {fmt(m.at[b, 'recall_V'])}，"
                f"precision {fmt(m.at[a, 'precision_V'])} → {fmt(m.at[b, 'precision_V'])}，"
                f"AP {fmt(m.at[a, 'AP_V'])} → {fmt(m.at[b, 'AP_V'])}；新增抓到 {int(r.newly_caught_V)} 拍 V、"
                f"新增漏掉 {int(r.newly_missed_V)} 拍 V；N 誤報增加 {int(r.new_false_alarm_N)}、"
                f"減少 {int(r.removed_false_alarm_N)}")
    if {"A", "B"} <= set(m.index):
        L.append(f"- **A → B（加入波形，固定邏輯斯迴歸）**：{pr('A', 'B')}。")
    if {"B", "C"} <= set(m.index):
        L.append(f"- **B → C（相同資訊，CNN 學局部波形）**：{pr('B', 'C')}。")
    L.append("- **多抓到的 PVC 是否伴隨更多誤報**：見上表「N誤報增加／減少」與各模型 FP；"
             f"測試集 N 為 {int(m['N'].iloc[0]):,} 拍，因此 FP 的絕對數比 accuracy 更能反映誤報負擔"
             f"（accuracy 基準已有 {base:.3f}）。")
    L.append("- 以上為單一切分、單一 seed 的點估計，未做信賴區間；受試者數少時，逐人結果差異大。\n")

    # 6 限制
    L.append("## 6. 限制\n")
    L.append(f"- **受試者規模小**：全庫僅 47 位受試者，測試集只有 {int(ssum.set_index('split').at['test', 'n_subjects'])} 組，"
             "結果受個別受試者影響大，且資料多來自 1975–1979 年的單一醫院。")
    L.append("- **依賴人工心搏位置**：RR 與切窗都使用資料庫人工標註的 R 波位置；實際系統需先自動偵測 QRS，"
             "偵測誤差會直接影響 RR 與波形對齊。")
    L.append("- **僅涵蓋 N/V 兩類**：L、R、A、F 等心搏被排除在評估之外（但仍參與 RR 計算），"
             "因此結果不能推論到多類心律不整分類或臨床診斷。")
    L.append("- 波形需要標註點後 0.35 秒，屬離線分析；只用 MLII 單一導程。\n")

    # 7 報告架構
    L.append("## 7. 課堂報告建議（12 分鐘）\n")
    L.append("| 時間 | 內容 | 素材 |\n|---|---|---|")
    L.append("| 1 分 | 問題：RR 與波形對 PVC 辨識各貢獻多少？V 為正類 | 本報告 §5 |")
    L.append("| 2 分 | 資料與受試者切分：MIT-BIH、MLII、逐層稽核、201/202 同組、零交集 | §1、§2 表 |")
    L.append("| 3 分 | 模型對照：A（RR→LR）、B（RR+波形→LR）、C（CNN+RR）；驗證集選模與閾值 | §3 表 |")
    L.append("| 4 分 | 結果：主表、混淆矩陣、PR 曲線、成對比較、逐人召回率；Streamlit 現場展示 | §4、`app.py` |")
    L.append("| 2 分 | 限制與討論：受試者規模、依賴人工心搏位置、僅 N/V 兩類 | §6 |\n")

    # 8 重現
    v = cfg.get("versions", {})
    L.append("## 8. 重現資訊\n")
    L.append(f"- 套件版本：{', '.join(f'{k} {val_}' for k, val_ in v.items())}")
    L.append("- 重跑指令見 README.md。")
    L.append(f"\n資料引用：Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. "
             "IEEE Eng in Med and Biol 20(3):45-50 (2001). Goldberger AL, et al. PhysioBank, "
             "PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220 (2000).\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="runs/v1")
    a = ap.parse_args(argv)
    run = Path(a.run)
    (run / "report.md").write_text(build_report(run), encoding="utf-8")
    formal, why = run_status(run)
    print(f"已寫入 {run / 'report.md'}" + ("" if formal else f"（流程測試：{why}）"))


if __name__ == "__main__":
    main()
