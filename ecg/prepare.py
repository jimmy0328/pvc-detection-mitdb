"""資料準備：心搏時間軸、RR、波形、稽核表、受試者切分與縮放統計（規格 §2–§4）。

用法：python -m ecg.prepare --data data/mitdb --run runs/v1 --seed 42

輸出（皆在 --run 目錄）：
  beats.csv           每個白名單心搏一列與其排除原因（可追溯）
  audit.csv           逐紀錄與總計的逐層排除計數
  features.csv/.npz   共同樣本（固定排序與 sample_id），RR 與 216 點波形
  split.csv           sample_id → train/val/test（重跑時沿用，不覆寫）
  split_summary.csv   各組受試者數、紀錄數、N/V 拍數、PVC 比例
  scaler.json         僅以訓練集擬合的縮放統計
  run_meta.json       資料來源、是否為合成資料、seed、套件版本
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .data import INCLUDED, REASON_ORDER, load_record, process_record


class SplitError(Exception):
    pass


def list_records(data_dir: Path) -> list[str]:
    rec_file = data_dir / "RECORDS"
    if rec_file.exists():
        return [r.strip() for r in rec_file.read_text().split() if r.strip()]
    return sorted(p.stem for p in data_dir.glob("*.hea"))


def is_synthetic(data_dir: Path) -> bool:
    return (data_dir / C.SYNTHETIC_MARKER).exists()


def package_versions() -> dict:
    import sklearn, wfdb  # noqa: E401
    v = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
         "scikit-learn": sklearn.__version__, "wfdb": wfdb.__version__, "platform": platform.platform()}
    try:
        import torch
        v["torch"] = torch.__version__
    except ImportError:
        pass
    return v


def build_dataset(data_dir: Path):
    recs = list_records(data_dir)
    if not recs:
        raise SystemExit(f"{data_dir} 中找不到紀錄；請先執行 python -m ecg.download 或指定本機資料目錄")
    all_beats, all_waves, audit_rows = [], [], []
    for rid in recs:
        rec = load_record(data_dir, rid)
        beats, waves = process_record(rec)
        n_events = int(len(rec.ann_symbols) - len(beats))
        all_beats.append(beats)
        all_waves.append(waves)
        counts = beats["reason"].value_counts()
        inc = beats[beats["reason"] == INCLUDED]
        row = {"record_id": rid, "subject_group": C.subject_group(rid),
               "sig_names": "|".join(rec.sig_names), "non_beat_events_ignored": n_events,
               "raw": len(beats), "raw_N": int((beats["symbol"] == "N").sum()),
               "raw_V": int((beats["symbol"] == "V").sum())}
        for r in REASON_ORDER:
            row[r] = int(counts.get(r, 0))
        row["included_N"] = int((inc["symbol"] == "N").sum())
        row["included_V"] = int((inc["symbol"] == "V").sum())
        row["note"] = rec.lead_error or ""
        audit_rows.append(row)
        print(f"  {rid}: raw={row['raw']} included={row[INCLUDED]} {row['note']}", flush=True)
    beats = pd.concat(all_beats, ignore_index=True)
    waves = np.vstack(all_waves)
    audit = pd.DataFrame(audit_rows)
    total = audit.drop(columns=["record_id", "subject_group", "sig_names", "note"]).sum()
    total_row = {"record_id": "TOTAL", "subject_group": "", "sig_names": "",
                 "note": f"排除紀錄：{','.join(audit.loc[audit['note'] != '', 'record_id'])}"}
    audit = pd.concat([audit, pd.DataFrame([{**total.to_dict(), **total_row}])], ignore_index=True)
    # 每拍只計一次：各原因加總必須等於 raw
    assert (audit[list(REASON_ORDER)].sum(axis=1) == audit["raw"]).all(), "audit 計數不一致"

    feat = beats[beats["reason"] == INCLUDED].copy()
    assert len(feat) == len(waves)
    feat["subject_group"] = feat["record_id"].map(C.subject_group)
    feat["y"] = feat["symbol"].map(C.TARGET_SYMBOLS).astype(int)
    feat["sample_id"] = feat["record_id"].astype(str) + "_" + feat["sample_index"].astype(str)
    # 固定排序：紀錄 ID、取樣點
    order = np.lexsort((feat["sample_index"].to_numpy(), feat["record_id"].astype(str).to_numpy()))
    feat = feat.iloc[order].reset_index(drop=True)
    waves = waves[order]
    assert feat["sample_id"].is_unique
    cols = ["sample_id", "record_id", "subject_group", "sample_index", "symbol", "y",
            "rr", "rr_hist", "rr_ratio"]
    return beats, audit, feat[cols], waves


def make_split(feat: pd.DataFrame, seed: int) -> pd.DataFrame:
    sgkf = StratifiedGroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=seed)
    fold = np.full(len(feat), -1)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(feat)), feat["y"], feat["subject_group"])):
        fold[idx] = k
    split = np.where(fold == C.TEST_FOLD, "test", np.where(fold == C.VAL_FOLD, "val", "train"))
    out = feat[["sample_id", "record_id", "subject_group", "sample_index"]].copy()
    out["true_label"] = feat["symbol"].to_numpy()
    out["fold"] = fold
    out["split"] = split
    return out


def validate_split(split: pd.DataFrame) -> None:
    """三組受試者零交集，且每組 N、V 均存在；否則拒絕訓練。"""
    groups = {s: set(split.loc[split["split"] == s, "subject_group"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = groups[a] & groups[b]
        if inter:
            raise SplitError(f"{a} 與 {b} 受試者重疊：{sorted(inter)}")
    for s in ("train", "val", "test"):
        labels = set(split.loc[split["split"] == s, "true_label"])
        missing = {"N", "V"} - labels
        if missing:
            raise SplitError(
                f"{s} 缺少類別 {sorted(missing)}：該組 recall/precision/AP 不可計算。"
                "請重新設計切分（例如調整 n_splits 或分層方式）後再訓練；不可依測試成績挑選 seed。")
    if (split.groupby("subject_group")["split"].nunique() > 1).any():
        raise SplitError("同一受試者被分到多個組別")


def split_summary(split: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in ("train", "val", "test"):
        d = split[split["split"] == s]
        n_n, n_v = int((d["true_label"] == "N").sum()), int((d["true_label"] == "V").sum())
        rows.append({"split": s, "n_subjects": d["subject_group"].nunique(),
                     "n_records": d["record_id"].nunique(),
                     "records": " ".join(sorted(d["record_id"].astype(str).unique())),
                     "N": n_n, "V": n_v, "total": n_n + n_v,
                     "pvc_ratio": n_v / (n_n + n_v) if n_n + n_v else float("nan")})
    return pd.DataFrame(rows)


def fit_scaler(rr: np.ndarray, wave: np.ndarray, train_mask: np.ndarray) -> dict:
    """RR 三欄各自標準化；波形用訓練集全部點的單一 mean/std。零標準差以 1 取代。"""
    rr_tr, w_tr = rr[train_mask], wave[train_mask]
    rr_mean, rr_std = rr_tr.mean(axis=0), rr_tr.std(axis=0)
    rr_std = np.where(rr_std == 0, 1.0, rr_std)
    w_mean, w_std = float(w_tr.mean()), float(w_tr.std())
    w_std = 1.0 if w_std == 0 else w_std
    return {"fit_on": "train", "n_train": int(train_mask.sum()),
            "rr_cols": ["rr", "rr_hist", "rr_ratio"],
            "rr_mean": rr_mean.tolist(), "rr_std": rr_std.tolist(),
            "wave_mean": w_mean, "wave_std": w_std}


def apply_scaler(scaler: dict, rr: np.ndarray, wave: np.ndarray):
    rr_s = (rr - np.asarray(scaler["rr_mean"])) / np.asarray(scaler["rr_std"])
    w_s = (wave - scaler["wave_mean"]) / scaler["wave_std"]
    return rr_s.astype(np.float32), w_s.astype(np.float32)


def load_features(run: Path):
    """讀回共同樣本：feat DataFrame（含 split）、rr、wave（皆未縮放）。"""
    feat = pd.read_csv(run / "features.csv", dtype={"record_id": str, "subject_group": str})
    z = np.load(run / "features.npz", allow_pickle=False)
    split = pd.read_csv(run / "split.csv", dtype={"record_id": str, "subject_group": str})
    assert (z["sample_id"] == feat["sample_id"].to_numpy()).all(), "features.npz 與 features.csv 不一致"
    feat = feat.merge(split[["sample_id", "split"]], on="sample_id", how="left", validate="1:1")
    assert feat["split"].notna().all(), "有樣本沒有 split"
    return feat, z["rr"], z["wave"]


def prepare(data_dir: Path, run: Path, seed: int = 42, force_split: bool = False) -> None:
    data_dir, run = Path(data_dir), Path(run)
    run.mkdir(parents=True, exist_ok=True)
    print(f"讀取 {data_dir} ...")
    beats, audit, feat, waves = build_dataset(data_dir)
    beats.to_csv(run / "beats.csv", index=False)
    audit.to_csv(run / "audit.csv", index=False)
    feat.to_csv(run / "features.csv", index=False)
    rr = feat[["rr", "rr_hist", "rr_ratio"]].to_numpy(np.float64)
    np.savez_compressed(run / "features.npz", sample_id=feat["sample_id"].to_numpy().astype(str),
                        rr=rr, wave=waves)

    split_path = run / "split.csv"
    if split_path.exists() and not force_split:
        split = pd.read_csv(split_path, dtype={"record_id": str, "subject_group": str})
        if set(split["sample_id"]) != set(feat["sample_id"]):
            raise SystemExit(f"{split_path} 與目前樣本不一致；請改用新的 --run 目錄，或加 --force-split")
        split = split.set_index("sample_id").loc[feat["sample_id"]].reset_index()
        print(f"沿用既有切分 {split_path}")
    else:
        split = make_split(feat, seed)
        validate_split(split)
        split.to_csv(split_path, index=False)
    validate_split(split)
    summary = split_summary(split)
    summary.to_csv(run / "split_summary.csv", index=False)

    train_mask = (split["split"] == "train").to_numpy()
    scaler = fit_scaler(rr, waves, train_mask)
    (run / "scaler.json").write_text(json.dumps(scaler, indent=2))

    meta = {"data_dir": str(data_dir.resolve()), "synthetic": is_synthetic(data_dir),
            "dataset": C.DATASET_NAME, "dataset_version": C.DATASET_VERSION,
            "dataset_url": C.DATASET_PAGE, "seed": seed,
            "split": {"method": "StratifiedGroupKFold", "n_splits": C.N_SPLITS, "shuffle": True,
                      "random_state": seed, "test_fold": C.TEST_FOLD, "val_fold": C.VAL_FOLD},
            "window": {"pre": C.PRE, "post": C.POST, "fs": C.FS},
            "beat_symbols": list(C.BEAT_SYMBOLS), "n_samples": len(feat),
            "versions": package_versions()}
    (run / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    tot = audit.iloc[-1]
    print(f"\n稽核：raw={tot['raw']} (N={tot['raw_N']}, V={tot['raw_V']})  納入={tot[INCLUDED]} "
          f"(N={tot['included_N']}, V={tot['included_V']})")
    print(summary.drop(columns="records").to_string(index=False))
    if meta["synthetic"]:
        print("\n⚠ 合成資料：僅供流程測試，不是正式成績")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/mitdb")
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-split", action="store_true", help="重新產生 split.csv（會覆寫本 run 的切分）")
    a = ap.parse_args(argv)
    prepare(Path(a.data), Path(a.run), a.seed, a.force_split)


if __name__ == "__main__":
    main()
