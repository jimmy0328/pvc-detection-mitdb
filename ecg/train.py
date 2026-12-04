"""訓練 A、B、C 三組模型；只用訓練／驗證集選模與選閾值（規格 §5）。

用法：python -m ecg.train --run runs/v1 --models A B C [--device cpu|auto|mps|cuda]

輸出：models/、config.json、validation.csv（每個候選與每個 epoch 的驗證 AP）
本步驟完全不讀取測試集標籤；選定後凍結設定，才由 ecg.evaluate 跑測試。
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from torch import nn

from . import config as C
from .models import PVCNet, cnn_scores, design_matrix, pick_device, save_model, score_v
from .prepare import apply_scaler, load_features, package_versions


def f1_at(y: np.ndarray, score: np.ndarray, thr: float) -> float:
    pred = score >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def select_threshold(y: np.ndarray, score: np.ndarray, grid=C.THRESHOLDS):
    """0.05–0.95 每 0.01 掃描，取 PVC F1 最高；同分取最接近 0.5，再同分取較小者。"""
    best = None
    for thr in grid:
        f1 = f1_at(y, score, float(thr))
        key = (-round(f1, 12), round(abs(float(thr) - 0.5), 6), float(thr))
        if best is None or key < best[0]:
            best = (key, float(thr), f1)
    return best[1], best[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_lr(name, Xtr, ytr, Xva, yva, seed, log):
    best = None
    for k, c in enumerate(C.LR_C_GRID):
        t0 = time.time()
        m = LogisticRegression(C=c, l1_ratio=0, max_iter=C.LR_MAX_ITER, random_state=seed)
        m.fit(Xtr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Xva)[:, list(m.classes_).index(1)])
        log.append({"model": name, "candidate": k, "param": "C", "value": c, "epoch": "",
                    "val_ap": ap, "train_loss": "", "n_iter": int(m.n_iter_[0]),
                    "seconds": round(time.time() - t0, 2)})
        print(f"  {name} C={c:<5} val AP={ap:.4f} (iter={m.n_iter_[0]})", flush=True)
        if best is None or ap > best["val_ap"]:  # 同分保留較早候選
            best = {"model_obj": m, "val_ap": ap, "params": {"C": c, "penalty": "l2",
                    "max_iter": C.LR_MAX_ITER, "solver": "lbfgs", "class_weight": None},
                    "candidate": k, "epoch": None}
    return best


def train_cnn(rr_tr, w_tr, ytr, rr_va, w_va, yva, seed, device, log, max_epochs):
    best = None
    for k, lr in enumerate(C.CNN_LR_GRID):
        seed_everything(seed)
        net = PVCNet().to(device)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()  # 未加權
        W = torch.from_numpy(w_tr).float()
        R = torch.from_numpy(rr_tr).float()
        Y = torch.from_numpy(ytr.astype(np.float32))
        g = torch.Generator().manual_seed(seed)
        for ep in range(1, max_epochs + 1):
            t0 = time.time()
            net.train()
            perm = torch.randperm(len(Y), generator=g)
            tot = 0.0
            for i in range(0, len(Y), C.CNN_BATCH):
                idx = perm[i:i + C.CNN_BATCH]
                opt.zero_grad()
                loss = loss_fn(net(W[idx].to(device), R[idx].to(device)), Y[idx].to(device))
                loss.backward()
                opt.step()
                tot += loss.item() * len(idx)
            sc = cnn_scores(net, rr_va, w_va, device)
            ap = average_precision_score(yva, sc)
            log.append({"model": "C", "candidate": k, "param": "lr", "value": lr, "epoch": ep,
                        "val_ap": ap, "train_loss": tot / len(Y), "n_iter": "",
                        "seconds": round(time.time() - t0, 2)})
            print(f"  C lr={lr:<7} epoch {ep:2d} loss={tot / len(Y):.4f} val AP={ap:.4f}", flush=True)
            if best is None or ap > best["val_ap"]:  # 同分取較早候選、較早 epoch
                best = {"state": {k_: v.detach().cpu().clone() for k_, v in net.state_dict().items()},
                        "val_ap": ap, "candidate": k, "epoch": ep,
                        "params": {"lr": lr, "optimizer": "Adam", "batch_size": C.CNN_BATCH,
                                   "max_epochs": max_epochs, "loss": "BCEWithLogitsLoss(unweighted)"}}
    net = PVCNet()
    net.load_state_dict(best["state"])
    best["model_obj"] = net.eval()
    return best


def train(run: Path, models=C.MODELS, device: str = "cpu", max_epochs: int = C.CNN_MAX_EPOCHS):
    run = Path(run)
    meta = json.loads((run / "run_meta.json").read_text())
    seed = int(meta["seed"])
    scaler = json.loads((run / "scaler.json").read_text())
    feat, rr, wave = load_features(run)
    rr_s, w_s = apply_scaler(scaler, rr, wave)
    y = feat["y"].to_numpy()
    tr = (feat["split"] == "train").to_numpy()
    va = (feat["split"] == "val").to_numpy()
    dev = pick_device(device)
    print(f"訓練 {len(tr.nonzero()[0])} 拍、驗證 {len(va.nonzero()[0])} 拍；裝置 {dev}；seed {seed}")

    cfg_path = run / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"models": {}}
    val_path = run / "validation.csv"
    old_log = pd.read_csv(val_path) if val_path.exists() else pd.DataFrame()
    log: list[dict] = []
    for name in models:
        print(f"\n== 模型 {name}：{C.MODEL_DESC[name]} ==")
        seed_everything(seed)
        if name in ("A", "B"):
            best = train_lr(name, design_matrix(name, rr_s[tr], w_s[tr]), y[tr],
                            design_matrix(name, rr_s[va], w_s[va]), y[va], seed, log)
        else:
            best = train_cnn(rr_s[tr], w_s[tr], y[tr], rr_s[va], w_s[va], y[va], seed, dev, log,
                             max_epochs)
        m = best["model_obj"]
        path = save_model(run, name, m)
        sc_va = score_v(name, m, rr_s[va], w_s[va])  # 以 CPU 重新推論，與測試路徑一致
        thr, f1 = select_threshold(y[va], sc_va)
        cfg["models"][name] = {
            "description": C.MODEL_DESC[name], "path": str(path.relative_to(run)),
            "params": best["params"], "candidate_index": best["candidate"],
            "selected_epoch": best["epoch"], "val_ap": best["val_ap"],
            "threshold": thr, "val_f1_at_threshold": f1, "decision": "score_V >= threshold",
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        print(f"  ⇒ 選定 {best['params']} epoch={best['epoch']} val AP={best['val_ap']:.4f} "
              f"閾值={thr:.2f} (val F1={f1:.4f})")
    cfg.update({"seed": seed, "device": str(dev), "selection_metric": "validation PVC AP",
                "threshold_rule": "val F1 max over 0.05..0.95 step 0.01; tie → closest 0.5 → smaller",
                "scaler": scaler, "versions": package_versions(), "synthetic": meta["synthetic"],
                "frozen": True})
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    new = pd.DataFrame(log)
    if not old_log.empty:
        old_log = old_log[~old_log["model"].isin(models)]
    allv = pd.concat([old_log, new], ignore_index=True)
    allv["selected"] = False
    for name, mc in cfg["models"].items():
        sel = (allv["model"] == name) & (allv["candidate"] == mc["candidate_index"])
        if mc["selected_epoch"] is not None:
            sel &= allv["epoch"].astype(str) == str(mc["selected_epoch"])
        allv.loc[sel, "selected"] = True
    allv.to_csv(val_path, index=False)
    print(f"\n已寫入 {cfg_path}、{val_path}、{run / 'models'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/v1")
    ap.add_argument("--models", nargs="+", default=list(C.MODELS), choices=C.MODELS)
    ap.add_argument("--device", default="cpu", help="cpu（預設、必要路徑）/ auto / mps / cuda")
    ap.add_argument("--max-epochs", type=int, default=C.CNN_MAX_EPOCHS,
                    help="僅供流程測試縮短；正式實驗請用預設 30")
    a = ap.parse_args(argv)
    train(Path(a.run), a.models, a.device, a.max_epochs)


if __name__ == "__main__":
    main()
