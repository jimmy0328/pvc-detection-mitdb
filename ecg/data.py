"""讀取紀錄、選導程、建立心搏時間軸、RR 特徵與波形切窗（規格 §2、§3）。

這些函式皆為純函式或只讀檔，方便單元測試。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from .config import BEAT_SYMBOLS, FS, LEAD, N_HISTORY, POST, PRE, TARGET_SYMBOLS

# 排除原因（逐層、每筆只計一次）
REASON_MISSING_LEAD = "missing_lead"
REASON_NON_TARGET = "non_target"
REASON_HISTORY = "insufficient_history"
REASON_RR_INVALID = "nonpositive_rr"
REASON_OOB = "window_out_of_bounds"
REASON_NONFINITE = "non_finite"
INCLUDED = "included"
REASON_ORDER = (REASON_MISSING_LEAD, REASON_NON_TARGET, REASON_HISTORY,
                REASON_RR_INVALID, REASON_OOB, REASON_NONFINITE, INCLUDED)


class LeadNotFound(Exception):
    pass


class SamplingRateError(Exception):
    pass


def select_lead(sig_names: list[str], lead: str = LEAD) -> int:
    """依名稱尋找導程欄位（不可假設 MLII 一定在第 0 欄，例如紀錄 114）。"""
    names = [str(s).strip() for s in sig_names]
    if lead not in names:
        raise LeadNotFound(f"找不到導程 {lead}，可用導程為 {names}")
    return names.index(lead)


def check_fs(fs: float, record_id: str = "?", expected: int = FS) -> None:
    if abs(float(fs) - expected) > 1e-6:
        raise SamplingRateError(f"紀錄 {record_id} 取樣率 {fs} Hz，預期 {expected} Hz")


@dataclass
class Record:
    record_id: str
    signal: np.ndarray | None  # MLII，單位 mV；缺導程時為 None
    fs: float
    sig_names: list[str]
    ann_samples: np.ndarray
    ann_symbols: np.ndarray
    lead_error: str | None = None


def load_record(data_dir: Path | str, record_id: str, read_signal: bool = True) -> Record:
    path = str(Path(data_dir) / str(record_id))
    hdr = wfdb.rdheader(path)
    check_fs(hdr.fs, record_id)
    ann = wfdb.rdann(path, "atr")
    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = np.asarray(ann.symbol, dtype=object)
    try:
        ch = select_lead(hdr.sig_name)
    except LeadNotFound as e:
        return Record(record_id, None, hdr.fs, list(hdr.sig_name), samples, symbols, str(e))
    sig = None
    if read_signal:
        rec = wfdb.rdrecord(path, channels=[ch], physical=True)
        units = (rec.units or ["mV"])[0]
        if units.lower() != "mv":
            raise ValueError(f"紀錄 {record_id} 導程 {LEAD} 單位為 {units}，預期 mV")
        sig = rec.p_signal[:, 0].astype(np.float64)
    return Record(record_id, sig, hdr.fs, list(hdr.sig_name), samples, symbols)


def beat_timeline(samples, symbols, beat_symbols=BEAT_SYMBOLS) -> pd.DataFrame:
    """單一紀錄的完整心搏時間軸：只保留白名單心搏符號，依取樣點排序。"""
    df = pd.DataFrame({"sample_index": np.asarray(samples, dtype=np.int64),
                       "symbol": np.asarray(symbols, dtype=object)})
    df = df[df["symbol"].isin(set(beat_symbols))]
    return df.sort_values("sample_index", kind="stable").reset_index(drop=True)


def rr_features(beat_samples: np.ndarray, fs: float = FS, n_hist: int = N_HISTORY):
    """對時間軸上每拍計算 [r_i, h_i, r_i/h_i]。

    r_i = (t_i - t_{i-1}) / fs；h_i = 前 n_hist 個已完成 RR（r_{i-1}..r_{i-n_hist}）平均，不含 r_i。
    只用過去的心搏位置，不使用下一拍。

    回傳 (feats[n,3]（無法計算者為 NaN）, reason[n]（None 表示可計算）)。
    """
    t = np.asarray(beat_samples, dtype=np.float64)
    n = len(t)
    feats = np.full((n, 3), np.nan)
    reason = np.full(n, None, dtype=object)
    rr = np.full(n, np.nan)
    if n > 1:
        rr[1:] = np.diff(t) / fs
    for i in range(n):
        if i < n_hist + 1:  # 需要 r_i 與其前 n_hist 個間隔
            reason[i] = REASON_HISTORY
            continue
        window = rr[i - n_hist:i + 1]  # r_{i-5}..r_i
        if not np.all(np.isfinite(window)) or np.any(window <= 0):
            reason[i] = REASON_RR_INVALID
            continue
        r_i = rr[i]
        h_i = rr[i - n_hist:i].mean()
        feats[i] = (r_i, h_i, r_i / h_i)
    return feats, reason


def extract_window(signal: np.ndarray, t: int, pre: int = PRE, post: int = POST):
    """回傳 (window 或 None, 排除原因或 None)。x[t-pre : t+post]，左閉右開。"""
    lo, hi = int(t) - pre, int(t) + post
    if lo < 0 or hi > len(signal):
        return None, REASON_OOB
    w = np.asarray(signal[lo:hi], dtype=np.float64)
    if not np.all(np.isfinite(w)):
        return None, REASON_NONFINITE
    return w, None


def process_record(rec: Record):
    """處理單一紀錄：回傳 (beats_df 含每拍排除原因, waves[n_included, 216])。"""
    tl = beat_timeline(rec.ann_samples, rec.ann_symbols)
    tl.insert(0, "record_id", rec.record_id)
    tl["is_target"] = tl["symbol"].isin(TARGET_SYMBOLS.keys())
    tl["reason"] = None
    for c in ("rr", "rr_hist", "rr_ratio"):
        tl[c] = np.nan
    if rec.signal is None:
        tl["reason"] = REASON_MISSING_LEAD
        return tl, np.empty((0, PRE + POST))
    feats, rr_reason = rr_features(tl["sample_index"].to_numpy(), rec.fs)
    tl[["rr", "rr_hist", "rr_ratio"]] = feats
    waves = []
    reasons = []
    for i, row in enumerate(tl.itertuples(index=False)):
        if not row.is_target:
            reasons.append(REASON_NON_TARGET)
            continue
        if rr_reason[i] is not None:
            reasons.append(rr_reason[i])
            continue
        w, why = extract_window(rec.signal, row.sample_index)
        if why is not None:
            reasons.append(why)
            continue
        reasons.append(INCLUDED)
        waves.append(w)
    tl["reason"] = reasons
    waves = np.vstack(waves) if waves else np.empty((0, PRE + POST))
    return tl, waves
