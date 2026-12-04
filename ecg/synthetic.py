"""產生 WFDB 格式的合成小型資料集，只用於「流程測試」（smoke test）。

資料目錄會放置 SYNTHETIC_DATA 標記檔，prepare/report/app 會據此明確標示「非正式成績」。

用法：python -m ecg.synthetic --dest data/synthetic --records 12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import wfdb

from .config import FS, SYNTHETIC_MARKER


def _beat_shape(kind: str, rng) -> np.ndarray:
    t = np.arange(-90, 126) / FS
    if kind == "V":  # 寬、反向、無 P 波
        return (-1.2 * np.exp(-(t / 0.035) ** 2) + 0.5 * np.exp(-((t - 0.12) / 0.05) ** 2)) \
            * rng.uniform(0.8, 1.2)
    p = 0.15 * np.exp(-((t + 0.16) / 0.025) ** 2)
    qrs = 1.0 * np.exp(-(t / 0.012) ** 2) - 0.15 * np.exp(-((t - 0.03) / 0.01) ** 2)
    tw = 0.3 * np.exp(-((t - 0.25) / 0.04) ** 2)
    return (p + qrs + tw) * rng.uniform(0.9, 1.1)


def make_record(dest: Path, rid: str, rng, seconds: int = 120, pvc_rate: float = 0.1,
                lead_order=("MLII", "V5")) -> None:
    n = seconds * FS
    sig = rng.normal(0, 0.02, n)
    samples, symbols = [0], ["+"]
    t = int(0.5 * FS)
    base_rr = rng.uniform(0.7, 1.0)
    while t < n - FS:
        r = rng.random()
        kind = "V" if r < pvc_rate else ("A" if r < pvc_rate + 0.03 else "N")
        shape = _beat_shape("V" if kind == "V" else "N", rng)
        lo = t - 90
        if lo >= 0 and t + 126 <= n:
            sig[lo:t + 126] += shape
        samples.append(t)
        symbols.append(kind)
        if rng.random() < 0.01:
            samples.append(t + 30)
            symbols.append("~")
        nxt = base_rr * rng.uniform(0.95, 1.05)
        if kind in ("V", "A"):
            nxt *= 1.3  # 代償性停頓
        # 下一拍若是早期收縮則提早
        t += int(nxt * FS * (0.65 if rng.random() < pvc_rate else 1.0))
    other = rng.normal(0, 0.05, n)
    chans = {"MLII": sig, "V5": other, "V1": other}
    p = np.column_stack([chans[name] for name in lead_order])
    wfdb.wrsamp(rid, fs=FS, units=["mV"] * len(lead_order), sig_name=list(lead_order),
                p_signal=p, fmt=["212"] * len(lead_order), adc_gain=[200] * len(lead_order),
                baseline=[1024] * len(lead_order), write_dir=str(dest))
    wfdb.wrann(rid, "atr", np.asarray(samples), symbol=symbols, write_dir=str(dest))


def make_dataset(dest: Path, n_records: int = 12, seed: int = 0, seconds: int = 120) -> list[str]:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = [str(900 + i) for i in range(n_records)]
    for i, rid in enumerate(ids):
        order = ("V5", "MLII") if i == 1 else ("V5", "V1") if i == 2 else ("MLII", "V5")
        make_record(dest, rid, rng, seconds=seconds, pvc_rate=rng.uniform(0.05, 0.2), lead_order=order)
    (dest / "RECORDS").write_text("\n".join(ids) + "\n")
    (dest / SYNTHETIC_MARKER).write_text("合成資料，僅供流程測試，不可作為正式成績。\n")
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="data/synthetic")
    ap.add_argument("--records", type=int, default=12)
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    ids = make_dataset(Path(a.dest), a.records, a.seed, a.seconds)
    print(f"已產生 {len(ids)} 筆合成紀錄於 {a.dest}（流程測試用）")


if __name__ == "__main__":
    main()
