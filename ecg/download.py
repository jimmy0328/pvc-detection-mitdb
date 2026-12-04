"""下載 MIT-BIH Arrhythmia Database v1.0.0（規格 §2）。

- 先下載到 *.part，完成並通過檢查後才改名，中斷不會留下被視為成功的殘缺檔。
- 已存在且可讀、大小正確的檔案直接重用（支援離線重跑）。

用法：python -m ecg.download --dest data/mitdb [--records 100 101]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import wfdb

from .config import DATASET_URL, DATASET_VERSION

_BYTES_PER_SAMPLE = {"212": 1.5, "16": 2, "80": 1, "61": 2, "160": 2}


def expected_dat_size(hea_path: Path) -> int | None:
    """依 header 推算 .dat 的位元組數；格式未知時回傳 None。"""
    h = wfdb.rdheader(str(hea_path.with_suffix("")))
    fmts = {str(f) for f in h.fmt}
    if len(fmts) != 1 or next(iter(fmts)) not in _BYTES_PER_SAMPLE:
        return None
    total = h.sig_len * h.n_sig * _BYTES_PER_SAMPLE[next(iter(fmts))]
    offset = max(int(b or 0) for b in (h.byte_offset or [0]))
    return int(round(total)) + offset


def record_is_complete(dest: Path, rec: str) -> tuple[bool, str]:
    hea, dat, atr = (dest / f"{rec}.{ext}" for ext in ("hea", "dat", "atr"))
    for p in (hea, dat, atr):
        if not p.exists() or p.stat().st_size == 0:
            return False, f"缺檔 {p.name}"
    try:
        exp = expected_dat_size(hea)
        if exp is not None and dat.stat().st_size != exp:
            return False, f"{dat.name} 大小 {dat.stat().st_size} != 預期 {exp}"
        wfdb.rdann(str(dest / rec), "atr")
    except Exception as e:  # noqa: BLE001
        return False, f"無法讀取：{e}"
    return True, "ok"


def _fetch(url: str, out: Path, retries: int = 3) -> None:
    tmp = out.with_name(out.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ecg-pvc-course-project"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                expected = r.headers.get("Content-Length")
                n = 0
                while chunk := r.read(1 << 16):
                    f.write(chunk)
                    n += len(chunk)
            if expected is not None and n != int(expected):
                raise IOError(f"下載不完整 {n}/{expected} bytes")
            os.replace(tmp, out)
            return
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"下載失敗 {url}: {e}") from e
            time.sleep(2 * attempt)


def download(dest: Path, records: list[str] | None = None, base_url: str = DATASET_URL) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    rec_file = dest / "RECORDS"
    if not rec_file.exists():
        _fetch(base_url + "RECORDS", rec_file)
    all_recs = [r.strip() for r in rec_file.read_text().split() if r.strip()]
    todo = records or all_recs
    failed = []
    for i, rec in enumerate(todo, 1):
        ok, why = record_is_complete(dest, rec)
        if ok:
            print(f"[{i}/{len(todo)}] {rec} 已存在，重用")
            continue
        print(f"[{i}/{len(todo)}] {rec} 下載中（{why}）", flush=True)
        try:
            for ext in ("hea", "dat", "atr"):
                _fetch(f"{base_url}{rec}.{ext}", dest / f"{rec}.{ext}")
            ok, why = record_is_complete(dest, rec)
            if not ok:
                raise RuntimeError(why)
        except Exception as e:  # noqa: BLE001
            print(f"  ✗ {rec}: {e}", file=sys.stderr)
            failed.append(rec)
    (dest / "SOURCE.json").write_text(json.dumps({
        "dataset": "MIT-BIH Arrhythmia Database", "version": DATASET_VERSION,
        "url": base_url, "records": all_recs,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    if failed:
        raise SystemExit(f"以下紀錄未完成：{failed}（可重新執行以續傳）")
    print(f"完成：{len(todo)} 筆紀錄位於 {dest}")
    return todo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="data/mitdb")
    ap.add_argument("--records", nargs="*", default=None)
    ap.add_argument("--base-url", default=DATASET_URL)
    a = ap.parse_args(argv)
    download(Path(a.dest), a.records, a.base_url)


if __name__ == "__main__":
    main()
