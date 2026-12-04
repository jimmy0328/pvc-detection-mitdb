"""資料契約測試：RR、時間軸、切窗、導程、受試者分組、縮放、切分（規格 §8）。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg import config as C
from ecg.data import (INCLUDED, REASON_HISTORY, REASON_MISSING_LEAD, REASON_NON_TARGET,
                      REASON_NONFINITE, REASON_OOB, REASON_RR_INVALID, LeadNotFound,
                      Record, SamplingRateError, beat_timeline, check_fs, extract_window,
                      load_record, process_record, rr_features, select_lead)
from ecg.prepare import SplitError, fit_scaler, make_split, validate_split
from ecg.synthetic import make_record


def test_beat_whitelist_config():
    assert set(C.BEAT_SYMBOLS) == set("NLRAaJSVFejE/fQ")
    for ev in "+~!|\"x[]":
        assert ev not in C.BEAT_SYMBOLS
    assert C.TARGET_SYMBOLS == {"N": 0, "V": 1}


# 最小序列：含非心搏事件、N、其他心搏（L、A）、V
SEQ = [(0, "+"), (100, "N"), (460, "N"), (820, "L"), (1180, "N"), (1250, "~"),
       (1540, "N"), (1900, "N"), (2160, "A"), (2340, "V"), (2800, "!"), (2900, "N")]


def _timeline():
    s, y = zip(*SEQ)
    return beat_timeline(np.array(s), np.array(y, dtype=object))


def test_timeline_drops_events_keeps_other_beats():
    tl = _timeline()
    assert list(tl["symbol"]) == ["N", "N", "L", "N", "N", "N", "A", "V", "N"]
    # 未排序輸入也會依取樣點排序
    s, y = zip(*SEQ[::-1])
    tl2 = beat_timeline(np.array(s), np.array(y, dtype=object))
    assert list(tl2["sample_index"]) == list(tl["sample_index"])


def test_rr_uses_other_beats_and_ignores_events():
    tl = _timeline()
    f, why = rr_features(tl["sample_index"].to_numpy(), fs=360)
    # 前 6 拍（index 0..5）歷史不足
    assert all(w == REASON_HISTORY for w in why[:6])
    # index 6 = A：r = (2160-1900)/360；歷史 = 前 5 個間隔（包含 L 造成的間隔）
    assert why[6] is None
    np.testing.assert_allclose(f[6, 0], 260 / 360)
    np.testing.assert_allclose(f[6, 1], np.mean([360, 360, 360, 360, 360]) / 360)
    # index 7 = V：上一拍是 A（其他心搏），不是 N@1900，也不是事件 ~
    np.testing.assert_allclose(f[7, 0], (2340 - 2160) / 360)
    np.testing.assert_allclose(f[7, 1], np.mean([360, 360, 360, 360, 260]) / 360)
    np.testing.assert_allclose(f[7, 2], f[7, 0] / f[7, 1])
    # 最後一拍 N@2900：事件 ! 不影響，上一拍是 V
    np.testing.assert_allclose(f[8, 0], (2900 - 2340) / 360)


def test_rr_removing_other_beat_changes_interval():
    """若錯誤地先刪除 A，V 的 RR 會改變 → 證明其他心搏必須保留。"""
    tl = _timeline()
    keep = tl[tl["symbol"] != "A"]
    f_wrong, _ = rr_features(keep["sample_index"].to_numpy())
    f, _ = rr_features(tl["sample_index"].to_numpy())
    assert not np.isclose(f_wrong[6, 0], f[7, 0])


def test_rr_no_future_leakage():
    tl = _timeline()
    t = tl["sample_index"].to_numpy()
    f1, _ = rr_features(t)
    t2 = t.copy()
    t2[-1] += 500  # 只改最後一拍
    f2, _ = rr_features(t2)
    np.testing.assert_array_equal(f1[:-1], f2[:-1])


def test_rr_nonpositive_interval_excluded():
    t = np.array([0, 360, 720, 1080, 1440, 1800, 1800, 2160, 2520, 2880, 3240, 3600, 3960])
    _, why = rr_features(t)
    assert why[6] == REASON_RR_INVALID  # 重複位置 → r_i = 0
    assert why[7] == REASON_RR_INVALID  # 歷史中含 0 間隔
    assert why[12] is None


def test_window_bounds_and_nonfinite():
    x = np.arange(1000, dtype=float)
    w, why = extract_window(x, 90)
    assert why is None and len(w) == 216 and w[0] == 0 and w[90] == 90 and w[-1] == 215
    assert extract_window(x, 89) == (None, REASON_OOB)
    assert extract_window(x, 1000 - 126)[1] is None
    assert extract_window(x, 1000 - 125) == (None, REASON_OOB)
    x[500] = np.nan
    assert extract_window(x, 520) == (None, REASON_NONFINITE)


def test_process_record_reasons_traceable():
    s, y = zip(*SEQ)
    sig = np.zeros(3000)
    rec = Record("999", sig, 360, ["MLII", "V5"], np.array(s), np.array(y, dtype=object))
    beats, waves = process_record(rec)
    reasons = dict(zip(beats["sample_index"], beats["reason"]))
    assert reasons[100] == REASON_HISTORY
    assert reasons[820] == REASON_NON_TARGET  # L 不併入 N
    assert reasons[1540] == REASON_HISTORY  # 第 5 個 index，歷史不足
    assert reasons[2160] == REASON_NON_TARGET  # A
    assert reasons[2340] == INCLUDED  # V
    assert reasons[2900] == REASON_OOB  # 2900+126 > 3000
    assert len(waves) == 1
    # 缺導程
    rec2 = Record("998", None, 360, ["V5", "V2"], np.array(s), np.array(y, dtype=object), "no MLII")
    b2, w2 = process_record(rec2)
    assert (b2["reason"] == REASON_MISSING_LEAD).all() and len(w2) == 0


def test_select_lead_by_name():
    assert select_lead(["MLII", "V5"]) == 0
    assert select_lead(["V5", "MLII"]) == 1  # 如紀錄 114
    with pytest.raises(LeadNotFound):
        select_lead(["V5", "V2"])  # 如紀錄 102、104


def test_sampling_rate_check():
    check_fs(360, "100")
    with pytest.raises(SamplingRateError):
        check_fs(250, "x")


def test_load_record_swapped_and_missing_lead(tmp_path: Path):
    rng = np.random.default_rng(1)
    make_record(tmp_path, "801", rng, seconds=20, lead_order=("MLII", "V5"))
    rng = np.random.default_rng(1)
    make_record(tmp_path, "802", rng, seconds=20, lead_order=("V5", "MLII"))
    make_record(tmp_path, "803", rng, seconds=20, lead_order=("V5", "V1"))
    a, b = load_record(tmp_path, "801"), load_record(tmp_path, "802")
    np.testing.assert_allclose(a.signal, b.signal, atol=1e-2)  # 同一 MLII，不論欄位順序
    assert a.signal.std() > 0.1  # 確實讀到 MLII（非雜訊導程）
    c = load_record(tmp_path, "803")
    assert c.signal is None and "MLII" in c.lead_error


def test_subject_group_201_202():
    assert C.subject_group("201") == C.subject_group("202")
    assert C.subject_group("100") == "100" and C.subject_group("203") == "203"
    assert C.subject_group("200") != C.subject_group("201")


def test_scaler_fit_only_on_train():
    rng = np.random.default_rng(0)
    rr = rng.normal(1, 0.2, (100, 3))
    wave = rng.normal(0, 1, (100, 216))
    mask = np.zeros(100, bool)
    mask[:60] = True
    s1 = fit_scaler(rr, wave, mask)
    rr2, wave2 = rr.copy(), wave.copy()
    rr2[60:] += 100
    wave2[60:] *= 50
    s2 = fit_scaler(rr2, wave2, mask)
    assert s1 == s2
    np.testing.assert_allclose(s1["rr_mean"], rr[:60].mean(0))
    np.testing.assert_allclose(s1["wave_std"], wave[:60].std())
    # 零標準差以 1 取代
    s3 = fit_scaler(np.ones((10, 3)), np.zeros((10, 216)), np.ones(10, bool))
    assert s3["rr_std"] == [1.0, 1.0, 1.0] and s3["wave_std"] == 1.0


def _fake_feat(n_groups=20, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        for k in range(50):
            rows.append({"sample_id": f"{g}_{k}", "record_id": str(g), "subject_group": str(g),
                         "sample_index": k, "symbol": "V" if rng.random() < 0.2 else "N"})
    f = pd.DataFrame(rows)
    f["y"] = (f["symbol"] == "V").astype(int)
    return f


def test_split_groups_disjoint_and_deterministic():
    f = _fake_feat()
    s1, s2 = make_split(f, 42), make_split(f, 42)
    pd.testing.assert_frame_equal(s1, s2)
    validate_split(s1)
    assert set(s1["split"]) == {"train", "val", "test"}


def test_split_missing_class_rejected():
    f = _fake_feat()
    s = make_split(f, 42)
    s.loc[s["split"] == "test", "true_label"] = "N"
    with pytest.raises(SplitError, match="缺少類別"):
        validate_split(s)
    s = make_split(f, 42)
    g = s.loc[s["split"] == "test", "subject_group"].iloc[0]
    s.loc[s.index[(s["subject_group"] == g)][:1], "split"] = "train"
    with pytest.raises(SplitError):
        validate_split(s)
