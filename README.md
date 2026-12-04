# 心搏間隔與心電圖波形對心室早期收縮（PVC）辨識的影響

依 `ECG_PVC_SPEC.md` v1.0 實作的離線教學實驗：在 MIT-BIH Arrhythmia Database 已標註位置的單次心搏上做 N／V 二元分類（V 為正類），比較

| 代號 | 輸入 | 模型 |
|---|---|---|
| A | 3 個 RR 特徵 `[r_i, h_i, r_i/h_i]` | LogisticRegression（L2） |
| B | 3 個 RR + 216 點 MLII 波形 | 同款 LogisticRegression |
| C | 216 點波形 → 兩層 Conv1d，串接 3 個 RR | PyTorch 1D-CNN |

三組使用同一批受試者切分與同一批測試心搏；超參數、checkpoint 與閾值只用驗證集決定。

**正式結果（`runs/v1`，測試集 10 位受試者、15,476 拍，其中 V 1,290 拍）**

| 模型 | recall_V | precision_V | F1_V | AP_V | FN | FP |
|---|---|---|---|---|---|---|
| A | 0.732 | 0.507 | 0.599 | 0.548 | 346 | 919 |
| B | 0.895 | 0.625 | 0.736 | 0.880 | 136 | 692 |
| C | 0.967 | 0.911 | 0.938 | 0.986 | 42 | 122 |

加入波形（A→B）是最大的一步；CNN（B→C）主要再減少誤報。單一切分、單一 seed 的點估計，詳見 `runs/v1/report.md`。

## 1. 環境

需要 Python 3.10–3.12（已在 macOS / Python 3.12 測試；CPU 為必要路徑，MPS/CUDA 可選）。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 快速開始：`run.sh`

`run.sh` 會切到專案目錄並啟用 `.venv`；沒有 `.venv` 時會先建立並安裝 `requirements.txt`。

```bash
./run.sh                 # 開啟 Streamlit 展示 runs/v1（預設）
./run.sh demo runs/v2    # 展示指定的 run
./run.sh test            # 執行 pytest
./run.sh full [RUN]      # 下載 → prepare → train → evaluate → report，完成後開啟展示（預設 runs/v2，不覆寫 runs/v1）
./run.sh smoke           # 合成資料流程測試（runs/smoke，只訓練 2 個 epoch）
```

## 3. 從 git clone 還原

為控制 repo 大小，以下檔案不進版本控制（見 `.gitignore`）：原始資料 `data/mitdb/`（約 90 MB）、`runs/*/features.npz` 與 `runs/*/features.csv`（約 31 MB）。`runs/v1` 的模型、預測、指標、圖表、`split.csv` 與 `report.md` 都有提交。

clone 後先重建這些檔案，展示與 `tests/test_formal_run.py` 才能執行：

```bash
python -m ecg.download --dest data/mitdb
python -m ecg.prepare --data data/mitdb --run runs/v1 --seed 42   # 沿用已提交的 split.csv，切分不變
./run.sh test
./run.sh
```

## 4. 重跑正式實驗

```bash
# 1) 下載 MIT-BIH v1.0.0（約 100 MB；已完整的檔案會重用，中斷可直接重跑續傳）
python -m ecg.download --dest data/mitdb

# 2) 資料準備：心搏時間軸、RR、波形、稽核、受試者切分、縮放統計
python -m ecg.prepare --data data/mitdb --run runs/v1 --seed 42

# 3) 訓練並凍結 A、B、C（預設 CPU；可加 --device auto 使用 MPS/CUDA）
python -m ecg.train --run runs/v1 --models A B C

# 4) 以凍結模型在同一批測試心搏評估：predictions/metrics/by_subject/paired/figures
python -m ecg.evaluate --run runs/v1

# 5) 由正式結果產生報告 runs/v1/report.md
python -m ecg.report --run runs/v1

# 6) 本地互動展示
streamlit run app.py -- --run runs/v1

# 7) 驗收測試
pytest -q
```

- **執行時間**（Apple Silicon CPU 實測）：prepare 約 1 分鐘；A、B 數十秒；C 為 2 個學習率 × 30 epochs，CPU 約 1 小時（`--device auto` 可用 MPS/CUDA 加速，但正式結果以 CPU 產生）。
- **離線資料**：無法下載時，將 PhysioNet 的 `RECORDS`、`*.hea`、`*.dat`、`*.atr` 放到任一目錄，以 `--data <目錄>` 指定即可。
- **重跑同一 run**：`prepare` 會沿用該 run 既有的 `split.csv`（不重新切分；要重切需明確加 `--force-split`）。每個 run 目錄彼此獨立，換一個 `--run runs/v2` 不會覆寫 `runs/v1`。
- **流程測試（非正式成績）**：`python -m ecg.synthetic --dest data/synthetic` 產生合成 WFDB 資料，資料夾內有 `SYNTHETIC_DATA` 標記；以其執行的 run，`report.md` 與 app 都會標示「流程測試」。`--max-epochs` 只用於縮短流程測試，縮短後報告同樣標示為非正式。

## 5. 專案結構

```
ecg/config.py     常數：心搏白名單、視窗、超參數網格、201/202 同組
ecg/download.py   下載與完整性檢查（*.part → 檢查 .dat 大小與可讀 → 改名）
ecg/data.py       MLII 依名稱選導程、取樣率檢查、時間軸、RR 特徵、切窗與逐拍排除原因
ecg/prepare.py    audit.csv、features、StratifiedGroupKFold 切分與檢查、僅用 train 擬合 scaler
ecg/models.py     PVCNet（C）、輸入組裝、模型存取與 V 分數
ecg/train.py      驗證 AP 選超參數／epoch、驗證 F1 選閾值、config.json、validation.csv
ecg/evaluate.py   predictions.csv、metrics.csv、by_subject.csv、paired.csv、figures/
ecg/report.py     report.md（自動判斷正式／流程測試）
ecg/demo.py       展示資料邏輯（可測試）
ecg/synthetic.py  合成資料（僅流程測試）
app.py            Streamlit 展示
run.sh            一鍵啟動：demo / test / full / smoke
tests/            資料契約、端到端驗收、正式 run 一致性檢查
```

## 6. run 目錄產物

| 檔案 | 內容 |
|---|---|
| `beats.csv` | 每個白名單心搏一列：record_id、sample_index、symbol、RR、排除原因 |
| `audit.csv` | 逐紀錄與 TOTAL：raw、缺導程、非目標、歷史不足、非正 RR、越界、非有限值、納入 |
| `features.csv` / `features.npz` | 共同樣本（固定排序與 `sample_id = record_id_sampleindex`）、RR 與 216 點原始波形 |
| `split.csv`、`split_summary.csv` | 每拍 split；各組受試者數、紀錄數、N/V 數、PVC 比例 |
| `scaler.json` | 只以訓練集擬合的 RR（三欄）與波形（單一組）平均／標準差 |
| `models/`、`config.json`、`validation.csv` | 三組模型、選定參數／epoch／閾值、seed、裝置、套件版本；每個候選（與每 epoch）的驗證 AP |
| `predictions.csv` | 每模型每測試拍一列：record_id、sample_index、subject_group、true_label、model、score_V、threshold、pred_label |
| `metrics.csv`、`by_subject.csv`、`paired.csv`、`paired_summary.csv`、`figures/` | 主表、逐人結果、同拍 A→B、B→C 比較、混淆矩陣／PR 曲線／逐人召回率 |
| `report.md` | 由上述檔案產生的報告（含 12 分鐘課堂報告架構與限制） |

## 7. 資料來源與引用

- PhysioNet, MIT-BIH Arrhythmia Database v1.0.0: <https://physionet.org/content/mitdb/1.0.0/>（ODC-By 1.0）
- Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Eng in Med and Biol* 20(3):45-50 (2001).
- Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220 (2000).

`subject_group` 以紀錄 ID 為去識別化分組鍵（201 與 202 為同一受試者），不代表真實病歷號。本專案為公開資料的教學實驗，不可用於臨床診斷。
