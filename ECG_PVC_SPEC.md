# 心搏間隔與心電圖波形對心室早期收縮辨識的影響
## Codex／Claude Code 實作規格書 v1.0

**給開發代理的指令**　請依本文件完成可在 Mac 或 Linux 本機執行的 Python 專案。先閱讀現有專案及其開發指引，沿用適用的結構，依序完成資料準備、三組實驗、評估、展示與驗收。交付程式、執行指令及實際執行產物。若環境無法下載資料，仍須支援指定本機資料目錄，將合成資料測試和正式成績清楚區分。

### 1. 研究問題與範圍

用已標註位置的單次心搏做二元分類。N 表示正常心搏，V 表示心室早期收縮（PVC），固定 V 為正類。這是公開資料的離線教學實驗。畫面定位與切窗使用既有心搏位置，標籤只用於建立目標與核對結果。即時心搏偵測、多類心律不整分類與病人診斷超出本版範圍。

| 比較 | 要回答的問題 | 課程連結 |
|---|---|---|
| A → B | 固定邏輯斯迴歸，額外提供波形能多抓到多少 PVC？ | 第 4 章分類、第 5 章特徵與前處理 |
| B → C | 固定可用資訊，讓 CNN 學習局部波形能否優於線性分類器？ | 第 7 章 PyTorch、第 8 章卷積概念延伸到一維 |
| 三組在未見受試者上的結果 | 多抓到的 PVC 是否伴隨更多正常心搏誤報？ | 第 6 章模型選擇、混淆矩陣與指標 |

### 2. 資料來源及樣本定義

採用 PhysioNet MIT-BIH Arrhythmia Database v1.0.0，48 段雙通道、360 Hz 的紀錄來自 47 位受試者。保留資料來源、版本及原始紀錄 ID。全庫原始標註參考數為 N 75,052、V 7,130，合計 82,182；前處理後以程式實際計數為準。

- 使用 WFDB 讀取 RECORDS、每筆 .hea、.dat 與 .atr；支援初次下載和離線重跑。已有可讀的完整檔案直接重用，下載中斷不得將殘缺檔視為成功。
- 依 header 的 sig_name 選 MLII，以 mV 讀取。缺 MLII 的紀錄排除並列明原因；114 的導程排列不同，需依名稱尋找。確認取樣率為 360 Hz，遇到其他取樣率明確列出錯誤。
- 每筆候選心搏唯一鍵為 (record_id, sample_index)。y 僅取 WFDB 的原始符號 N 或 V，L、R、F 等不得自動併入 N。保留其他心搏的位置供 RR 計算；節律切換或雜訊標記不是心搏。
- subject_group 使用紀錄 ID 作為去識別化分組鍵，201 與 202 映射至同一組，其他紀錄各一組。這是資料集內部分組鍵，不代表真實病歷號。

資料與引用：[PhysioNet 資料集與下載](https://physionet.org/content/mitdb/1.0.0/) · [官方受試者及導程說明](https://physionet.org/physiobank/database/html/mitdbdir/intro.htm) · [官方逐筆心搏統計](https://physionet.org/physiobank/database/html/mitdbdir/tables.htm)

### 3. 特徵與前處理契約

1. **先建立完整心搏時間軸**。在單一紀錄內依取樣點排序，維持已知心搏符號的白名單，放在設定中並測試。MIT-BIH 使用的心搏符號包含 N、L、R、A、a、J、S、V、F、e、j、E、/、f、Q；忽略非心搏事件如 +、~、!。計算間隔時不可先刪除其他類別，亦不可跨紀錄取上一拍。
2. **RR 特徵**。令 t_i 為第 i 拍的位置，r_i=(t_i−t_前一拍)/360，單位秒。令 h_i 為當拍之前五個已完成 RR 間隔的平均（不含 r_i）。固定輸入三個值 [r_i, h_i, r_i/h_i]。不足五個歷史間隔、有非正間隔或無法計算者排除。禁止使用下一拍位置、下一個 RR 或鄰近心搏的類別作為輸入。
3. **波形**。取 MLII 的 x[t_i−90:t_i+126]，左閉右開共 216 點，包含標註點前 0.25 秒及從標註點起 0.35 秒。越界或含非有限值則排除，無須補零。此設計需等待標註點後的波形，因此展示標示為離線分析。
4. **共同樣本**。三組都使用能取得 RR 與波形的同一批目標拍，固定排序與 ID。audit.csv 記錄 raw、缺導程、非目標、歷史不足、越界、非有限值及納入數。逐層計數，每筆只計一次排除原因。
5. **縮放**。RR 的三個欄位各以訓練集平均與標準差標準化；B、C 的波形共用訓練集所有波形點估得的一組平均與標準差，保留時間點之間的相對振幅。零標準差用 1 取代。儲存統計量，驗證、測試與展示僅套用。

### 4. 受試者切分與重現性

在有效心搏上以 subject_group 分組做分層群組切分。建議 StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)，固定第 0 折測試、第 1 折驗證，其餘訓練。各折人數與拍數可不同。寫入 split.csv 後全實驗共用；報表列每組受試者數、紀錄數、N/V 拍數與 PVC 比例。啟動前驗證三組受試者零交集、兩類均存在。若某 fold 缺類別，回報不可計算的原因，重新設計切分後再訓練，勿根據測試成績挑 seed。

### 5. 三組模型與選模

| 代號 | 輸入與結構 | 預設調參 |
|---|---|---|
| A | 3 個 RR 特徵 → sklearn LogisticRegression，L2 正則化 | C ∈ {0.1, 1, 10}，max_iter=2000 |
| B | 3 個 RR 特徵串接 216 個波形點 → 同款 LogisticRegression | 同 A |
| C | 波形 [batch,1,216] → Conv1d(1,16,k=7,p=3) → ReLU → MaxPool1d(2) → Conv1d(16,32,k=5,p=2) → ReLU → AdaptiveAvgPool1d(4) → Flatten(128)；串接同樣 3 個 RR → Linear(131,1) | Adam，學習率 ∈ {0.001, 0.0003}，batch 128，最多 30 epochs |

三組預設使用未加權的訓練損失；C 使用 BCEWithLogitsLoss。推論取 A/B 的 V 類 predict_proba，C 取 sigmoid(logit)。三組均在驗證集以 PVC 的 Average Precision（AP）選超參數；C 同指標選 checkpoint。相同 AP 時按表列候選順序、再取較早 epoch。選定模型後，在驗證集掃描 0.05 至 0.95（每次 0.01），選 PVC F1 最高的閾值，同分取最接近 0.5 者，再同分取較小者。決策條件為 score_V ≥ threshold。保存模型、設定、閾值、seed、套件版本與裝置。至此凍結設定才跑測試。CPU 為必要路徑，Mac MPS 或 CUDA 可用時可選。

### 6. 評估、圖表與展示

- **主表**：三列模型列出測試 N/V 數、TP、FP、TN、FN、PVC recall、precision、F1、AP、accuracy 及驗證集選定閾值。混淆矩陣列為真實、欄為預測，軸固定 [N,V]。分母為零輸出 NA 並解釋。
- **成對比較**：用相同 sample_id 比對 A/B 與 B/C，列出新增抓到與新增漏掉的 PVC，各自的物件數即為心搏數；另列正常拍誤報增加／減少數。不得只展示改善案例。
- **圖表**：每組測試混淆矩陣、三條 precision–recall 曲線，以及按受試者的召回率與該人 PVC 拍數。沒有 V 的受試者，其召回率記 NA。用實際測試集比例計算「一律猜 N」的準確率基準。
- **本地展示**：用 Streamlit 提供測試紀錄、時間區間與 A/B/C 選單；繪製約 10 秒波形，橫軸秒、縱軸 mV。點選或選取心搏後顯示位置、RR、真值、預測、V 分數及閾值。其他類別與未納入評估的拍以灰色標示。展示讀取同一份正式預測表及原波形；沒有權重或結果時顯示所缺步驟。
- **課堂報告**：12 分鐘建議以 1 分鐘說明問題、2 分鐘介紹資料與切分、3 分鐘解釋模型對照、4 分鐘展示結果、2 分鐘討論限制。限制至少包含受試者規模、依賴人工心搏位置、僅涵蓋 N/V 兩類。

### 7. 執行介面與交付物

以下是實作完成後應支援的操作。README 提供 Python 虛擬環境建立、相依套件安裝及資料來源引用。重跑相同 run 時讀取原 split，不覆寫其他 run 的實驗結果。

```bash
python -m ecg.download --dest data/mitdb
python -m ecg.prepare --data data/mitdb --run runs/v1 --seed 42
python -m ecg.train --run runs/v1 --models A B C
python -m ecg.evaluate --run runs/v1
python -m ecg.report --run runs/v1
streamlit run app.py -- --run runs/v1
pytest -q
```

| 產物 | 至少包含 |
|---|---|
| audit.csv、split.csv、features 資料 | 排除原因、record_id、subject_group、sample_index、真值、split；RR 和波形可依 ID 對應 |
| models/、config.json、validation.csv | 三組可載入模型、縮放參數、各候選參數及驗證 AP、選定 epoch 與閾值 |
| predictions.csv | 每模型每測試拍一列，含 record_id、sample_index、subject_group、true_label、model、score_V、threshold、pred_label |
| metrics.csv、by_subject.csv、paired.csv、figures/ | 主表、逐人結果、同拍模型比較及圖表 |
| report.md、README.md、app.py | 由正式結果生成的報告、重跑說明及本地互動展示 |

### 8. 驗收條件

- 用含 N、其他心搏、V 與非心搏事件的最小序列測試 RR，確定其他心搏會影響間隔、事件註記不會。缺歷史與視窗越界有可追溯原因。
- 測試導程順序交換與無 MLII 的情形；測試第 201、202 筆紀錄同組。檢查 scaler 僅用 train 擬合。
- A/B/C 的測試鍵集合完全一致。B 的 216 點波形與 C 的輸入逐點相同。reload checkpoint 並抽查單拍推論，類別須一致，機率允許小量浮點誤差。
- 從 predictions.csv 可重算混淆矩陣；其總和等於有效測試拍數，TP+FN 等於測試集 V 拍數。確認展示抽查值與 CSV 一致。
- 新環境可依 README 重跑。若只有小型 smoke test 成功，清楚標示「流程測試」與尚待完成的正式實驗。不得用合成資料、預設分數或訓練集成績充當測試結果。
