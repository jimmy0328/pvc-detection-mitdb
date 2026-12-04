"""專案共用常數與設定（規格 §2、§3、§5）。"""
from __future__ import annotations

import numpy as np

DATASET_NAME = "MIT-BIH Arrhythmia Database"
DATASET_VERSION = "1.0.0"
DATASET_URL = "https://physionet.org/files/mitdb/1.0.0/"
DATASET_PAGE = "https://physionet.org/content/mitdb/1.0.0/"

FS = 360  # Hz，必須與 header 一致
LEAD = "MLII"

# MIT-BIH 心搏符號白名單（規格 §3.1）；其餘如 + ~ ! | " x 等為非心搏事件
BEAT_SYMBOLS: tuple[str, ...] = (
    "N", "L", "R", "A", "a", "J", "S", "V", "F", "e", "j", "E", "/", "f", "Q",
)
TARGET_SYMBOLS: dict[str, int] = {"N": 0, "V": 1}  # V 為正類
LABEL_NAMES = ("N", "V")

# RR 特徵
N_HISTORY = 5

# 波形視窗：x[t-90 : t+126]，左閉右開共 216 點
PRE = 90
POST = 126
WIN = PRE + POST

# 受試者分組：201 與 202 為同一受試者
SUBJECT_ALIASES: dict[str, str] = {"202": "201"}

# 切分
N_SPLITS = 5
TEST_FOLD = 0
VAL_FOLD = 1

# 模型超參數候選（順序即同分時的優先順序）
LR_C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0)
LR_MAX_ITER = 2000
CNN_LR_GRID: tuple[float, ...] = (0.001, 0.0003)
CNN_BATCH = 128
CNN_MAX_EPOCHS = 30

# 閾值掃描 0.05..0.95，每次 0.01
THRESHOLDS = np.round(np.arange(0.05, 0.95 + 1e-9, 0.01), 2)

MODELS = ("A", "B", "C")
MODEL_DESC = {
    "A": "RR(3) → LogisticRegression",
    "B": "RR(3)+波形(216) → LogisticRegression",
    "C": "波形 1D-CNN + RR(3) → Linear",
}

# 合成資料標記檔：資料目錄中存在此檔即視為「流程測試」資料
SYNTHETIC_MARKER = "SYNTHETIC_DATA"


def subject_group(record_id: str) -> str:
    """紀錄 ID → 去識別化受試者分組鍵（201、202 同組）。"""
    rid = str(record_id)
    return SUBJECT_ALIASES.get(rid, rid)
