"""模型定義、輸入組裝、載入與推論（規格 §5）。"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn

from .config import WIN


class PVCNet(nn.Module):
    """C：波形 [B,1,216] → 兩層 Conv1d → Flatten(128)，串接 3 個 RR → Linear(131,1)。"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.head = nn.Linear(128 + 3, 1)

    def forward(self, wave: torch.Tensor, rr: torch.Tensor) -> torch.Tensor:
        if wave.dim() == 2:
            wave = wave.unsqueeze(1)
        z = self.features(wave)
        return self.head(torch.cat([z, rr], dim=1)).squeeze(1)  # logit


def design_matrix(model: str, rr_s: np.ndarray, wave_s: np.ndarray) -> np.ndarray:
    """A：3 個 RR；B：3 個 RR 串接 216 點波形（與 C 的波形輸入逐點相同）。"""
    if model == "A":
        return rr_s
    if model == "B":
        assert wave_s.shape[1] == WIN
        return np.hstack([rr_s, wave_s])
    raise ValueError(model)


def pick_device(name: str = "cpu") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


@torch.no_grad()
def cnn_scores(net: PVCNet, rr_s: np.ndarray, wave_s: np.ndarray, device=None, batch: int = 2048):
    device = device or torch.device("cpu")
    net.eval().to(device)
    out = []
    for i in range(0, len(rr_s), batch):
        w = torch.from_numpy(np.ascontiguousarray(wave_s[i:i + batch], dtype=np.float32)).to(device)
        r = torch.from_numpy(np.ascontiguousarray(rr_s[i:i + batch], dtype=np.float32)).to(device)
        out.append(torch.sigmoid(net(w, r)).cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.empty(0)


def save_model(run: Path, name: str, obj) -> Path:
    d = Path(run) / "models"
    d.mkdir(parents=True, exist_ok=True)
    if name == "C":
        p = d / "C.pt"
        torch.save({"state_dict": obj.state_dict(), "arch": "PVCNet"}, p)
    else:
        p = d / f"{name}.joblib"
        joblib.dump(obj, p)
    return p


def load_model(run: Path, name: str):
    d = Path(run) / "models"
    if name == "C":
        ck = torch.load(d / "C.pt", map_location="cpu", weights_only=True)
        net = PVCNet()
        net.load_state_dict(ck["state_dict"])
        return net.eval()
    return joblib.load(d / f"{name}.joblib")


def score_v(name: str, model, rr_s: np.ndarray, wave_s: np.ndarray) -> np.ndarray:
    """V 類分數：A/B 取 predict_proba 的 V 欄；C 取 sigmoid(logit)。"""
    if name == "C":
        return cnn_scores(model, rr_s, wave_s)
    X = design_matrix(name, rr_s, wave_s)
    v_col = list(model.classes_).index(1)
    return model.predict_proba(X)[:, v_col]


def load_config(run: Path) -> dict:
    return json.loads((Path(run) / "config.json").read_text())
