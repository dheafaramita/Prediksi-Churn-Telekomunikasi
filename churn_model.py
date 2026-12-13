"""Memuat model PyTorch (.pth) dan melakukan prediksi churn."""
import os
import torch
import torch.nn as nn

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "churn_model.pth")


class ChurnNet(nn.Module):
    """Arsitektur harus sama dengan yang dipakai saat training di Google Colab."""

    def __init__(self, input_dim, hidden=(64, 32), dropout=0.3):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


def load_model(path=MODEL_PATH):
    ckpt = torch.load(path, map_location="cpu")
    model = ChurnNet(ckpt["input_dim"], tuple(ckpt["hidden"]), ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["meta"], ckpt.get("threshold", 0.5), ckpt.get("metrics", {})


def encode(row, meta):
    """Ubah satu data pelanggan (dict) menjadi vektor fitur:
    fitur numerik distandarkan, fitur kategorikal di-one-hot."""
    vec = []
    for col, mean, scale in zip(meta["num_cols"], meta["mean"], meta["scale"]):
        vec.append((float(row[col]) - mean) / scale)
    for col, cats in zip(meta["cat_cols"], meta["categories"]):
        vec.extend(1.0 if str(row[col]) == c else 0.0 for c in cats)
    return vec


def predict_proba(model, meta, row):
    x = torch.tensor([encode(row, meta)], dtype=torch.float32)
    with torch.no_grad():
        return float(torch.sigmoid(model(x)).item())
