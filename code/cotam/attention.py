from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from .protocol import Engineering, Hyper, Matrix, Record, set_seed


class FieldAttention(nn.Module):
    def __init__(self, columns: int, d: Engineering) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(columns, d.width))
        self.offset = nn.Parameter(torch.empty(columns, d.width))
        self.pool = nn.Parameter(torch.zeros(1, 1, d.width))
        nn.init.xavier_uniform_(self.scale)
        nn.init.normal_(self.offset, std=0.02)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d.width,
                    d.attention_heads,
                    dim_feedforward=d.width * 2,
                    dropout=d.dropout,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(d.width), nn.Linear(d.width, 1))

    def forward(self, x: Tensor) -> Tensor:
        features = x.unsqueeze(-1) * self.scale + self.offset
        tokens = torch.cat([self.pool.expand(x.size(0), -1, -1), features], dim=1)
        for layer in self.layers:
            tokens = layer(tokens)
        out: Tensor = self.head(tokens[:, 0]).reshape(-1)
        return out


class DenseRisk(nn.Module):
    def __init__(self, columns: int, d: Engineering) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(columns, d.width * 2),
            nn.GELU(),
            nn.Dropout(d.dropout),
            nn.Linear(d.width * 2, d.width),
            nn.GELU(),
            nn.Linear(d.width, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.layers(x).reshape(-1)
        return out


def neural_fit(
    kind: str, x: Matrix, y: Matrix, held: Matrix, d: Engineering, h: Hyper, seed: int
) -> tuple[Matrix, Record]:
    set_seed(seed)
    if not x.shape[1]:
        raise ValueError("A neural comparator requires a selected feature")
    model: nn.Module
    if kind == "attention":
        model = FieldAttention(x.shape[1], d)
    elif kind == "mlp":
        model = DenseRisk(x.shape[1], d)
    else:
        raise ValueError("Unknown tabular backbone")
    tensor = torch.tensor(x, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)
    sampler = DataLoader(
        TensorDataset(tensor, labels),
        batch_size=d.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=d.neural_rate, weight_decay=h.regularization / len(y)
    )
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(d.epochs):
        model.train()
        total = 0.0
        for inputs, truth in sampler:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, truth)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(truth)
        losses.append(total / len(y))
    model.eval()
    with torch.no_grad():
        test = torch.tensor(held, dtype=torch.float32)
        prob = torch.cat([model(chunk).sigmoid() for chunk in torch.split(test, d.batch)])
    return prob.numpy().astype(float), dict(backbone=kind, loss=losses)


def tabnet(x: Matrix, y: Matrix, held: Matrix, h: Hyper, d: Engineering, seed: int) -> Matrix:
    from pytorch_tabnet.tab_model import TabNetClassifier

    set_seed(seed)
    width = max(4, h.components * 2)
    model = TabNetClassifier(
        n_d=width,
        n_a=width,
        n_steps=h.depth,
        seed=seed,
        verbose=0,
        optimizer_params={"lr": d.neural_rate},
        device_name="cpu",
    )
    batch = min(len(y), d.batch)
    if batch < 2:
        raise ValueError("Batch normalisation requires at least two examples")
    model.fit(
        x.astype(np.float32),
        y.astype(int),
        max_epochs=d.epochs,
        batch_size=batch,
        virtual_batch_size=batch,
        drop_last=len(y) % batch == 1,
        patience=0,
    )
    return np.asarray(model.predict_proba(held.astype(np.float32))[:, 1], dtype=float)
