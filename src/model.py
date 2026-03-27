"""
LSTM model for stock return direction prediction.
Based on the paper's architecture: LSTM layer + dense layers.
"""
import torch
import torch.nn as nn
import numpy as np


class LSTMClassifier(nn.Module):
    """
    LSTM-based binary classifier for next-day return direction.

    Architecture (following the paper):
    - LSTM layer(s)
    - Optional sector embedding
    - Dense layers with dropout
    - Sigmoid output for binary classification
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        n_sectors: int = 0,
        sector_embed_dim: int = 4,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.use_sector = n_sectors > 0

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        fc_input = hidden_size
        if self.use_sector:
            self.sector_embed = nn.Embedding(n_sectors, sector_embed_dim)
            fc_input += sector_embed_dim

        self.fc = nn.Sequential(
            nn.Linear(fc_input, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, sector_ids: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
            sector_ids: (batch,) optional integer sector IDs
        Returns:
            logits: (batch, 1)
        """
        lstm_out, _ = self.lstm(x)
        # Use last time step output
        last_hidden = lstm_out[:, -1, :]

        if self.use_sector and sector_ids is not None:
            sec_emb = self.sector_embed(sector_ids)
            last_hidden = torch.cat([last_hidden, sec_emb], dim=1)

        return self.fc(last_hidden)


def train_model(
    model: LSTMClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sector_train: np.ndarray | None = None,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> list[float]:
    """Train the LSTM model. Returns list of epoch losses."""
    model = model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    sec_t = torch.tensor(sector_train, dtype=torch.long) if sector_train is not None else None

    n = len(X_t)
    losses = []

    for epoch in range(epochs):
        perm = torch.randperm(n)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = X_t[idx].to(device)
            yb = y_t[idx].to(device)
            sb = sec_t[idx].to(device) if sec_t is not None else None

            optimizer.zero_grad()
            logits = model(xb, sb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        losses.append(avg_loss)

    return losses


def predict(
    model: LSTMClassifier,
    X: np.ndarray,
    sector_ids: np.ndarray | None = None,
    device: str = "cpu",
) -> np.ndarray:
    """Run inference, return predicted probabilities."""
    model = model.to(device)
    model.eval()

    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    sec_t = torch.tensor(sector_ids, dtype=torch.long).to(device) if sector_ids is not None else None

    with torch.no_grad():
        logits = model(X_t, sec_t)
        probs = torch.sigmoid(logits).cpu().numpy().flatten()

    return probs
