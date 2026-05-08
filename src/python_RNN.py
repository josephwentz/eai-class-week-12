import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

def generate_sensor_data(n_sequences=600, seq_len=60, seed=42):
    """Generate synthetic sensor sequences with failure signatures."""
    rng = np.random.default_rng(seed)
    n_each = n_sequences // 4
    sequences = []
    labels = []
    def _baseline(rng, seq_len):
        v = 0.1 + rng.normal(0, 0.04, seq_len)
        t = 0.4 + rng.normal(0, 0.04, seq_len)
        return v, t
    def _add_spike(v, rng):
        t_spike = rng.integers(5, 25)
        spike_len = rng.integers(2, 5)
        v[t_spike:t_spike + spike_len] += rng.uniform(0.4, 0.7)
        return t_spike
    def _add_temp_rise(t, t_start, rng, seq_len):
        if t_start < seq_len:
            rise_len = seq_len - t_start
            t[t_start:] += np.linspace(0, rng.uniform(0.15, 0.4), rise_len)
    # Type 1: Quiet (normal)
    for _ in range(n_each):
        v, t = _baseline(rng, seq_len)
        sequences.append(np.stack([v, t], axis=1))
        labels.append(0)
    # Type 2: Vibration spike only (normal)
    for _ in range(n_each):
        v, t = _baseline(rng, seq_len)
        _add_spike(v, rng)
        sequences.append(np.stack([v, t], axis=1))
        labels.append(0)
    # Type 3: Temperature rise only (normal — false alarm)
    for _ in range(n_each):
        v, t = _baseline(rng, seq_len)
        t_rise = rng.integers(30, 50)
        _add_temp_rise(t, t_rise, rng, seq_len)
        sequences.append(np.stack([v, t], axis=1))
        labels.append(0)
    # Type 4: True failure (spike THEN temp rise 15-30 steps later)
    for _ in range(n_each):
        v, t = _baseline(rng, seq_len)
        t_spike = _add_spike(v, rng)
        delay = rng.integers(15, 31)
        _add_temp_rise(t, t_spike + delay, rng, seq_len)
        sequences.append(np.stack([v, t], axis=1))
        labels.append(1)
    sequences = np.array(sequences, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    idx = rng.permutation(len(sequences))
    return sequences[idx], labels[idx]

X_all, y_all = generate_sensor_data(n_sequences=600, seed=42)
rng = np.random.default_rng(0)
idx = rng.permutation(len(X_all))
n_test = int(0.15 * len(X_all))
n_val = int(0.15 * len(X_all))
X_test  = X_all[idx[:n_test]]
y_test  = y_all[idx[:n_test]]
X_val   = X_all[idx[n_test:n_test + n_val]]
y_val   = y_all[idx[n_test:n_test + n_val]]
X_train = X_all[idx[n_test + n_val:]]
y_train = y_all[idx[n_test + n_val:]]

X_train_t = torch.tensor(X_train)                                   # (N, 60, 2)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1) # (N, 1)
X_val_t   = torch.tensor(X_val)
y_val_t   = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
X_test_t  = torch.tensor(X_test)
y_test_t  = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True
)
print(f"Train: {len(X_train)} ({y_train.mean():.0%} positive)")
print(f"Val:   {len(X_val)}, Test: {len(X_test)}")

class SensorRNN(nn.Module):
    """Basic recurrent layer + FC output."""
    def __init__(self, hidden_size=32):
        super().__init__()
        # nn.RNN: basic recurrent layer (tanh activation)
        self.rnn = nn.RNN(input_size=2, hidden_size=hidden_size, batch_first=True)
        # Output layer: maps final hidden state to failure probability
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.rnn(x)           # out: (batch, 60, 32) — all hidden states
        h_last = out[:, -1, :]         # (batch, 32) — final hidden state only
        return torch.sigmoid(self.fc(h_last))
class SensorLSTM(nn.Module):
    """LSTM layer + FC output."""
    def __init__(self, hidden_size=32):
        super().__init__()
        # nn.LSTM: LSTM layer (gates + cell state)
        self.lstm = nn.LSTM(input_size=2, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)          # out: (batch, 60, 32)
        h_last = out[:, -1, :]         # (batch, 32)
        return torch.sigmoid(self.fc(h_last))
    
def train_model(model, train_loader, X_val_t, y_val_t,
                epochs=80, lr=1e-3):
    """Train and return per-epoch (train_loss, val_loss, val_acc)."""
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses, val_accs = [], [], []
    # Epoch 0: evaluate before any training
    model.eval()
    with torch.no_grad():
        vp = model(X_val_t)
        vl = criterion(vp, y_val_t).item()
        va = ((vp > 0.5).float() == y_val_t).float().mean().item()
    train_losses.append(vl)
    val_losses.append(vl)
    val_accs.append(va)
    for epoch in range(epochs):
        # Training phase
        model.train()
        epoch_loss, n_batches = 0.0, 0
        for X_batch, y_batch in train_loader:
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        train_losses.append(epoch_loss / n_batches)
        # Validation phase (no gradient computation)
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
            val_acc = ((val_pred > 0.5).float() == y_val_t).float().mean().item()
        val_losses.append(val_loss)
        val_accs.append(val_acc)
    return train_losses, val_losses, val_accs

torch.manual_seed(0)
lstm_model = SensorLSTM()
lstm_train, lstm_val, lstm_acc = train_model(lstm_model, train_loader, X_val_t, y_val_t)
torch.manual_seed(0)
rnn_model = SensorRNN()
rnn_train, rnn_val, rnn_acc = train_model(rnn_model, train_loader, X_val_t, y_val_t)
print(f"LSTM: val acc = {lstm_acc[-1]:.1%}")
print(f"RNN:  val acc = {rnn_acc[-1]:.1%}")

lstm_model.eval()
rnn_model.eval()
with torch.no_grad():
    lstm_test_pred = lstm_model(X_test_t)
    rnn_test_pred = rnn_model(X_test_t)
    lstm_test_acc = ((lstm_test_pred > 0.5).float() == y_test_t).float().mean().item()
    rnn_test_acc = ((rnn_test_pred > 0.5).float() == y_test_t).float().mean().item()
print(f"LSTM test accuracy: {lstm_test_acc:.1%}")
print(f"RNN  test accuracy: {rnn_test_acc:.1%}")