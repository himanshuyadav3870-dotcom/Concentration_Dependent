import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# -------------------------------------------------
# 1) PATHS
# -------------------------------------------------
base_dir = os.path.join("data", "preprocessed_data_1")
output_dir = os.path.join(
    base_dir,
    "LSTM_SEQ_results_with_dropout_1nM_to_0.75M_predict_2M"
)
os.makedirs(output_dir, exist_ok=True)

train_data = pd.read_csv(os.path.join(base_dir, "train_data.csv"))
val_data = pd.read_csv(os.path.join(base_dir, "val_data.csv"))

# -------------------------------------------------
# 2) LABELS (edit if needed)
# -------------------------------------------------
seq_labels = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]  # 1nM to 0.75M
label_2M = 1  # target label for 2M

sample_col = "sample_id"
conc_col = "concentration"

# -------------------------------------------------
# 3) BUILD SEQUENCES
# -------------------------------------------------
def build_sequences(df, seq_labels, target_label):
    """
    For each sample:
      For each replicate index k:
         X_seq[k] = [S(label15), S(label14), ..., S(label3)]   shape (T, F)
         y[k]     = S(label2M)                                shape (F,)

    Returns:
      X_all: (N, T, F)
      y_all: (N, F)
    """
    intensity_cols = df.columns[:-2]
    num_features = len(intensity_cols)
    T = len(seq_labels)

    X_list, y_list = [], []

    for sid, sdf in df.groupby(sample_col):

        conc_to_spec = {}
        for lab in seq_labels + [target_label]:
            sub = sdf[sdf[conc_col] == lab]

            # Align replicates if spectrum_id exists
            if "spectrum_id" in sub.columns:
                sub = sub.sort_values("spectrum_id")

            conc_to_spec[lab] = sub[intensity_cols].values

        # Determine paired replicate count
        lens = [len(conc_to_spec[lab]) for lab in seq_labels]
        lens.append(len(conc_to_spec[target_label]))
        n_rep = min(lens)

        if n_rep == 0:
            continue

        for k in range(n_rep):
            seq_k = np.stack(
                [conc_to_spec[lab][k] for lab in seq_labels],
                axis=0
            )  # (T, F)

            y_k = conc_to_spec[target_label][k]  # (F,)

            X_list.append(seq_k)
            y_list.append(y_k)

    if len(X_list) == 0:
        return (
            np.empty((0, len(seq_labels), num_features)),
            np.empty((0, num_features))
        )

    return np.stack(X_list, axis=0), np.stack(y_list, axis=0)


X_train, y_train = build_sequences(train_data, seq_labels, label_2M)
X_val, y_val = build_sequences(val_data, seq_labels, label_2M)

if len(X_train) == 0 or len(X_val) == 0:
    raise ValueError("No sequences could be built. Check labels and columns.")

T = X_train.shape[1]
F = X_train.shape[2]

print("Train X:", X_train.shape, "Train y:", y_train.shape)
print("Val X:", X_val.shape, "Val y:", y_val.shape)

# -------------------------------------------------
# 4) TENSORS AND LOADERS
# -------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)  # (B, T, F)
y_train_t = torch.tensor(y_train, dtype=torch.float32)  # (B, F)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)

batch_size = 32
train_loader = DataLoader(
    TensorDataset(X_train_t, y_train_t),
    batch_size=batch_size,
    shuffle=True
)
val_loader = DataLoader(
    TensorDataset(X_val_t, y_val_t),
    batch_size=batch_size,
    shuffle=False
)

# -------------------------------------------------
# 5) SEQUENTIAL LSTM MODEL
# -------------------------------------------------
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_prob=0.2):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_prob
        )
        self.dropout = nn.Dropout(dropout_prob)
        self.fc = nn.Linear(hidden_size, input_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)   # (B, T, H)
        last = lstm_out[:, -1, :]    # (B, H)
        last = self.dropout(last)
        out = self.fc(last)          # (B, F)
        return self.sigmoid(out)


input_size = F
hidden_size = 256
num_lstm_layers = 4
dropout_prob = 0.2

model = LSTM(input_size, hidden_size, num_lstm_layers, dropout_prob)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 100
clip_value = 1.0

loss_csv_path = os.path.join(output_dir, "training_loss_LSTM_SEQ.csv")
best_model_path = os.path.join(output_dir, "LSTM_SEQ_best.pth")

best_val_loss = float("inf")

# -------------------------------------------------
# 6) TRAINING LOOP
# -------------------------------------------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for Xb, yb in train_loader:
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        optimizer.step()
        running_loss += loss.item()

    avg_train_loss = running_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for Xb, yb in val_loader:
            pred = model(Xb)
            val_loss += criterion(pred, yb).item()

    avg_val_loss = val_loss / len(val_loader)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {avg_train_loss:.6f} | "
        f"Val Loss: {avg_val_loss:.6f}"
    )

    # Append loss to CSV
    pd.DataFrame(
        [[epoch + 1, avg_train_loss, avg_val_loss]],
        columns=["Epoch", "Training Loss", "Validation Loss"]
    ).to_csv(
        loss_csv_path,
        mode="a",
        header=not os.path.exists(loss_csv_path),
        index=False
    )

    # Save best model based on validation loss
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), best_model_path)
        print(
            f"Best model updated at epoch {epoch + 1} "
            f"(Val Loss: {best_val_loss:.6f})"
        )

print("Sequential LSTM training complete.")
print("Best model saved at:", best_model_path)
