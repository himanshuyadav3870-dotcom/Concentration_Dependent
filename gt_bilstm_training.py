import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# -------------------------------------------------
# 1) PATHS (edit base_dir as needed)
# -------------------------------------------------
base_dir = os.path.join("data", "preprocessed_data_1")
output_dir = os.path.join(base_dir, "BiLSTM_SEQ_1nM_to_0.75M_predict_2M")
os.makedirs(output_dir, exist_ok=True)

train_data = pd.read_csv(os.path.join(base_dir, "train_data.csv"))
val_data   = pd.read_csv(os.path.join(base_dir, "val_data.csv"))

# -------------------------------------------------
# 2) LABEL MAPPING (edit if needed)
# -------------------------------------------------
# Sequence labels in LOW -> HIGH order (1nM up to 0.75M)
# Example mapping:
# 15=1nM, 14=10nM, 13=100nM, 12=1uM, 11=10uM, 10=1mM,
# 9=0.01M, 8=0.025M, 7=0.05M, 6=0.1M, 5=0.25M, 4=0.5M, 3=0.75M
seq_labels = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]

# Target label for 2M (edit if your mapping differs)
label_2M = 1

# Column names in CSV
sample_col = "sample_id"
conc_col   = "concentration"

# -------------------------------------------------
# 3) HELPER: BUILD SEQUENCES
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

    # Intensity columns assumed to be everything except last 2 metadata columns
    intensity_cols = df.columns[:-2]
    num_features = len(intensity_cols)
    T = len(seq_labels)

    X_list, y_list = [], []

    # Process per sample to keep replicate alignment correct
    for sid, sdf in df.groupby(sample_col):

        conc_to_spec = {}
        for lab in seq_labels + [target_label]:
            subset = sdf[sdf[conc_col] == lab]

            # If spectrum_id exists, sort by it for replicate matching
            if "spectrum_id" in sdf.columns:
                subset = subset.sort_values("spectrum_id")

            conc_to_spec[lab] = subset[intensity_cols].values

        # Determine number of paired replicates available
        lens = [len(conc_to_spec[lab]) for lab in seq_labels]
        lens.append(len(conc_to_spec[target_label]))
        n_rep = min(lens)

        if n_rep == 0:
            continue

        # Build replicate-wise sequences
        for k in range(n_rep):
            seq_k = []
            for lab in seq_labels:
                seq_k.append(conc_to_spec[lab][k])  # (F,)
            seq_k = np.stack(seq_k, axis=0)         # (T, F)

            target_k = conc_to_spec[target_label][k]  # (F,)

            X_list.append(seq_k)
            y_list.append(target_k)

    if len(X_list) == 0:
        return np.empty((0, T, num_features)), np.empty((0, num_features))

    return np.stack(X_list, axis=0), np.stack(y_list, axis=0)


X_train, y_train = build_sequences(train_data, seq_labels, label_2M)
X_val,   y_val   = build_sequences(val_data, seq_labels, label_2M)

if len(X_train) == 0:
    raise ValueError("No training sequences could be built. Check labels and columns.")
if len(X_val) == 0:
    raise ValueError("No validation sequences could be built. Check labels and columns.")

num_features = X_train.shape[2]
T = X_train.shape[1]

print("Train sequences:", X_train.shape, "Targets:", y_train.shape)
print("Val sequences:", X_val.shape, "Targets:", y_val.shape)

# -------------------------------------------------
# 4) TENSORS AND DATALOADERS
# -------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
y_val_t   = torch.tensor(y_val,   dtype=torch.float32)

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
# 5) SEQUENTIAL BiLSTM MODEL
# -------------------------------------------------
class SeqBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Linear(hidden_size * 2, input_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, T, F)
        out, _ = self.lstm(x)      # (B, T, 2H)
        last = out[:, -1, :]       # (B, 2H)
        pred = self.fc(last)       # (B, F)
        return self.sigmoid(pred)  # keep 0-1 normalization


hidden_size = 256
num_layers  = 4
model = SeqBiLSTM(num_features, hidden_size, num_layers)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
clip_value = 1.0
num_epochs = 100

# -------------------------------------------------
# 6) TRAINING LOOP
# -------------------------------------------------
loss_csv_path = os.path.join(output_dir, "training_loss_SEQ_BiLSTM.csv")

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

    # Validation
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

    # Append loss row to CSV
    loss_df = pd.DataFrame(
        [[epoch + 1, avg_train_loss, avg_val_loss]],
        columns=["Epoch", "Training Loss", "Validation Loss"]
    )
    loss_df.to_csv(
        loss_csv_path,
        mode="a",
        header=not os.path.exists(loss_csv_path),
        index=False
    )

    # Save checkpoint every epoch
    model_path = os.path.join(output_dir, f"SeqBiLSTM_epoch_{epoch + 1}.pth")
    torch.save(model.state_dict(), model_path)

print("Sequential BiLSTM training complete. Results saved in:", output_dir)
