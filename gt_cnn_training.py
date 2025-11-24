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
output_dir = os.path.join(base_dir, "SeqCNN_results_1nM_to_0.75M_predict_2M")
os.makedirs(output_dir, exist_ok=True)

train_data = pd.read_csv(os.path.join(base_dir, "train_data.csv"))
val_data = pd.read_csv(os.path.join(base_dir, "val_data.csv"))

# -------------------------------------------------
# 2) LABELS (edit if needed)
# -------------------------------------------------
seq_labels = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]  # 1nM to 0.75M
label_2M = 1

sample_col = "sample_id"
conc_col = "concentration"

# -------------------------------------------------
# 3) BUILD SEQUENTIAL INPUTS
# Input:  (T, F)
# Target: (F,)
# -------------------------------------------------
def build_sequences(df, seq_labels, target_label):
    intensity_cols = df.columns[:-2]
    num_features = len(intensity_cols)
    T = len(seq_labels)

    X_list, y_list = [], []

    for sid, sdf in df.groupby(sample_col):
        conc_to_spec = {}

        for lab in seq_labels + [target_label]:
            sub = sdf[sdf[conc_col] == lab]

            if "spectrum_id" in sub.columns:
                sub = sub.sort_values("spectrum_id")

            conc_to_spec[lab] = sub[intensity_cols].values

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
            np.zeros((0, len(seq_labels), num_features)),
            np.zeros((0, num_features))
        )

    return np.stack(X_list, axis=0), np.stack(y_list, axis=0)


X_train, y_train = build_sequences(train_data, seq_labels, label_2M)
X_val, y_val = build_sequences(val_data, seq_labels, label_2M)

print("Train:", X_train.shape, "Target:", y_train.shape)
print("Val:", X_val.shape, "Target:", y_val.shape)

T, F = X_train.shape[1], X_train.shape[2]

# -------------------------------------------------
# 4) RESHAPE FOR CNN INPUT
# Conv1d expects: (B, Channels, Features)
# Channels = number of concentrations (T)
# -------------------------------------------------
X_train = X_train.reshape(-1, T, F)
X_val = X_val.reshape(-1, T, F)

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)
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
# 5) CNN MODEL (unchanged)
# -------------------------------------------------
class CNN(nn.Module):
    def __init__(self, input_channels, input_size, num_cnn_layers=5, dropout_prob=0.2):
        super(CNN, self).__init__()

        layers = []
        in_channels = input_channels
        feature_size = input_size

        for i in range(num_cnn_layers):
            out_channels = 16 * (2 ** i)
            layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
            layers.append(nn.Dropout(dropout_prob))

            in_channels = out_channels
            feature_size //= 2

        self.conv_layers = nn.Sequential(*layers)
        self.fc1 = nn.Linear(in_channels * feature_size, 128)
        self.dropout = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(128, input_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(torch.relu(self.fc1(x)))
        return self.sigmoid(self.fc2(x))


model = CNN(input_channels=T, input_size=F, num_cnn_layers=5, dropout_prob=0.2)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

num_epochs = 100
clip_value = 1.0

loss_csv_path = os.path.join(output_dir, "training_loss_SEQ_CNN.csv")
best_model_path = os.path.join(output_dir, "SeqCNN_best.pth")

best_val_loss = float("inf")

# -------------------------------------------------
# 6) TRAINING LOOP
# -------------------------------------------------
for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0

    for xb, yb in train_loader:
        optimizer.zero_grad()

        pred = model(xb)
        loss = criterion(pred, yb)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            pred = model(xb)
            val_loss += criterion(pred, yb).item()

    val_loss /= len(val_loader)

    print(
        f"Epoch {epoch + 1}/{num_epochs} | "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f}"
    )

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)
        print(
            f"Best model updated at epoch {epoch + 1} "
            f"(Val Loss: {best_val_loss:.6f})"
        )

print("Training complete.")
print("Best model saved at:", best_model_path)
