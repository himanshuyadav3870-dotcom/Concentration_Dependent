import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from skimage.metrics import structural_similarity as ssim

# -------------------------------------------------
# 1) PATHS
# -------------------------------------------------
base_dir = os.path.join("data", "preprocessed_data_1")
model_dir = os.path.join(base_dir, "BiLSTM_SEQ_1nM_to_0.75M_predict_2M")
output_dir = os.path.join(model_dir, "predictions_on_test")
os.makedirs(output_dir, exist_ok=True)

# Select the model checkpoint to load
model_path = os.path.join(model_dir, "SeqBiLSTM_epoch_50.pth")

# -------------------------------------------------
# 2) LABELS (MUST MATCH TRAINING)
# -------------------------------------------------
seq_labels = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]  # 1nM to 0.75M mapping
label_075M = 3
label_2M = 1

sample_col = "sample_id"
conc_col = "concentration"

# -------------------------------------------------
# 3) MODEL DEFINITION (SAME AS TRAINING)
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
        out, _ = self.lstm(x)     # (B, T, 2H)
        last = out[:, -1, :]      # (B, 2H)
        pred = self.fc(last)      # (B, F)
        return self.sigmoid(pred)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# 4) LOAD TEST DATA
# -------------------------------------------------
test_data = pd.read_csv(os.path.join(base_dir, "test_data.csv"))

# Intensity columns assumed to be everything except last 2 metadata columns
intensity_cols = test_data.columns[:-2]
num_features = len(intensity_cols)
T = len(seq_labels)

# -------------------------------------------------
# 5) LOAD TRAINED MODEL
# -------------------------------------------------
hidden_size = 256
num_layers = 4

model = SeqBiLSTM(num_features, hidden_size, num_layers).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# -------------------------------------------------
# 6) BUILD TEST SEQUENCES
# -------------------------------------------------
def build_test_sequences(sample_df, use_full_sequence=True):
    """
    Returns:
        X_seq: (N, T, F) sequences
        y_true_2M: (N, F) actual 2M spectra (if available), else None
    """
    conc_to_spec = {}

    for lab in seq_labels + [label_2M]:
        subset = sample_df[sample_df[conc_col] == lab]

        if "spectrum_id" in sample_df.columns:
            subset = subset.sort_values("spectrum_id")

        conc_to_spec[lab] = subset[intensity_cols].values

    lens = [len(conc_to_spec[lab]) for lab in seq_labels]
    n_seq = min(lens) if use_full_sequence else len(conc_to_spec[label_075M])

    if n_seq == 0:
        return np.empty((0, T, num_features)), None

    X_list = []
    for k in range(n_seq):
        if use_full_sequence:
            seq_k = [conc_to_spec[lab][k] for lab in seq_labels]
        else:
            # Only 0.75M spectrum is given; pad remaining steps with the same value
            s075 = conc_to_spec[label_075M][k]
            seq_k = [s075 for _ in seq_labels]

        X_list.append(np.stack(seq_k, axis=0))  # (T, F)

    X_seq = np.stack(X_list, axis=0)

    # Extract actual 2M if available
    y_true = conc_to_spec[label_2M]
    if len(y_true) >= n_seq:
        y_true = y_true[:n_seq]
    else:
        y_true = None

    return X_seq, y_true

# -------------------------------------------------
# 7) PREDICT PER SAMPLE
# -------------------------------------------------
all_metrics = []

for sample_id in range(1, 6):
    print(f"\nProcessing Sample {sample_id}")

    sdf = test_data[test_data[sample_col] == sample_id]
    if len(sdf) == 0:
        print("   No data found. Skipping.")
        continue

    use_full_sequence = True  # recommended mode

    X_seq, y_true_2M = build_test_sequences(sdf, use_full_sequence=use_full_sequence)
    if len(X_seq) == 0:
        print("   Could not build valid sequences. Skipping.")
        continue

    X_t = torch.tensor(X_seq, dtype=torch.float32).to(device)

    with torch.no_grad():
        y_pred_2M = model(X_t).cpu().numpy()

    # Save predicted spectra
    pred_df = pd.DataFrame(
        y_pred_2M,
        columns=[f"RamanShift_{i+1}" for i in range(num_features)]
    )
    pred_df.insert(0, "Sample ID", sample_id)
    pred_df.insert(1, "Type", "Predicted_2M")

    pred_path = os.path.join(output_dir, f"predicted_2M_sample_{sample_id}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"   Saved predictions: {pred_path}")

    # Evaluate only if ground-truth 2M exists
    if y_true_2M is not None:
        act_df = pd.DataFrame(
            y_true_2M,
            columns=[f"RamanShift_{i+1}" for i in range(num_features)]
        )
        act_df.insert(0, "Sample ID", sample_id)
        act_df.insert(1, "Type", "Actual_2M")

        comb_df = pd.concat([act_df, pred_df], ignore_index=True)
        comb_path = os.path.join(output_dir, f"actual_vs_pred_2M_sample_{sample_id}.csv")
        comb_df.to_csv(comb_path, index=False)
        print(f"   Saved actual vs predicted: {comb_path}")

        # Metrics per replicate
        for i in range(len(y_true_2M)):
            yt = y_true_2M[i]
            yp = y_pred_2M[i]

            r2 = r2_score(yt, yp)
            rmse = np.sqrt(mean_squared_error(yt, yp))
            ssim_val = ssim(yt, yp, data_range=1.0)

            all_metrics.append([sample_id, i + 1, r2, rmse, ssim_val])

            # Plot prediction vs actual
            plt.figure(figsize=(8, 4))
            plt.plot(yt, label="Actual 2M", linewidth=1)
            plt.plot(yp, label="Predicted 2M", linestyle="--", linewidth=1)
            plt.title(
                f"Sample {sample_id} | Spectrum {i + 1} | "
                f"R2={r2:.3f}, RMSE={rmse:.3f}, SSIM={ssim_val:.3f}"
            )
            plt.xlabel("Raman shift index")
            plt.ylabel("Intensity")
            plt.legend()
            plt.show()

# Save metrics summary
if len(all_metrics) > 0:
    metrics_df = pd.DataFrame(
        all_metrics,
        columns=["Sample ID", "Spectrum ID", "R2", "RMSE", "SSIM"]
    )
    metrics_path = os.path.join(output_dir, "SEQ_BiLSTM_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\nSaved metrics: {metrics_path}")
else:
    print("\nNo ground-truth 2M spectra found. Only predictions were saved.")
