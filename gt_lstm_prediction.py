import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from skimage.metrics import structural_similarity as ssim

# -------------------------------------------------
# 1) PATHS
# -------------------------------------------------
base_dir = os.path.join("data", "preprocessed_data_1")
model_dir = os.path.join(
    base_dir,
    "LSTM_SEQ_results_with_dropout_1nM_to_0.75M_predict_2M"
)
output_dir = os.path.join(model_dir, "predictions_test")
os.makedirs(output_dir, exist_ok=True)

best_model_path = os.path.join(model_dir, "LSTM_SEQ_best.pth")

# -------------------------------------------------
# 2) LABELS (must match training)
# -------------------------------------------------
seq_labels = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]
label_2M = 1

sample_col = "sample_id"
conc_col = "concentration"

# -------------------------------------------------
# 3) MODEL DEFINITION (same as training)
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
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]
        last = self.dropout(last)
        out = self.fc(last)
        return self.sigmoid(out)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------
# 4) LOAD TEST DATA AND BUILD SEQUENCES
# -------------------------------------------------
test_data = pd.read_csv(os.path.join(base_dir, "test_data.csv"))
intensity_cols = test_data.columns[:-2]

F = len(intensity_cols)
T = len(seq_labels)

def build_test_sequences(sample_df):
    conc_to_spec = {}

    for lab in seq_labels + [label_2M]:
        sub = sample_df[sample_df[conc_col] == lab]

        if "spectrum_id" in sub.columns:
            sub = sub.sort_values("spectrum_id")

        conc_to_spec[lab] = sub[intensity_cols].values

    n_seq = min(len(conc_to_spec[lab]) for lab in seq_labels)

    if n_seq == 0:
        return np.empty((0, T, F)), None

    X_list = []
    for k in range(n_seq):
        seq_k = np.stack(
            [conc_to_spec[lab][k] for lab in seq_labels],
            axis=0
        )
        X_list.append(seq_k)

    X_seq = np.stack(X_list)  # (N, T, F)

    y_true = (
        conc_to_spec[label_2M][:n_seq]
        if len(conc_to_spec[label_2M]) >= n_seq
        else None
    )

    return X_seq, y_true

# -------------------------------------------------
# 5) LOAD MODEL
# -------------------------------------------------
model = LSTM(F, hidden_size=256, num_layers=4, dropout_prob=0.2).to(device)
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()

all_metrics = []

# -------------------------------------------------
# 6) PREDICT PER SAMPLE
# -------------------------------------------------
for sample_id in range(1, 6):
    print(f"\nProcessing Sample {sample_id}")

    sdf = test_data[test_data[sample_col] == sample_id]
    if len(sdf) == 0:
        print("No data found. Skipping.")
        continue

    X_seq, y_true_2M = build_test_sequences(sdf)
    if len(X_seq) == 0:
        print("Could not build sequences. Skipping.")
        continue

    X_t = torch.tensor(X_seq, dtype=torch.float32).to(device)

    with torch.no_grad():
        pred_2M = model(X_t).cpu().numpy()  # (N, F)

    # Save predictions
    pred_df = pd.DataFrame(
        pred_2M,
        columns=[f"RamanShift_{i+1}" for i in range(F)]
    )
    pred_df.insert(0, "Sample ID", sample_id)
    pred_df.insert(1, "Type", "Predicted_2M")

    pred_path = os.path.join(output_dir, f"LSTM_SEQ_pred_2M_sample_{sample_id}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved predictions to: {pred_path}")

    # If actual 2M is available, evaluate and plot
    if y_true_2M is not None:
        act_df = pd.DataFrame(
            y_true_2M,
            columns=[f"RamanShift_{i+1}" for i in range(F)]
        )
        act_df.insert(0, "Sample ID", sample_id)
        act_df.insert(1, "Type", "Actual_2M")

        comb_df = pd.concat([act_df, pred_df], ignore_index=True)
        comb_path = os.path.join(
            output_dir,
            f"LSTM_SEQ_actual_vs_pred_2M_sample_{sample_id}.csv"
        )
        comb_df.to_csv(comb_path, index=False)
        print(f"Saved actual vs predicted to: {comb_path}")

        for i in range(len(y_true_2M)):
            yt = y_true_2M[i]
            yp = pred_2M[i]

            r2_val = r2_score(yt, yp)
            rmse_val = np.sqrt(mean_squared_error(yt, yp))
            ssim_val = ssim(yt, yp, data_range=1.0)

            all_metrics.append([sample_id, i + 1, r2_val, rmse_val, ssim_val])

            plt.figure(figsize=(9, 4))
            plt.plot(yt, label="Actual 2M", linewidth=1)
            plt.plot(yp, label="Predicted 2M", linestyle="--", linewidth=1)
            plt.title(
                f"LSTM-SEQ | Sample {sample_id} Spectrum {i+1} | "
                f"R2={r2_val:.3f} RMSE={rmse_val:.3f} SSIM={ssim_val:.3f}"
            )
            plt.xlabel("Raman shift index")
            plt.ylabel("Intensity")
            plt.legend()
            plt.show()

# -------------------------------------------------
# 7) SAVE METRICS
# -------------------------------------------------
if len(all_metrics) > 0:
    met_df = pd.DataFrame(
        all_metrics,
        columns=["Sample ID", "Spectrum ID", "R2", "RMSE", "SSIM"]
    )
    met_path = os.path.join(output_dir, "LSTM_SEQ_metrics.csv")
    met_df.to_csv(met_path, index=False)
    print(f"\nMetrics saved to: {met_path}")
else:
    print("\nNo ground-truth 2M spectra found. Only predictions were saved.")
