import argparse
import pandas as pd
import numpy as np
import wfdb
import ast
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch
import matplotlib.pyplot as plt

def load_raw_data(df, sampling_rate, data_dir):
    files = df.filename_lr if sampling_rate == 100 else df.filename_hr
    record_paths = [data_dir / f for f in files]
    data = [wfdb.rdsamp(str(record_path))[0] for record_path in record_paths]
    return np.stack(data, axis=0)

def butter_highpass(cutoff_hz, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="highpass")
    return b, a

def notch_filter(freq_hz, fs, q=30.0):
    b, a = iirnotch(w0=freq_hz / (0.5 * fs), Q=q)
    return b, a

def clean_ecg(signals, fs, hp_cutoff=0.5, notch_freq=60.0):
    b_hp, a_hp = butter_highpass(hp_cutoff, fs, order=4)
    cleaned = filtfilt(b_hp, a_hp, signals, axis=1)
    nyquist = 0.5 * fs
    if notch_freq and notch_freq < nyquist:
        b_notch, a_notch = notch_filter(notch_freq, fs)
        cleaned = filtfilt(b_notch, a_notch, cleaned, axis=1)
    return cleaned

def plot_example(raw_signal, filt_signal, fs, title="Lead I"):
    t = np.arange(raw_signal.shape[0]) / fs
    plt.figure(figsize=(10, 4))
    plt.plot(t, raw_signal, label="Raw", alpha=0.6)
    plt.plot(t, filt_signal, label="Filtered", linewidth=1.2)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

DATA_DIR = Path(__file__).resolve().parent / "data"
sampling_rate = 100

parser = argparse.ArgumentParser(description="Filter PTB-XL ECG signals and plot a selected lead.")
parser.add_argument(
    "--record-index",
    type=int,
    default=0,
    help="Zero-based index of the ECG record to visualize after filtering missing files.",
)
parser.add_argument(
    "--lead-index",
    type=int,
    default=0,
    help="Zero-based lead index to visualize.",
)
args = parser.parse_args()

Y = pd.read_csv(DATA_DIR / "ptbxl_database.csv", index_col="ecg_id")

def record_available(record_rel_path: str) -> bool:
    record_base = DATA_DIR / record_rel_path
    return record_base.with_suffix(".hea").exists()

available = [record_available(filename) for filename in Y.filename_lr]
Y = Y.loc[available]

if Y.empty:
    raise RuntimeError("No ECG header files found in the data directory. Download WFDB records into data/.")

Y.scp_codes = Y.scp_codes.apply(ast.literal_eval)

X = load_raw_data(Y, sampling_rate, DATA_DIR)
X_filtered = clean_ecg(X, sampling_rate, hp_cutoff=0.5, notch_freq=60.0)

rec_idx = int(np.clip(args.record_index, 0, X.shape[0] - 1))
lead_idx = int(np.clip(args.lead_index, 0, X.shape[2] - 1))
ecg_id = Y.index[rec_idx]
title = f"ECG {ecg_id} (record {rec_idx}), Lead {lead_idx}"

plot_example(X[rec_idx, :, lead_idx], X_filtered[rec_idx, :, lead_idx], sampling_rate, title=title)