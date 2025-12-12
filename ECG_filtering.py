import argparse
import pandas as pd
import numpy as np
import wfdb
import ast
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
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

def butter_lowpass(cutoff_hz, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff_hz / nyq, btype="lowpass")
    return b, a

def notch_filter(freq_hz, fs, q=30.0):
    b, a = iirnotch(w0=freq_hz / (0.5 * fs), Q=q)
    return b, a
def detect_r_peaks(signal, fs):
    distance = int(0.2 * fs)
    peaks, _ = find_peaks(signal, distance=distance, height=np.mean(signal))
    return peaks
def heart_rate_from_r_peaks(r_peaks, fs):
    rr_intervals = np.diff(r_peaks) / fs
    heart_rates = 60.0 / rr_intervals
    return heart_rates
def diagnose_heart_condition(r_peaks, fs):
    rr_intervals = np.diff(r_peaks) / fs
    mean_rr = np.mean(rr_intervals)
    std_rr = np.std(rr_intervals)
    
    if std_rr > 0.1 * mean_rr:
        return "Arrhythmia suspected"
    else:
        return "Normal rhythm"



def remove_baseline_wander(signals, fs, window_sec=0.8):
    if not window_sec or window_sec <= 0:
        return signals
    window_samples = max(3, int(window_sec * fs))
    baseline = uniform_filter1d(signals, size=window_samples, axis=1, mode="nearest")
    return signals - baseline

def clean_ecg(
    signals,
    fs,
    hp_cutoff=0.5,
    notch_freq=60.0,
    notch_q=30.0,
    lp_cutoff=40.0,
    baseline_window_s=0.8,
):
    cleaned = np.asarray(signals, dtype=np.float64)
    nyquist = 0.5 * fs

    if baseline_window_s:
        cleaned = remove_baseline_wander(cleaned, fs, baseline_window_s)

    if hp_cutoff and 0 < hp_cutoff < nyquist:
        b_hp, a_hp = butter_highpass(hp_cutoff, fs, order=4)
        cleaned = filtfilt(b_hp, a_hp, cleaned, axis=1)

    if notch_freq and notch_freq < nyquist:
        b_notch, a_notch = notch_filter(notch_freq, fs, q=notch_q)
        cleaned = filtfilt(b_notch, a_notch, cleaned, axis=1)

    if lp_cutoff and lp_cutoff < nyquist:
        b_lp, a_lp = butter_lowpass(lp_cutoff, fs, order=4)
        cleaned = filtfilt(b_lp, a_lp, cleaned, axis=1)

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
parser.add_argument(
    "--hp-cutoff",
    type=float,
    default=0.5,
    help="High-pass cutoff frequency (Hz) to remove baseline wander.",
)
parser.add_argument(
    "--lp-cutoff",
    type=float,
    default=40.0,
    help="Low-pass cutoff frequency (Hz) to remove muscle/high-frequency noise.",
)
parser.add_argument(
    "--baseline-window",
    type=float,
    default=0.8,
    help="Seconds for moving-average baseline removal (set 0 to disable).",
)
parser.add_argument(
    "--notch-freq",
    type=float,
    default=60.0,
    help="Powerline notch frequency in Hz (set 0 to skip).",
)
parser.add_argument(
    "--notch-q",
    type=float,
    default=30.0,
    help="Quality factor for the notch filter (higher = narrower notch).",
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
X_filtered = clean_ecg(
    X,
    sampling_rate,
    hp_cutoff=args.hp_cutoff,
    notch_freq=args.notch_freq,
    notch_q=args.notch_q,
    lp_cutoff=args.lp_cutoff,
    baseline_window_s=args.baseline_window,
)

rec_idx = int(np.clip(args.record_index, 0, X.shape[0] - 1))
lead_idx = int(np.clip(args.lead_index, 0, X.shape[2] - 1))
ecg_id = Y.index[rec_idx]
title = f"ECG {ecg_id} (record {rec_idx}), Lead {lead_idx}"
r_peaks = detect_r_peaks(X_filtered[rec_idx, :, lead_idx], sampling_rate)
heart_rates = heart_rate_from_r_peaks(r_peaks, sampling_rate)
diagnosis = diagnose_heart_condition(r_peaks, sampli
print(f"Detected R-peaks at samples: {r_peaks}")
print(f"Estimated heart rates (bpm) between R-peaks: {heart_rates}")
print(f"Diagnosis: {diagnosis}")

plot_example(X[rec_idx, :, lead_idx], X_filtered[rec_idx, :, lead_idx], sampling_rate, title=title)