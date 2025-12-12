import argparse
import pandas as pd
import numpy as np
import wfdb
import ast
from pathlib import Path
from scipy.signal import butter, filtfilt, iirnotch, welch, find_peaks
from scipy.ndimage import uniform_filter1d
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
    centered = signal - np.mean(signal)
    distance = max(1, int(0.2 * fs))
    height = np.mean(centered) + 0.5 * np.std(centered)
    peaks, _ = find_peaks(centered, distance=distance, height=height)
    return peaks

def _rr_intervals_seconds(r_peaks, fs):
    if r_peaks.size < 2:
        return np.array([])
    return np.diff(r_peaks) / fs

def heart_rate_from_r_peaks(r_peaks, fs):
    rr_intervals = _rr_intervals_seconds(r_peaks, fs)
    if rr_intervals.size == 0:
        return np.array([])
    with np.errstate(divide="ignore", invalid="ignore"):
        heart_rates = 60.0 / rr_intervals
    return heart_rates

def diagnose_heart_condition(r_peaks, fs):
    rr_intervals = _rr_intervals_seconds(r_peaks, fs)
    if rr_intervals.size == 0:
        return "Insufficient peaks for diagnosis"
    mean_rr = np.mean(rr_intervals)
    std_rr = np.std(rr_intervals)

    if std_rr > 0.1 * mean_rr:
        return "Arrhythmia suspected"
    return "Normal rhythm"

def frequency_metrics(signal, fs):
    if signal.size < 4:
        return {
            "bandpower_low": np.nan,
            "bandpower_mid": np.nan,
            "bandpower_high": np.nan,
            "hf_ratio": np.nan,
            "spectral_centroid": np.nan,
        }

    freq_limit = min(40.0, 0.5 * fs - 1e-6)
    freqs, psd = welch(signal, fs=fs, nperseg=min(2048, signal.size))

    def bandpower(f_low, f_high):
        mask = (freqs >= f_low) & (freqs < min(f_high, freq_limit))
        if not np.any(mask):
            return 0.0
        return float(np.trapz(psd[mask], freqs[mask]))

    low = bandpower(0.5, 5.0)
    mid = bandpower(5.0, 15.0)
    high = bandpower(15.0, freq_limit)
    total = low + mid + high
    hf_ratio = high / total if total > 0 else np.nan
    centroid = float(np.sum(freqs * psd) / np.sum(psd)) if np.sum(psd) > 0 else np.nan

    return {
        "bandpower_low": low,
        "bandpower_mid": mid,
        "bandpower_high": high,
        "hf_ratio": hf_ratio,
        "spectral_centroid": centroid,
    }

def summarize_record(raw_signal, filtered_signal, fs, ecg_id, lead_idx):
    filtered_signal = np.asarray(filtered_signal)
    raw_signal = np.asarray(raw_signal)

    r_peaks = detect_r_peaks(filtered_signal, fs)
    heart_rates = heart_rate_from_r_peaks(r_peaks, fs)
    rr_intervals = _rr_intervals_seconds(r_peaks, fs)

    noise = raw_signal - filtered_signal
    noise_var = float(np.var(noise))
    signal_var = float(np.var(filtered_signal))
    snr = np.inf if noise_var == 0 else 10 * np.log10(signal_var / noise_var)

    freq_info = frequency_metrics(filtered_signal, fs)

    return {
        "ecg_id": int(ecg_id),
        "lead": int(lead_idx),
        "samples": filtered_signal.size,
        "r_peak_count": int(r_peaks.size),
        "mean_hr_bpm": float(np.mean(heart_rates)) if heart_rates.size else np.nan,
        "hr_std_bpm": float(np.std(heart_rates)) if heart_rates.size else np.nan,
        "rr_std_s": float(np.std(rr_intervals)) if rr_intervals.size else np.nan,
        "rms_mV": float(np.sqrt(np.mean(filtered_signal ** 2))),
        "snr_db": snr,
        **freq_info,
    }

def summarize_records(raw_signals, filtered_signals, fs, indices, lead_idx, record_ids):
    rows = []
    for idx in indices:
        row = summarize_record(
            raw_signals[idx, :, lead_idx],
            filtered_signals[idx, :, lead_idx],
            fs,
            record_ids[idx],
            lead_idx,
        )
        rows.append(row)
    return pd.DataFrame(rows)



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
parser.add_argument(
    "--summary-count",
    type=int,
    default=0,
    help="If >0, analyze this many consecutive records starting at --record-index.",
)
parser.add_argument(
    "--summary-output",
    type=Path,
    default=None,
    help="Optional CSV path to store per-record summary metrics.",
)
parser.add_argument(
    "--skip-plot",
    action="store_true",
    help="Skip plotting when running in batch/analysis mode.",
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
record_ids = list(Y.index)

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
ecg_id = record_ids[rec_idx]
title = f"ECG {ecg_id} (record {rec_idx}), Lead {lead_idx}"
r_peaks = detect_r_peaks(X_filtered[rec_idx, :, lead_idx], sampling_rate)
heart_rates = heart_rate_from_r_peaks(r_peaks, sampling_rate)
diagnosis = diagnose_heart_condition(r_peaks, sampling_rate)
print(f"Detected R-peaks at samples: {r_peaks}")
print(f"Estimated heart rates (bpm) between R-peaks: {heart_rates}")
print(f"Diagnosis: {diagnosis}")

if args.summary_count > 0:
    start_idx = rec_idx
    end_idx = min(start_idx + args.summary_count, X.shape[0])
    if start_idx >= end_idx:
        print("No records available for summary with the provided start/count settings.")
    else:
        batch_indices = list(range(start_idx, end_idx))
        summary_df = summarize_records(
            X,
            X_filtered,
            sampling_rate,
            batch_indices,
            lead_idx,
            record_ids,
        )
        with pd.option_context("display.max_rows", None, "display.max_columns", None):
            print("\nBatch summary metrics (signals & systems view):")
            print(summary_df.round(3).to_string(index=False))
        if args.summary_output:
            summary_df.to_csv(args.summary_output, index=False)
            print(f"Saved summary metrics to {args.summary_output}")

if not args.skip_plot:
    plot_example(
        X[rec_idx, :, lead_idx],
        X_filtered[rec_idx, :, lead_idx],
        sampling_rate,
        title=title,
    )