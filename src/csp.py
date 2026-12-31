import numpy as np
from scipy.linalg import eigh
import mne
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

def mixed_power(w: np.ndarray, C: np.ndarray) -> float:
    return float(w @ C @ w)

def find_filters(C_left: np.ndarray, C_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shares, filters = eigh(C_left, C_left + C_right)
    return shares, filters

def load_trials(filename: str) -> tuple[np.ndarray, np.ndarray]:
    raw = mne.io.read_raw_edf(project_root/"data"/filename, preload=True, verbose=False)
    raw.filter(8, 13, verbose=False)
    fs = raw.info["sfreq"]
    X = raw.get_data() * 1_000_000

    trial_list = []
    label_list = []
    for onset, label in zip(raw.annotations.onset, raw.annotations.description):
        if label == "T0":
            continue
        start = int(round((onset + 1) * fs))
        stop = start + int(2 * fs)
        trial_list.append(X[:, start: stop])
        label_list.append(label)

    return np.array(trial_list), np.array(label_list)

C_left = np.array([[5.0, 4.0], [4.0, 5.0]])
C_right = np.array([[5.0, 0.0], [0.0, 5.0]])

for w in [np.array([1.0, 0.0]), np.array([1.0, -1.0]), np.array([1.0, 1.0])]:
    print(w, "left:", mixed_power(w, C_left), "right:", mixed_power(w, C_right))

shares, filters = find_filters(C_left, C_right)
print("shares:", shares)
print("lowest left share:", filters[:, 0])
print("highest left share:", filters[:, 1])

trials, labels = load_trials("S001R04.edf")
print("shape:", trials.shape)
print("left:", (labels == "T1").sum(), "right:", (labels == "T2").sum())
print("C3 variance:", trials[:, 8].var())