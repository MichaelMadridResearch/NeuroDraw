import numpy as np
from scipy.linalg import eigh
import mne
from pathlib import Path
from decoder import train, evaluate
from mne.datasets import eegbci

project_root = Path(__file__).resolve().parent.parent

def mixed_power(w: np.ndarray, C: np.ndarray) -> float:
    return float(w @ C @ w)

def find_filters(C_left: np.ndarray, C_right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shares, filters = eigh(C_left, C_left + C_right)
    return shares, filters

def average_covariance(trials: np.ndarray) -> np.ndarray:
    covariances = []
    for trial in trials:
        C = trial @ trial.T / trial.shape[1]
        covariances.append(C)
    return np.mean(covariances, axis = 0)

def shrink(C: np.ndarray, alpha: float) -> np.ndarray:
    average_power = np.trace(C) / len(C)
    return (1-alpha) * C + alpha * average_power * np.eye(len(C))

def csp_features(trials: np.ndarray, W: np.ndarray) -> np.ndarray:
    features = []
    for trial in trials:
        mixed = W.T @ trial
        features.append(np.log10(mixed.var(axis=1)))
    return np.array(features)

def score_subject_csp(
        subject: int, 
        train_runs: list[int],
        test_run: int,
        alpha: float= 0.0,
        high: float = 13.0) -> float:
    files = eegbci.load_data(subject, train_runs + [test_run], path=project_root / "data", update_path=False)

    loaded = [load_trials(str(file), high) for file in files[:-1]]
    train_trials = np.concatenate([trials for trials, labels in loaded])
    train_labels = np.concatenate([labels for trials, labels in loaded])
    test_trials, test_labels = load_trials(str(files[-1]), high)

    # learn the filters from the training trials only
    C_left = average_covariance(train_trials[train_labels == "T1"])
    C_right = average_covariance(train_trials[train_labels == "T2"])
    shares, filters = find_filters(shrink(C_left, alpha), shrink(C_right, alpha))
    W = filters[:, [0, -1]]

    train_features = csp_features(train_trials, W)
    test_features = csp_features(test_trials, W)

    y = (train_labels == "T2").astype(float)
    w, b, mean, std = train(train_features, y)
    return evaluate(test_features, test_labels, w, b, mean, std)

def load_trials(filename: str, high: float = 13.0) -> tuple[np.ndarray, np.ndarray]:
    raw = mne.io.read_raw_edf(project_root/"data"/filename, preload=True, verbose=False)
    raw.filter(8, high, verbose=False)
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

if __name__ == "__main__":
    small_scores = []
    big_scores = []
    for subject in range(11, 31):
        small = score_subject_csp(subject, [4, 8], 12)
        big = score_subject_csp(subject, [4, 8], 12, high=30.0)
        small_scores.append(small)
        big_scores.append(big)
        print("person", subject, round(small, 3), round(big, 3))

    print("8-13 Hz:", round(np.mean(small_scores), 3))
    print("8-30 Hz:", round(np.mean(big_scores), 3))