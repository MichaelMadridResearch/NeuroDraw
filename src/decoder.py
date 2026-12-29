import mne
import numpy as np
from pathlib import Path
from scipy.signal import welch
from mne.datasets import eegbci

project_root = Path(__file__).resolve().parent.parent

def load_features(filename: str) -> tuple[np.ndarray, np.ndarray]:
    raw = mne.io.read_raw_edf(project_root/"data"/filename,preload=True,verbose=False)
    fs = raw.info["sfreq"]
    X = raw.get_data()

    def laplacian(center: str, neighbors: list[str]) -> np.ndarray:
        c = raw.ch_names.index(center)
        n = [raw.ch_names.index(name) for name in neighbors]
        return X[c] - X[n].mean(axis=0)

    c3_clean = laplacian("C3..", ["Fc3.", "Cp3.", "C5..", "C1.."])
    c4_clean = laplacian("C4..", ["Fc4.", "Cp4.", "C6..", "C2.."])
    signals = np.array([c3_clean, c4_clean])

    trial_list = []
    label_list = []
    for onset, label in zip(raw.annotations.onset, raw.annotations.description):
        if label == "T0":
            continue
        start = int(round((onset+1)*fs))
        stop = start + int(2*fs)
        trial_list.append(signals[:, start:stop] * 1_000_000)
        label_list.append(label)

    trials = np.array(trial_list)
    labels = np.array(label_list)

    freqs, all_power = welch(trials, fs=fs, nperseg=160)
    mu_mask = (freqs >= 8) & (freqs < 13)
    mu_power = all_power[:, :, mu_mask].mean(axis=2)

    features = np.log10(mu_power)
    return features, labels

for filename in ["S001R04.edf", "S001R08.edf"]:
    features, labels = load_features(filename)
    predictions = np.where(features[:, 0] < features[:, 1], "T2", "T1")
    correct = predictions == labels

    print(filename, "accuracy:", correct.mean())
    for fist in ["T1", "T2"]:
        print("  ", fist, correct[labels==fist].sum(), "of", (labels == fist).sum())

train_X, train_labels = load_features("S001R04.edf")
test_X, test_labels = load_features("S001R08.edf")

y = (train_labels == "T2").astype(float) # rigth = 1, left = 0

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1/(1 + np.exp(-z))

def train(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mean, std = X.mean(axis=0), X.std(axis=0)
    Z = (X - mean)/std

    w = np.zeros(2)
    b = 0.0

    for step in range(2000):
        p = sigmoid(Z @ w + b)
        error = p - y
        w -= 0.1 * (Z.T @ error)/len(y)
        b -= 0.1 * error.mean()

    return w, b, mean, std

def evaluate(
    X: np.ndarray,
    labels: np.ndarray,
    w: np.ndarray,
    b: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> float:
    Z = (X - mean)/std
    guesses = np.where(sigmoid(Z @ w + b) > 0.5, "T2", "T1")
    return float((guesses == labels).mean())

def score_subject(subject: int) -> float:
    files = eegbci.load_data(subject, [4, 8], path=project_root/"data", update_path=False)

    train_X, train_labels = load_features(str(files[0]))
    test_X, test_labels = load_features(str(files[1]))

    y = (train_labels == "T2").astype(float)
    w, b, mean, std = train(train_X, y)
    return evaluate(test_X, test_labels, w, b, mean, std)

w, b, mean, std = train(train_X, y)
print("weights:", w, "bias:", b)
print("R04", evaluate(train_X, train_labels, w, b, mean, std))
print("R08", evaluate(test_X, test_labels, w, b, mean, std))
scores = []
for subject in range(1, 11):
    score = score_subject(subject)
    scores.append(score)
    print("person", subject, round(score, 3))

print("average:", round(np.mean(scores), 3))