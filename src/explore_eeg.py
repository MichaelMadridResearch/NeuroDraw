import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import welch

project_root = Path(__file__).resolve().parent.parent
file_path = project_root/"data"/"S001R04.edf"

raw = mne.io.read_raw_edf(file_path, preload=True, verbose=True)

# extract raw info from the data
sampling_frequency = raw.info["sfreq"]
num_channels = raw.info["nchan"]
channel_names = raw.ch_names
num_samples = raw.n_times
annotations = raw.annotations

duration = num_samples * (1/sampling_frequency)
sampling_interval_ms = (1/sampling_frequency) * 1000
total_measurements = num_channels * num_samples

window_ms = 400
samples_in_window = window_ms / sampling_interval_ms

# 2-dimensional array, 64 electrodes and 20000 samples
X = raw.get_data()

# find the electrode nodes in the array
c3_index = channel_names.index("C3..")
cz_index = channel_names.index("Cz..")
c4_index = channel_names.index("C4..")

n_samples_5s = int(sampling_frequency * 5)

# Calculates 1D ndarray containting 5s of uV readings for each channel
c3 = X[c3_index, 0:n_samples_5s] * 1_000_000
cz = X[cz_index, 0:n_samples_5s] * 1_000_000
c4 = X[c4_index, 0:n_samples_5s] * 1_000_000

# CUT SAMPLES

for onset, length, label in zip(annotations.onset[:5], annotations.duration[:5], annotations.description[:5]):
    print(f"{label} starts at {onset:.2f} s and lasts {length:.2f} s")

motor_rows = [c3_index, cz_index, c4_index]
trial_list = []
label_list = []

for onset, label in zip(annotations.onset, annotations.description):
    if label == "T0":
        continue

    start = int(round((onset + 1) * sampling_frequency))
    stop = start + int (2 * sampling_frequency)

    trial = X[motor_rows, start:stop] * 1_000_000
    trial_list.append(trial)
    label_list.append(label)

trials = np.array(trial_list)
labels = np.array(label_list)

freqs, all_power = welch(trials, fs=sampling_frequency, nperseg=160)

left_c3 = all_power[labels == "T1", 0, :].mean(axis=0)
right_c3 = all_power[labels == "T2", 0, :].mean(axis=0)

print(all_power.shape)

plt.figure(figsize=(9,4))
plt.semilogy(freqs, left_c3, label = "Left fist")
plt.semilogy(freqs, right_c3, label = "Right fist")
plt.axvspan(8, 13, alpha = 0.3)
plt.xlim(0, 40)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (uV²/Hz)")
plt.title("C3: imagined left vs right fist (average)")
plt.legend()
plt.tight_layout()
plt.savefig(project_root/"figures"/"03_c3_left_vs_right.png", dpi=200)
plt.show()

left_c4 = all_power[labels == "T1", 2, :].mean(axis=0)
right_c4 = all_power[labels == "T2", 2, :].mean(axis=0)

plt.figure(figsize=(9, 4))
plt.semilogy(freqs, left_c4, label="Left fist")
plt.semilogy(freqs, right_c4, label="Right fist")
plt.axvspan(8, 13, alpha=0.3)
plt.xlim(0, 40)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power (uV²/Hz)")
plt.title("C4: imagined left vs right fist (average)")
plt.legend()
plt.tight_layout()
plt.savefig(project_root/"figures"/"04_c4_left_vs_right.png", dpi=200)
plt.show()

# Decoder, seperate left from right
mu_mask = (freqs >= 8) & (freqs < 13) # mu freq is 8 to 13 Hz
mu_power = all_power[:, :, mu_mask].mean(axis=2)

mu_c3 = np.log10(mu_power[:, 0])
mu_c4 = np.log10(mu_power[:, 2])

is_left = labels == "T1"
is_right = labels == "T2"

plt.figure(figsize=(6,6))
plt.scatter(mu_c3[is_left], mu_c4[is_left], label="Left fist")
plt.scatter(mu_c3[is_right], mu_c4[is_right], label = "Right fist")
plt.plot([0.9, 1.8], [0.9, 1.8], "k--", label="C3 = C4")
plt.xlabel("Mu power at C3 (log)")
plt.ylabel("Mu power at C4 (log)")
plt.legend()
plt.tight_layout()
plt.savefig(project_root/"figures"/"05_features.png", dpi=200)
plt.show()

# C3 weaker than C4 means right fist, otherwise left
predictions = np.where(mu_c3 < mu_c4, "T2", "T1")

correct = predictions == labels
print("Accuracy:", correct.mean())
print("Left correct:", correct[is_left].sum(), "of", is_left.sum())
print("Right correct:", correct[is_right].sum(), "of", is_right.sum())

# plt.figure(figsize=(9, 4))
# plt.semilogy(freqs, power)
# plt.axvspan(8, 13, alpha=0.3) # 8-13Hz Mu range
# plt.xlim(0, 40)
# plt.xlabel("Frequency (Hz)")
# plt.ylabel("Power (uV²/Hz)")
# plt.title("C3 during one imagined right fist movement")
# plt.savefig(project_root/"figures"/"02_c3_spectrum.png", dpi=200)
# plt.show()

# ============= PLOT EEG ==================

# Building the time axis
time = np.arange(n_samples_5s) / sampling_frequency

# Create three stacked plots
fig, axes = plt.subplots(3, 1, sharex=True, figsize = (10, 6))

# Drawing C3
axes[0].plot(time, c3)
axes[0].set_ylabel("C3 (uV)")
axes[0].axvspan(1.0, 1.4, alpha = 0.3)

# Drawing CZ
axes[1].plot(time, cz)
axes[1].set_ylabel("CZ (uV)")
axes[1].axvspan(1.0, 1.4, alpha = 0.3)

# Drawing C4
axes[2].plot(time, c4)
axes[2].set_ylabel("C4 (uV)")
axes[2].axvspan(1.0, 1.4, alpha = 0.3)

# Label
axes[2].set_xlabel("Time (s)")
fig.suptitle("Raw EEG over the motor cortex, first 5 sec")

#Save
figures_folder = project_root / "figures"
figures_folder.mkdir(exist_ok=True)
fig.savefig(figures_folder / "0.1_raw_motor_eeg.png", dpi=200)



