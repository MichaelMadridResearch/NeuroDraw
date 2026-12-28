import mne
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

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