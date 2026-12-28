"""Optional: reproduce the development replay. No third recording or live input."""
from pathlib import Path
import csv
import mne
import numpy as np
from scipy.signal import welch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, balanced_accuracy_score

ROOT = Path(__file__).resolve().parent

def trials(run):
    raw = mne.io.read_raw_edf(ROOT/'data'/f'S001R{run:02d}.edf', preload=True, verbose=False)
    mne.datasets.eegbci.standardize(raw)
    assert raw.info['sfreq'] == 160
    samples = raw.get_data(picks=['C3','Cz','C4'], units='uV')
    cues, _ = mne.events_from_annotations(raw, event_id={'T1':1,'T2':2}, verbose=False)
    # One 2-second window per cue. Columns 160 through 479 relative to cue onset.
    epochs = np.stack([samples[:,i+160:i+480] for i,_,_ in cues])
    assert epochs.shape == (len(cues),3,320)
    return epochs, cues[:,2]-1

def features(x):
    frequencies, density = welch(x, fs=160, nperseg=160)
    bands = []
    for low, high in [(8,13),(13,30)]:
        inside = (frequencies>=low) & (frequencies<high)
        bands.append(density[:,:,inside].sum(axis=-1))  # bin width = 1 Hz
    return np.log(np.column_stack(bands)+1e-12)

if __name__ == '__main__':
    train, y = trials(4)
    dev, truth = trials(8)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced',max_iter=1000))
    model.fit(features(train), y)
    scores = model.predict_proba(features(dev))[:,1]
    pred = (scores>0.5).astype(int)
    print('Rows: cued left/right. Columns: predicted left/right.')
    print(confusion_matrix(truth, pred))
    print('Balanced accuracy:', balanced_accuracy_score(truth,pred))
    with (ROOT/'replay.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['cue','score_right']+[f'C3_uV_{i}' for i in range(320)])
        for cue,score,epoch in zip(truth,scores,dev):
            writer.writerow([cue,score,*np.round(epoch[0],3)])
