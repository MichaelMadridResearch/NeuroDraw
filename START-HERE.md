# NeuroDraw | How much control does a decoder give you?

Extract the whole folder. Open NeuroDraw as its own folder in Cursor, not inside your old tracker. In Terminal → New Terminal run **python3 draw.py** (macOS/Linux) or **py draw.py** (Windows). If python is your working Python 3 command, use python draw.py. No package install for the viewer if your Python includes Tk. Test with python3 -m tkinter. If unavailable, install Python with Tcl/Tk support from https://www.python.org/downloads/ or use your OS package for Tk. No headset, account, cloud or API needed.

## First build session

1. **Make a mark.** Press K and alternate the left and right arrows. Backspace undoes one stroke. Read path() in draw.py. Predict the endpoint for left, left, right. Explain why the drawing moves up when the screen coordinate decreases.
2. **Watch it fail.** Press E then Space. N steps through one trial at a time. R resets. The solid path comes only from the decoder's right-class scores. The dashed path uses the recorded task cues, not an actual drawing or a measurement of someone's intention. The participant did not use this app. This is a demonstration using one person's recorded EEG, not a live BCI.
3. **Own the next change.** In draw.py edit only decide(). The original threshold is 0.5. Make the pen abstain if the score falls strictly between 0.35 and 0.65. Never consult cues or waveforms in this function. Save, close the window, restart and compare. Try 0.2 to 0.8 next. These scores are not calibrated confidence estimates.
4. **Check the tradeoff.** Write down correct, wrong, skipped, and coverage = (correct + wrong) / 15. Record wrong / 15 too. The default is 5 correct, 10 wrong, 0 skipped. Does abstaining help enough to justify the missed commands? Watch for confident errors. Don't claim improvement on unseen data after experimenting on these same trials.
5. **Make control visible.** Build a preview bubble for uncertain decisions instead of silently dropping them. Allow an accessible input to accept, undo or reject. Test it in keyboard mode. Ask a potential user what correction method they prefer before claiming usefulness. Compare with plain keyboard control; fewer mistakes alone does not mean less effort.

Film the two paths diverging, freeze the first mistake and show the EEG trace. Add a screen label: “Recorded motor imagery EEG, offline replay.” Never call it your own live brain signal. The screen animation is paced for clarity, not real-time inference.

## When you want to learn the decoder

The viewer reads replay.csv. It contains cues, precomputed scores and a two-second C3 excerpt per trial. To regenerate it, use a new Python environment in this folder. On Windows substitute py for python3 and .venv\Scripts\Activate.ps1 for the activation line.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python decode.py
    python draw.py

Read decode.py one function at a time. R04 is training, R08 development. T1 and T2 here indicate imagined left and right fist cues. At 160 samples/s the interval from 1 to 3 seconds after a cue contains 320 samples per channel. For C3, Cz and C4, estimate spectral power with Welch's method in two bands, 8 to under 13 Hz and 13 to under 30 Hz. Log-transform six powers. Scale on training data only. Fit logistic regression. Follow one trial from its 3 × 320 samples to six numbers to one score. Rebuild features() in a separate file before trying more complex models.

Development confusion matrix, left then right, true classes in rows: [[4,4],[6,1]]. Balanced accuracy is the mean of 4/8 and 1/7, about 32.1%. A constant-class baseline gets 50% balanced accuracy. Don't reverse labels after looking at errors. No held-out test recording is included. In a future experiment lock the decoder and rendering rule before scoring a fresh run. A learned shared-control aid should not substitute its own drawing for the person's choices.

## Data credit

S001R04 and S001R08, plus derived replay: Schalk, G. (2009). [EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/), PhysioNet, RRID:SCR_007345, https://doi.org/10.13026/C28G6P. [ODC Attribution 1.0](https://opendatacommons.org/licenses/by/1-0/). Schalk et al., [BCI2000](https://doi.org/10.1109/TBME.2004.827072). Goldberger et al., [PhysioNet](https://doi.org/10.1161/01.CIR.101.23.e215). Keep attribution with shared derivatives.
