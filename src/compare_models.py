import matplotlib.pyplot as plt
import numpy as np
from mne.datasets import eegbci

from csp import project_root, score_subject_csp
from decoder import evaluate, load_features, train

SUBJECTS = range(11, 31)
TRAIN_RUNS = [4, 8]
TEST_RUN = 12


def score_c3_c4_models(subject: int) -> tuple[float, float]:
    """Score the hand rule and the Laplacian logistic regression for one person."""
    files = eegbci.load_data(
        subject, TRAIN_RUNS + [TEST_RUN], path=project_root / "data", update_path=False
    )
    loaded = [load_features(str(file)) for file in files[:-1]]
    train_X = np.concatenate([features for features, labels in loaded])
    train_labels = np.concatenate([labels for features, labels in loaded])
    test_X, test_labels = load_features(str(files[-1]))

    # hand rule: less mu power at C3 than C4 means right fist
    guesses = np.where(test_X[:, 0] < test_X[:, 1], "T2", "T1")
    hand_rule = float((guesses == test_labels).mean())

    y = (train_labels == "T2").astype(float)
    w, b, mean, std = train(train_X, y)
    logistic = evaluate(test_X, test_labels, w, b, mean, std)
    return hand_rule, logistic


def score_all_models() -> dict[str, list[float]]:
    """Return one score per person for every model."""
    scores: dict[str, list[float]] = {
        "Hand rule\n(C3 vs C4)": [],
        "Laplacian +\nlogistic reg.": [],
        "CSP\n8-13 Hz": [],
        "CSP\n8-30 Hz": [],
        "CSP 8-13 Hz\n+ shrinkage": [],
    }
    for subject in SUBJECTS:
        hand_rule, logistic = score_c3_c4_models(subject)
        row = [
            hand_rule,
            logistic,
            score_subject_csp(subject, TRAIN_RUNS, TEST_RUN),
            score_subject_csp(subject, TRAIN_RUNS, TEST_RUN, high=30.0),
            score_subject_csp(subject, TRAIN_RUNS, TEST_RUN, alpha=0.1),
        ]
        for name, score in zip(scores, row):
            scores[name].append(score)
        print("person", subject, np.round(row, 3))
    return scores


def plot_scores(scores: dict[str, list[float]]) -> None:
    """Draw the average as a bar and each person as a dot."""
    names = list(scores)
    averages = [np.mean(values) for values in scores.values()]
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(names, averages, width=0.6, color="#a9c4dc")

    for i, values in enumerate(scores.values()):
        # small sideways shifts keep equal scores from hiding each other
        x = i + rng.uniform(-0.2, 0.2, len(values))
        ax.scatter(x, values, s=24, color="#1f3b57", alpha=0.7, zorder=3)
        ax.text(i, 1.05, f"{averages[i]:.3f}", ha="center", fontweight="bold")

    ax.axhline(0.5, color="#b5482f", linestyle="--")
    ax.text(4.4, 0.51, "Guessing\n(0.5)", color="#b5482f", va="bottom")
    ax.set_xlim(-0.5, 5.0)
    ax.text(-0.45, 1.11, "Average:", fontsize=10)
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_ylabel("Accuracy on run 12")
    ax.set_title(f"Left vs right imagined fist, {len(SUBJECTS)} people (each dot is one person)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    figures_folder = project_root / "figures"
    figures_folder.mkdir(exist_ok=True)
    fig.savefig(figures_folder / "06_model_comparison.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    all_scores = score_all_models()
    print()
    for name, values in all_scores.items():
        print(name.replace("\n", " "), round(float(np.mean(values)), 3))
    plot_scores(all_scores)