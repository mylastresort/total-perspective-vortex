from utils import (
    get_concatenated_raw,
    standardize_raws,
    set_montage,
    filter_raws,
    pick_eeg_channels,
    create_epochs,
    get_labels,
    get_epochs_data,
    create_train_test_split,
    create_pipeline,
    evaluate_pipeline,
    fit_and_evaluate,
    create_csp,
    create_lda,
    get_experiment_data,
    create_cv_strategy,
)
import numpy as np
from constants import EXPERIMENTS, MAX_SUBJECTS, T_MIN, T_MAX


def evaluate_experiments():
    experiment_means = []
    all_subject_scores = []

    for idx, (exp_name, cfg) in enumerate(EXPERIMENTS.items()):
        runs = cfg["runs"]
        subject_scores = []

        for subject in range(1, MAX_SUBJECTS + 1):
            raw_fnames = get_experiment_data(subject, runs)
            concatenated_edfs = get_concatenated_raw(raw_fnames)
            standardize_raws(concatenated_edfs)
            set_montage(concatenated_edfs)
            filter_raws(concatenated_edfs)
            picks = pick_eeg_channels(concatenated_edfs)
            all_event_labels = ["T1", "T2"]
            epochs = create_epochs(
                concatenated_edfs, picks, all_event_labels, T_MIN, T_MAX
            )
            labels = get_labels(epochs)
            epochs_data = get_epochs_data(epochs, copy=False)
            X_trainval, X_test, y_trainval, y_test = create_train_test_split(
                epochs_data, labels
            )
            clf = create_pipeline(create_csp(), create_lda())
            cv = create_cv_strategy()
            scores = evaluate_pipeline(clf, X_trainval, y_trainval, cv)

            acc, clf_acc = fit_and_evaluate(
                clf, X_trainval, y_trainval, X_test, y_test, scores
            )

            # Per-subject line: experiment <i>: subject <NNN>: accuracy = <x.x>
            print(f"experiment {idx}: subject {subject:03d}: accuracy = {acc:.1f}")
            subject_scores.append(acc)

        exp_mean = np.mean(subject_scores)
        all_subject_scores.append(subject_scores)
        experiment_means.append(exp_mean)

    # Summary block matching requested stdout
    print("Mean accuracy of the six different experiments for all 109 subjects:")
    for idx, exp_mean in enumerate(experiment_means):
        print(f"experiment {idx}: accuracy = {exp_mean:.4f}")

    overall_mean = np.mean(experiment_means) if experiment_means else float("nan")
    print(f"Mean accuracy of 6 experiments: {overall_mean:.4f}")
