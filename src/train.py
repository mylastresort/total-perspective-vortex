import pickle
import numpy as np
from constants import EXPERIMENTS, MODELS_DIR, T_MIN, T_MAX
from utils import (
    get_experiment_data,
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
    create_cv_strategy,
)


def _get_model_path(experiment_index, subject_id):
    return MODELS_DIR / f"model_exp{experiment_index}_subj{subject_id:03d}.pkl"


def train(experiment_index, subject_id):
    try:
        # Get experiment config
        exp_name = list(EXPERIMENTS.keys())[experiment_index]
        cfg = EXPERIMENTS[exp_name]
        runs = cfg["runs"]

        # Load and preprocess data
        raw_fnames = get_experiment_data(subject_id, runs)
        concatenated_edfs = get_concatenated_raw(raw_fnames)
        standardize_raws(concatenated_edfs)
        set_montage(concatenated_edfs)
        filter_raws(concatenated_edfs)
        picks = pick_eeg_channels(concatenated_edfs)

        # Create epochs
        all_event_labels = ["T1", "T2"]
        epochs = create_epochs(concatenated_edfs, picks, all_event_labels, T_MIN, T_MAX)
        labels = get_labels(epochs)
        epochs_data = get_epochs_data(epochs, copy=False)

        # Split into train/test
        X_trainval, X_test, y_trainval, y_test = create_train_test_split(
            epochs_data, labels
        )

        # Create model and cross-validate
        clf = create_pipeline(create_csp(), create_lda())
        cv = create_cv_strategy()
        scores = evaluate_pipeline(clf, X_trainval, y_trainval, cv)

        # Fit and evaluate
        acc, cv_mean = fit_and_evaluate(
            clf, X_trainval, y_trainval, X_test, y_test, scores
        )

        # Print scores
        print(
            np.array2string(
                scores, separator=" ", formatter={"float_kind": lambda x: f"{x:.4f}"}
            )
        )
        print(f"cross_val_score: {cv_mean:.4f}")

        # Save model and test data
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = _get_model_path(experiment_index, subject_id)
        with open(model_path, "wb") as f:
            pickle.dump(
                {"model": clf, "X_test": X_test, "y_test": y_test},
                f,
            )
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Data not found for subject {subject_id}: {e}")
    except Exception as e:
        raise RuntimeError(
            f"Training failed for experiment {experiment_index}, subject {subject_id}: {e}"
        )
