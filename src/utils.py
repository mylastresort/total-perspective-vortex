from csp import CSP
from constants import DOWNLOAD_PATH, MIN_BANDPASS, MAX_BANDPASS
from mne import Epochs, pick_types
from mne.channels import make_standard_montage
from mne.datasets import eegbci
from mne.io import BaseRaw
from mne.io import concatenate_raws, read_raw_edf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import numpy as np
import mne
import warnings

warnings.filterwarnings("ignore", message="Limited.*annotation.*outside the data range")


def get_experiment_data(
    subject: int,
    runs: list[int],
):
    raw_fnames = eegbci.load_data(subject, runs, path=DOWNLOAD_PATH, verbose=False)
    return raw_fnames


def get_concatenated_raw(raw_fnames: list[str]):
    edfs: list[BaseRaw] = [
        read_raw_edf(f, preload=True, verbose=False) for f in raw_fnames
    ]
    concatenated_edfs = concatenate_raws(edfs)

    return concatenated_edfs


def standardize_raws(concatenated_edfs):
    eegbci.standardize(concatenated_edfs)


def set_montage(concatenated_edfs):
    montage = make_standard_montage("standard_1005")
    _ = concatenated_edfs.set_montage(montage)  # type: ignore


def rename_annotations(concatenated_edfs, **kwargs):
    _ = concatenated_edfs.annotations.rename(dict(**kwargs))  # type: ignore


def plot_raws(concatenated_edfs, set_matplotlib: bool = False):
    backend = "matplotlib" if set_matplotlib else mne.viz.get_browser_backend()
    with mne.viz.use_browser_backend(backend):
        concatenated_edfs.plot(
            n_channels=10, duration=10, title="Before filtering", block=True
        )


def filter_raws(concatenated_edfs):
    _ = concatenated_edfs.filter(MIN_BANDPASS, MAX_BANDPASS, fir_design="firwin", skip_by_annotation="edge", verbose=False)  # type: ignore


def pick_eeg_channels(concatenated_edfs):
    picks = pick_types(concatenated_edfs.info, eeg=True, exclude="bads")  # type: ignore
    return picks


def create_epochs(
    concatenated_edfs,
    picks,
    events,
    tmin,
    tmax,
):
    epochs = Epochs(
        concatenated_edfs,
        event_id=events,  # for CSP, we only care about the two classes of interest
        tmin=tmin,
        tmax=tmax,
        # proj=True,
        picks=picks,
        baseline=None,
        preload=True,
        verbose=False,
    )
    return epochs


def get_labels(epochs):
    # this takes the last column of the events: event_id
    labels = epochs.events[:, -1] - 2
    return labels


def get_epochs_data(epochs, copy=False):
    return epochs.get_data(copy=copy)


def create_cv_strategy(
    n_splits: int = 10, shuffle: bool = True, random_state: int = 42
):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    return cv


def create_csp():
    csp = CSP(n_components=6)
    return csp


def create_lda():
    lda = LinearDiscriminantAnalysis()
    return lda


def create_pipeline(
    csp,
    lda,
):
    clf = Pipeline([("CSP", csp), ("LDA", lda)])
    return clf


def create_train_test_split(
    X, y, test_size: float = 0.2, random_state: int = 42, stratify: bool = True
):
    stratify_labels = y if stratify else None
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_labels
    )
    return X_trainval, X_test, y_trainval, y_test


def evaluate_pipeline(clf, X_trainval, y_trainval, cv):
    scores = cross_val_score(
        clf, X_trainval, y_trainval, cv=cv, n_jobs=-1, scoring="accuracy"
    )
    return scores


def fit_and_evaluate(clf, X_trainval, y_trainval, X_test, y_test, scores):
    clf.fit(X_trainval, y_trainval)
    acc = clf.score(X_test, y_test)
    return acc, np.mean(scores)
