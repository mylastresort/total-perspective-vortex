import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin


# inherits from BaseEstimator and TransformerMixin to be compatible with sklearn pipelines
# TransformerMixin provides a default fit_transform method that calls fit and then transform
class CSP(BaseEstimator, TransformerMixin):
    """
    Common Spatial Patterns — sklearn-compatible transformer.

    Parameters
    ----------
    n_components : int
        Number of spatial filters to select from each end of the
        eigenvalue spectrum (total = 2 * n_components).
    """

    def __init__(self, n_components=4):
        # total number of filters = 2 * n_components (top and bottom of the spectrum)
        self.n_components = n_components

    def _cov(self, X_class):
        """Normalised covariance averaged over all trials in a class."""
        covs = []
        # iterate over each trial: [n_channels, n_times]
        for trial in X_class:
            # covariance: (n_channels, n_times) @ (n_times, n_channels) → (n_channels, n_channels)
            c = trial @ trial.T
            # normalize covariance - trials with different amplitude contribute equally
            covs.append(c / np.trace(c))
        # average over trials
        return np.mean(covs, axis=0)

    def fit(self, X, y):
        """
        Parameters
        ----------
        X : ndarray (n_epochs, n_channels, n_times)
        y : ndarray (n_epochs,)  — binary labels {1, 2}
        """
        classes = np.unique(y)
        # print(f"Classes found: {classes}")
        assert len(classes) == 2, "CSP requires exactly 2 classes"

        X1 = X[y == classes[0]]
        X2 = X[y == classes[1]]

        cov1 = self._cov(X1)
        cov2 = self._cov(X2)

        # regularize to guarantee positive definiteness
        reg = 1e-6
        eye = np.eye(cov1.shape[0])
        cov1 += reg * eye
        cov2 += reg * eye

        # Solve generalized eigenvalue problem: cov1 @ w = λ cov2 @ w
        # eigh returns eigenvalues in ascending order, eigenvectors as columns
        eigenvalues, eigenvectors = eigh(cov1, cov2)

        # Select top-m (highest λ) and bottom-m (lowest λ) filters
        m = self.n_components
        idx = np.argsort(eigenvalues)[::-1]  # descending
        selected = np.concatenate([idx[:m], idx[-m:]])
        self.filters_ = eigenvectors[:, selected]  # (ch, 2m)
        self.eigenvalues_ = eigenvalues[selected]
        return self

    def transform(self, X, y=None):
        """
        Parameters
        ----------
        X : ndarray (n_epochs, n_channels, n_times)

        Returns
        -------
        features : ndarray (n_epochs, 2 * n_components)
        """
        # W^T X: (2m, ch) @ (ch, T) → (2m, T) per trial
        W = self.filters_.T  # (2m, ch)
        projected = np.einsum("mc,nct->nmt", W, X)  # (n, 2m, T)

        # Log-variance over time axis
        return np.log(np.var(projected, axis=-1) + 1e-10)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
