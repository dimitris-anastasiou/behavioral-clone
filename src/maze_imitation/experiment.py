"""Fit and evaluate maze policies on disjoint map or episode groups."""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import VisualWords
from .neural import NeuralPolicy


# ----------------------------------------------------------------------------------------------
# Demonstration boundaries
# ----------------------------------------------------------------------------------------------

def split(groups: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Split whole maps or trajectories before fitting preprocessing.

    Args:
        groups: One map or episode identifier per demonstration.
        seed: Reproducible group permutation.

    Returns:
        Training indices and disjoint evaluation indices.
    """
    # Keep adjacent frames from the same group together.
    if groups.ndim != 1 or len(np.unique(groups)) < 2:
        raise ValueError('At least two distinct groups are required')
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    return next(splitter.split(groups, groups=groups))


def _flatten(frames: np.ndarray) -> np.ndarray:
    """
    Convert RGB frames into rows for the position regressor.

    Args:
        frames: Channel-last images.

    Returns:
        Pixel vectors aligned with the original batch.
    """
    # Preserve the batch dimension during training and inference.
    return frames.reshape(len(frames), -1)


# ----------------------------------------------------------------------------------------------
# Model fitting and held-out evaluation
# ----------------------------------------------------------------------------------------------

def fit(
    method: str,
    observations: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
    epochs: int | None = None,
) -> tuple[object, dict[str, float]]:
    """
    Fit a position regressor or a behavioral cloning policy.

    Args:
        method: position, knn, words, dense or cnn.
        observations: Coordinate rows or unsigned byte RGB images.
        targets: Two location coordinates or one action index per row.
        groups: Map or trajectory identifiers used for holdout.
        seed: Split and model initialization seed.
        epochs: Neural training budget.

    Returns:
        Estimator exposing predict and metrics for the held-out groups.
    """
    # Validate alignment and representation before splitting.
    if len(observations) != len(targets) or len(groups) != len(targets):
        raise ValueError('Expected aligned observations, targets and groups')
    if method in ('position', 'words', 'cnn'):
        if (observations.ndim != 4 or observations.shape[-1] != 3 or observations.dtype != np.uint8
                or min(observations.shape[1:3]) < 8):
            raise ValueError('Expected uint8 RGB frames of at least 8 by 8 pixels')
    elif observations.shape != (len(groups), 4) or not np.isfinite(observations).all():
        raise ValueError('Expected four finite coordinates per example')

    # Choose evaluation groups before fitting any estimators.
    train, test = split(groups, seed)

    # Evaluate localization separately from action prediction.
    if method == 'position':
        if targets.shape != (len(groups), 2) or not np.isfinite(targets).all():
            raise ValueError('Expected two position coordinates per image')
        model = make_pipeline(FunctionTransformer(_flatten), LinearRegression())
        model.fit(observations[train], targets[train])
        errors = model.predict(observations[test]) - targets[test]
        return model, {'position_rmse': float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))}

    # Fit the vocabulary, scalers and classifier exclusively on training groups.
    if targets.ndim != 1 or targets.dtype.kind not in 'iu' or not np.isin(targets, np.arange(4)).all():
        raise ValueError('Expected one action index from 0 to 3 per observation')
    if method == 'knn':
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(50, len(train))))
    elif method == 'words':
        classifier = GradientBoostingClassifier(
            n_estimators=500, learning_rate=0.01, max_depth=None, random_state=seed,
        )
        model = make_pipeline(VisualWords(seed=seed), StandardScaler(), classifier)
    elif method in ('cnn', 'dense'):
        default_epochs = 20 if method == 'cnn' else 1200
        model = NeuralPolicy(method == 'cnn', default_epochs if epochs is None else epochs, seed)
    else:
        raise ValueError('Unknown estimator')

    # Report fixed-label macro F1 so missing classes remain visible.
    model.fit(observations[train], targets[train])

    # Score the untouched held-out observations.
    predicted = model.predict(observations[test])
    return model, {
        'accuracy': float(accuracy_score(targets[test], predicted)),
        'macro_f1': float(f1_score(targets[test], predicted, labels=[0, 1, 2, 3], average='macro', zero_division=0)),
    }
