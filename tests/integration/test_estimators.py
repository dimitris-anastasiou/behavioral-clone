"""Check fitting and prediction for each observation type."""

import numpy as np
import pytest

from maze_imitation.experiment import fit


pytestmark = pytest.mark.integration


@pytest.mark.parametrize('method', ['position', 'words', 'dense', 'cnn', 'knn'])
def test_estimators(method: str) -> None:
    """
    Fit and reuse each estimator on a batch of raw observations.

    Args:
        method: Estimator identifier.
    """
    # Supply all four classes in each map.
    random = np.random.default_rng(4)
    groups = np.repeat(np.arange(6), 8)
    targets = np.arange(48) % 4
    observations = random.normal(size=(48, 4))
    if method in ('position', 'words', 'cnn'):
        observations = random.integers(0, 256, size=(48, 12, 12, 3), dtype=np.uint8)
    if method == 'position':
        targets = random.normal(size=(48, 2))

    # Check finite metrics and deterministic prediction on raw observations.
    model, metrics = fit(method, observations, targets, groups, epochs=1)
    assert np.isfinite(list(metrics.values())).all()
    predicted = model.predict(observations[:3])
    assert predicted.shape == targets[:3].shape
    np.testing.assert_array_equal(predicted, model.predict(observations[:3]))


def test_original_frames() -> None:
    """
    Exercise the original image geometry through training and inference.
    """
    # Keep complete groups separate while covering each action class.
    frames = np.zeros((12, 64, 64, 3), dtype=np.uint8)
    model, _ = fit('cnn', frames, np.arange(12) % 4, np.repeat(np.arange(3), 4), epochs=1)
    assert model.network[7].in_features == 8192
    assert model.predict(frames).shape == (12,)
