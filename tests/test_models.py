"""Test all observation modalities on grouped, generated examples."""

import numpy as np
import pytest

from maze_imitation.experiment import fit, split


# ----------------------------------------------------------------------------------------------
# Evaluation partition
# ----------------------------------------------------------------------------------------------

def test_groups() -> None:
    """
    Keep complete maps out of training for deterministic evaluation.
    """
    # Verify a disjoint and exhaustive split even with repeated identifiers.
    groups = np.repeat(np.arange(10), 5)
    train, test = split(groups, 5)
    assert not set(groups[train]) & set(groups[test])
    assert sorted([*train, *test]) == list(range(50))
    np.testing.assert_array_equal(test, split(groups, 5)[1])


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


def test_invalid_inputs() -> None:
    """
    Reject malformed observations, labels and split identifiers.
    """
    # Vary one part of each contract before model fitting.
    observations = np.zeros((4, 4))
    labels = np.arange(4)

    # Cover the image shape check and unknown method handling.
    for method in ('cnn', 'unknown'):
        with pytest.raises(ValueError):
            fit(method, observations, labels, labels)
    with pytest.raises(ValueError):
        split(np.zeros(4), 1)
    with pytest.raises(ValueError):
        fit('dense', observations, labels, labels, epochs=0)
    with pytest.raises(ValueError):
        fit('knn', observations, labels + 1, labels)
    with pytest.raises(ValueError):
        fit('knn', observations[:, :2], labels, labels)
    with pytest.raises(ValueError):
        fit('knn', observations, labels[:2], labels)
    with pytest.raises(ValueError):
        fit('position', np.zeros((4, 8, 8, 3), dtype=np.uint8), labels, labels)
