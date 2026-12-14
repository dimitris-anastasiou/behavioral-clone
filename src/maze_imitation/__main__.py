"""Evaluate a demonstration archive or run a small coordinate fixture."""

import argparse
from pathlib import Path

import numpy as np

from .experiment import fit


if __name__ == '__main__':
    # Read a numeric archive without executing pickled objects.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--method', choices=['knn', 'words', 'position', 'dense', 'cnn'], default='knn')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.data:
        with np.load(args.data, allow_pickle=False) as archive:
            observations = archive['obs']
            targets = archive['agent_pos' if args.method == 'position' else 'actions']
            groups = archive['groups']
    else:
        # Keep the installation fixture separate from real navigation results.
        print('Synthetic coordinate fixture')
        observations = np.random.default_rng(7).normal(size=(200, 4))
        targets = (observations[:, 0] < observations[:, 2]).astype(int)
        groups = np.repeat(np.arange(10), 20)

    # Fit each model on the same group partition for a given seed.
    _, metrics = fit(args.method, observations, targets, groups, args.seed, args.epochs)
    print(metrics)
