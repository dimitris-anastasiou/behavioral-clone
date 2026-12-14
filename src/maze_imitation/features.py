"""Image features for position regression and classical action classification."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.feature_extraction.image import extract_patches_2d


# ----------------------------------------------------------------------------------------------
# RGB representation
# ----------------------------------------------------------------------------------------------

class VisualWords(TransformerMixin, BaseEstimator):
    """Encode each RGB image as a normalized histogram of training-set patch clusters."""


    def __init__(self, words: int = 50, seed: int = 42) -> None:
        """
        Configure the patch vocabulary.

        Args:
            words: Requested vocabulary size.
            seed: Seed for patch sampling and cluster initialization.
        """
        # Preserve sklearn constructor arguments for cloning.
        self.words = words
        self.seed = seed


    def _patches(self, image: np.ndarray) -> np.ndarray:
        """
        Sample reproducible patches in row-major channel order.

        Args:
            image: One channel-last RGB frame.

        Returns:
            One flattened eight-by-eight patch per row.
        """
        # Keep feature extraction deterministic at inference.
        patches = extract_patches_2d(image, (8, 8), max_patches=100, random_state=self.seed)
        return patches.reshape(len(patches), -1)


    def fit(self, frames: np.ndarray, labels: np.ndarray | None = None) -> 'VisualWords':
        """
        Learn a vocabulary from training images only.

        Args:
            frames: Batch of channel-last RGB frames.
            labels: Ignored action labels supplied by a pipeline.

        Returns:
            Fitted transformer.
        """
        # Limit the number of clusters for small demonstrations.
        patches = np.vstack([self._patches(image) for image in frames])
        self.vocabulary_ = KMeans(min(len(patches), self.words), random_state=self.seed, n_init=3).fit(patches)
        return self


    def transform(self, frames: np.ndarray) -> np.ndarray:
        """
        Project new frames into the fitted vocabulary.

        Args:
            frames: RGB images in training channel order.

        Returns:
            One normalized histogram per image.
        """
        # Count patch assignments using the same vocabulary for every image.
        histograms = []

        # Assign the sampled patches and normalize each image independently.
        for image in frames:
            indices = self.vocabulary_.predict(self._patches(image))
            histograms.append(np.bincount(indices, minlength=self.vocabulary_.n_clusters) / len(indices))
        return np.asarray(histograms)
