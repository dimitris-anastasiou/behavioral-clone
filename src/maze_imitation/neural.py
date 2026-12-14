"""Shared CPU training for dense coordinate and convolutional RGB policies."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ----------------------------------------------------------------------------------------------
# Policy architectures
# ----------------------------------------------------------------------------------------------

def _network(rgb: bool, full_frame: bool) -> nn.Sequential:
    """
    Build a four-action classifier.

    Args:
        rgb: Select image features instead of position and goal coordinates.
        full_frame: Use the original head for 64 by 64 frames.

    Returns:
        Network producing unnormalized logits.
    """
    # Pool spatial features to a fixed size for variable frame resolutions.
    if rgb:
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2) if full_frame else nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(8192 if full_frame else 512, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 4),
        )

    # Concatenate agent and goal coordinates in the input layer.
    return nn.Sequential(nn.Linear(4, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4))


class NeuralPolicy:
    """Fit one shared architecture per observation modality."""


    def __init__(self, rgb: bool, epochs: int, seed: int) -> None:
        """
        Configure a supervised imitation run.

        Args:
            rgb: Select the image encoder.
            epochs: Complete passes over all training batches.
            seed: Initial weights and sampling order.
        """
        # Validate the training budget before creating a network.
        if epochs < 1:
            raise ValueError('Expected at least one epoch')
        self.rgb = rgb
        self.epochs = epochs
        self.seed = seed


    def _inputs(self, observations: np.ndarray) -> torch.Tensor:
        """
        Convert one batch to the network input convention.

        Args:
            observations: Coordinates or channel-last byte images.

        Returns:
            Float coordinates or normalized channel-first images.
        """
        # Reuse identical preprocessing for fitting and prediction.
        values = torch.as_tensor(observations, dtype=torch.float32)
        return values.permute(0, 3, 1, 2) / 255 if self.rgb else values


    def fit(self, observations: np.ndarray, actions: np.ndarray) -> 'NeuralPolicy':
        """
        Train on action indices using minibatch cross entropy.

        Args:
            observations: Training batch in the selected modality.
            actions: Aligned class indices from zero through three.

        Returns:
            Trained policy in evaluation mode.
        """
        # Isolate initialization from the caller's CPU random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.network = _network(self.rgb, observations.shape[1:3] == (64, 64))

        # Keep the action labels aligned during seeded shuffling.
        data = TensorDataset(self._inputs(observations), torch.as_tensor(actions, dtype=torch.long))
        batch_size = 32 if self.rgb else len(data)
        generator = torch.Generator().manual_seed(self.seed)
        batches = DataLoader(data, batch_size=batch_size, shuffle=self.rgb, generator=generator)

        # Update on every minibatch including a short last batch.
        optimizer = torch.optim.Adam(self.network.parameters(), lr=0.001 if self.rgb else 0.1)

        # Train for complete passes over the demonstrations.
        for _ in range(self.epochs):
            # Compute one supervised gradient update per minibatch.
            for inputs, labels in batches:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(self.network(inputs), labels)
                loss.backward()
                optimizer.step()

            # Stop the full-batch coordinate run at the original loss threshold.
            if not self.rgb and loss.item() < 0.095:
                break

        # Return a prediction-ready policy.
        self.network.eval()
        return self


    @torch.inference_mode()
    def predict(self, observations: np.ndarray) -> np.ndarray:
        """
        Select one action per observation.

        Args:
            observations: Batch matching the training representation.

        Returns:
            Integer action indices in input order.
        """
        # Select logits without constructing a gradient graph.
        return self.network(self._inputs(observations)).argmax(dim=1).numpy()
