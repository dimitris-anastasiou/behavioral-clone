# Architecture

Behavioral Cloning for Maze Navigation is implemented in `src/maze_imitation`. See [Standalone Usage](standalone_usage.md) and [Standalone Testing](testing.md).


---



## Table of Contents

- [Demonstrations](#demonstrations)
- [Estimators](#estimators)
- [Metrics](#metrics)
- [Important Notes](#important-notes)


---



## Demonstrations

`experiment.split` holds out one fifth of unique groups with seeded `GroupShuffleSplit`. Assign one group per map to measure transfer between maps. For one map, use episode identifiers and interpret results as within-map generalization. Repeated frames from a group never enter both partitions.


---



## Estimators

`features.VisualWords` samples eight-by-eight RGB patches with a fixed seed and learns a K-means vocabulary on training frames. The classifier scales normalized patch histograms before gradient boosting. The vocabulary is capped at 50 words. Boosting uses 500 estimators with unrestricted depth and a learning rate of 0.01. The coordinate baseline standardizes the four numerical inputs before nearest-neighbor voting.

`neural.NeuralPolicy` trains a dense or convolutional classifier using Adam and cross entropy. RGB arrays become channel-first tensors scaled by 255. The original 64 by 64 CNN uses two max-pooling stages and a dense head of widths 8192, 128, 32 and 4. Other image sizes use adaptive pooling and a 512-input head. The coordinate model retains full-batch Adam at 0.1 with a loss cutoff of 0.095 and a 1200-epoch limit. CNN training uses batches of 32 at 0.001. Both map regimes use the same CNN. The split determines the evaluation task.


---



## Metrics

Classification reports exact action accuracy and macro F1 over the four labels. Unsupported labels contribute zero F1. Linear regression reports the square root of mean squared Euclidean position error in the original coordinate units. Offline agreement cannot measure recovery after a wrong action.


---



> ## IMPORTANT NOTES
>
> Use map identifiers when claiming transfer to unseen layouts. Never interpret fixture scores as navigation performance.
