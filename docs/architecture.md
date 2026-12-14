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

`features.VisualWords` samples eight-by-eight RGB patches with a fixed seed and learns a K-means vocabulary on training frames. The classifier scales normalized patch histograms before gradient boosting. The coordinate baseline standardizes the four numerical inputs before nearest-neighbor voting.

`neural.NeuralPolicy` trains a dense or convolutional classifier using Adam and cross entropy. RGB arrays become channel-first tensors scaled by 255. Adaptive pooling allows different frame sizes. Both map regimes use the same CNN. The split determines the evaluation task.


---



## Metrics

Classification reports exact action accuracy and macro F1 over the four labels. Unsupported labels contribute zero F1. Linear regression reports the square root of mean squared Euclidean position error in the original coordinate units. Offline agreement cannot measure recovery after a wrong action.


---



> ## IMPORTANT NOTES
>
> Use map identifiers when claiming transfer to unseen layouts. Never interpret fixture scores as navigation performance.
