# Standalone Usage

Use `maze_imitation` as an installed Python package. See [Architecture](architecture.md), [Standalone Testing](testing.md) and the [README](../README.md).


---



## Table of Contents

- [Installation](#installation)
- [Python API](#python-api)
- [Demonstration archive](#demonstration-archive)
- [Important Notes](#important-notes)


---



## Installation

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12. From the repository root in a fresh Bash shell, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```


---



## Python API

In the same shell, run the example below.

```bash
python - <<'PY'
import numpy as np
from maze_imitation.experiment import fit

coordinates = np.random.default_rng(4).normal(size=(80, 4))
actions = np.arange(80) % 4
groups = np.repeat(np.arange(10), 8)
policy, metrics = fit('dense', coordinates, actions, groups, epochs=1)
print(metrics, policy.predict(coordinates[:2]))
PY
```

The example returns classification metrics and two action indices for synthetic rows. `fit` returns an estimator with batch `predict` and a metrics dictionary. Choose `knn` or `dense` for coordinates, `words` or `cnn` for RGB actions, and `position` for RGB localization.


---



## Demonstration archive

From the same shell, create a minimal numeric NPZ fixture and run a CNN pass.

```bash
python - <<'PY'
import numpy as np

frames = np.random.default_rng(7).integers(0, 256, (40, 16, 16, 3), dtype=np.uint8)
np.savez('fixture.npz', obs=frames, actions=np.arange(40) % 4, groups=np.arange(40) // 4)
PY
python -m maze_imitation --method cnn --epochs 1 --data fixture.npz --seed 42
```

| Key | Shape and convention |
|---|---|
| `obs` | Finite rows `[agent_x, agent_y, goal_x, goal_y]` or `uint8` RGB array `(N,H,W,3)` with both dimensions at least eight |
| `actions` | Integer vector of length N, labels 0 through 3 using the same mapping throughout |
| `agent_pos` | Finite `(N,2)` regression targets in a consistent coordinate frame, replacing `actions` for `position` |
| `groups` | One identifier per row with at least two groups |

Convert any old nested `info` records to a numeric `agent_pos` array before export. For visual words include at least two training classes. The module without arguments runs a coordinate fixture. Real evaluation requires your own aligned demonstrations.


---



> ## IMPORTANT NOTES
> The CNN defaults to the multi-map budget of 20 epochs. Use `--epochs 35` for the original single-map schedule and distinct trajectory groups for held-out evaluation. The dense policy defaults to at most 1200 epochs.
>
> Use map identifiers when claiming transfer to unseen layouts. Never interpret fixture scores as navigation performance.
