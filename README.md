# Behavioral Cloning for Maze Navigation

`maze_imitation` fits navigation policies to expert demonstrations. It treats position estimation and action selection as distinct supervised tasks.

- **Coordinates** support nearest-neighbor and dense neural action policies.
- **RGB frames** support visual-word classification, a shared convolutional policy and linear position regression.
- **Evaluation** holds out complete maps or episodes before learning any preprocessing.

The original expert trajectories and maze environment are external. The bundled synthetic example checks the pipeline and cannot establish navigation success.

| Document | Contents |
|---|---|
| [Architecture](docs/architecture.md) | Model assumptions, equations and algorithm |
| [Standalone Usage](docs/standalone_usage.md) | Installation, API and input conventions |
| [Standalone Testing](docs/testing.md) | Software tests and coverage |


---



## Table of Contents

- [Demonstrations](#demonstrations)
- [Installation & Setup](#installation--setup)
  - [Dependencies](#dependencies)
  - [Installation](#installation)
- [Usage](#usage)
- [Important Notes](#important-notes)


---



## Demonstrations

| Classical ML | DNN | CNN | CNN + Multiple Maps |
|---|---|---|---|
| [![Classical ML](https://img.youtube.com/vi/Qi38LrMN7qs/0.jpg)](https://www.youtube.com/shorts/Qi38LrMN7qs) | [![DNN](https://img.youtube.com/vi/L8zW2Mudvso/0.jpg)](https://www.youtube.com/shorts/L8zW2Mudvso) | [![CNN](https://img.youtube.com/vi/ls1H8Qys06A/0.jpg)](https://www.youtube.com/shorts/ls1H8Qys06A) | [![CNN + Multiple Maps](https://img.youtube.com/vi/7HpZpNuYIjc/0.jpg)](https://www.youtube.com/shorts/7HpZpNuYIjc) |

These videos show examples of maze navigation using classical machine learning, dense neural networks and convolutional neural networks.


---



## Installation & Setup


### Dependencies

Use Python 3.10 or newer, Git and a shell with `venv` support. CI runs on Python 3.12.


### Installation

In Bash on Linux, clone the repository and install it into a fresh environment.

```bash
git clone https://github.com/dimitris-anastasiou/behavioral-clone.git
cd behavioral-clone
# To review an open dev branch, uncomment the next line before building.
# git switch --track origin/dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```


---



## Usage

From the repository root with the environment active, run the CPU example.

```bash
python -m maze_imitation
```

See [Standalone Usage](docs/standalone_usage.md) to use the package in your own software and [Architecture](docs/architecture.md) for the assumptions behind the output. [MIT license](LICENSE).


---



> ## IMPORTANT NOTES
>
> Use map identifiers when claiming transfer to unseen layouts. Never interpret fixture scores as navigation performance.
