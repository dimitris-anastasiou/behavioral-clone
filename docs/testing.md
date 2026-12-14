# `maze_imitation` Standalone Testing

Check the [Python API](standalone_usage.md) and [model assumptions](architecture.md). All tests run on CPU and require no external datasets or hardware.


---



## Table of Contents

- [Setup](#setup)
- [Software Tests](#software-tests)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the repository root after [installation](../README.md#installation), install the test extra in the same virtual environment. Reinstall after source changes.

```bash
source .venv/bin/activate
python -m pip install '.[test]'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```


---



## Software Tests

From the same shell, run the complete suite, select a focused case or list tests without executing them.

```bash
python -m pytest -v
python -m pytest -k groups
python -m pytest --collect-only
```

| Test file | Checks |
|---|---|
| `test_models.py` | Group isolation, preprocessing, all five estimators and invalid data |
| `test_archive.py` | Numeric NPZ ingestion and default CLI fixture |


---



## Coverage

From the same directory, start with fresh counters. The source setting in `pyproject.toml` measures the installed `maze_imitation` package including the command entry point. It excludes tests, test support, generated build files and third-party dependencies.

```bash
coverage erase
coverage run -m pytest -v
coverage report -m
coverage html
python -m webbrowser "file://$PWD/htmlcov/index.html"
```


---



> ## IMPORTANT NOTES
>
> Use map identifiers when claiming transfer to unseen layouts. Never interpret fixture scores as navigation performance.
