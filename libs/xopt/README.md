# XOPT

C++20 p-median solver with pybind11 bindings, imported in Python as `xopt`. All C++ sources are in `src/`; the Python package build files are alongside this README. The repository's root Makefile builds the standalone executable.

## BUILD AND INSTALL THE PYTHON LIBRARY

Requirements: `uv`, Python 3.13 or newer, a C++20 compiler (such as GCC), and Python development headers for the selected interpreter. Run the following commands from the repository root.

1. Prepare the existing research environment without changing its lockfile:

   ```bash
   uv sync --locked
   ```

2. Compile and install the local library into that environment:

   ```bash
   uv pip install --python .venv/bin/python --no-deps --editable ./libs/xopt
   ```

   Setuptools and pybind11 are obtained in an isolated build environment. The extension compiles the solver sources in C++20, excluding `src/main.cpp`. `--no-deps` leaves the research dependencies untouched; this command does not change the root `pyproject.toml` or `uv.lock`.

3. Verify the import and inspect the loaded binary:

   ```bash
   uv run --no-sync python -c "import xopt; print(xopt.__file__)"
   ```

The editable install keeps the package associated with this checkout, but C++ changes require recompilation:

```bash
uv pip install --python .venv/bin/python --no-deps --reinstall-package xopt --editable ./libs/xopt
```

`xopt` is installed locally rather than declared as a root dependency. A regular `uv sync` removes packages outside the locked environment, including `xopt`; repeat the installation step afterwards.

## PYTHON USAGE

With an OR-Library instance available (see [the instance download instructions](../../instances/README.md)):

```python
import xopt

instance = xopt.Instance("instances/or/pmed1.txt")
initial = xopt.kmedoids(instance, max_iter=5, restarts=5)[0]
result = xopt.tspmed(instance, initial.medoids)

print(result.best.cost)
print(result.best.facilities)

solutions = result.long_term.get_all_solutions(instance)
```

To share solution memory across calls, create `xopt.SolutionTrie(instance.get_n(), instance.get_p())` and pass it as `long_term=memory` to `xopt.tspmed`.

## STANDALONE C++ CLI

From the repository root:

```bash
make

./tspmed instances/or/pmed1.txt 1
```

`make` compiles the C++ sources and links `./tspmed`, without the Python binding. The executable takes an existing instance path and an optional restart count.
