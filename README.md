# METAHEURISTIC CO-OCURRENCE GRAPHS

Structural analysis of metaheuristic solution memories through co-occurrence graphs, with applications to p-median interpretability and reoptimization.

## PROJECT LAYOUT

- `scripts/`: instance downloads;
- `instances/`: benchmark data;
- `libs/xopt/`: C++ solver and python bindings, with package build files;
- `src/`: reusable functions;
- `notebooks/`: research notebooks;
- `Makefile`: builds the standalone `tspmed` executable from the project root.

The root `pyproject.toml` and `uv.lock` define the research environment. The library is built and installed separately, without adding a workspace or changing the root dependency declarations.
