# BENCHMARK INSTANCES

## LOCAL DIRECTORY STRUCTURE

```text
instances/
├── or/
│   ├── pmed1.txt
│   ├── …
│   ├── pmed40.txt
│   └── pmedopt.txt
└── tsplib/
    ├── a280.tsp
    ├── berlin52.tsp
    └── …
└── cnes/
    ├── ccpmp_restricted_2026H1.txt
    ├── ccpmp_standard_2026H1.txt
    └── …
```

## OR-LIBRARY P-MEDIAN INSTANCES

This directory contains benchmark instances for the **p-median problem**, originally provided by the [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/pmedinfo.html) maintained by **J.E. Beasley** at Brunel University.

> These instances are widely used in research on combinatorial optimization and metaheuristic algorithms.

### CONTENTS

- `pmed1` – `pmed40`: classic test instances from the OR-Library
- `pmedopt`: file containing the best-known (or optimal) objective values for each instance

All data files are downloaded directly from the OR-Library website.

### HOW TO DOWNLOAD AUTOMATICALLY

You can automatically download all instances and the `pmedopt.txt` file using the Python script provided in the `scripts` folder.

```bash
# Run from the project root
uv run python -m scripts.load_or
```

This will:

- Create the `instances/or/` directory if it does not exist

- Download all pmed1–pmed40 instances

- Download the pmedopt.txt file with best-known solutions

## TSPLIB95 TSP INSTANCES

The loader discovers individual `.tsp` and `.tsp.gz` files in the Heidelberg catalog. An instance is eligible when it meets all three criteria:

- `TYPE` is `TSP`;
- The file contains a `NODE_COORD_SECTION`;
- `EDGE_WEIGHT_TYPE` is `EUC_2D`, `CEIL_2D`, `ATT`, or `GEO`.

> **Obs**.: The loader skips `linhp318`.

```bash
# Run from the project root
uv run python -m scripts.load_tsplib
```

## CNES ROBOTIC TELESURGERY INSTANCES

Load the 2026H1 Restricted and Standard CCPMP instances, municipal activity and CNES candidate names from the [upstream project](https://github.com/filipemedeiross/robotic-telesurgery-location-optimization). The loader caches these files and the two official IBGE meshes in `instances/cnes/`.

```bash
uv run python -m scripts.load_cnes
```
