# OR-LIBRARY P-MEDIAN INSTANCES

This directory contains benchmark instances for the **p-median problem**, originally provided by the [OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/pmedinfo.html) maintained by **J.E. Beasley** at Brunel University.

> These instances are widely used in research on combinatorial optimization and metaheuristic algorithms.

## CONTENTS

- `pmed1` – `pmed40`: classic test instances from the OR-Library
- `pmedopt`: file containing the best-known (or optimal) objective values for each instance

All data files are downloaded directly from the OR-Library website.

## HOW TO DOWNLOAD AUTOMATICALLY

You can automatically download all instances and the `pmedopt.txt` file using the Python script provided in the `scripts` folder.

```bash
# Run from the project root
uv run python -m scripts.load_or
```

This will:

- Create the `instances/or/` directory if it does not exist

- Download all pmed1–pmed40 instances

- Download the pmedopt.txt file with best-known solutions
