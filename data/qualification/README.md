# Solver-only recipe selection

The recipe was selected on solver data before any feedback log was fitted. The [protocol](protocol.md) defines the [candidate ladder](ladder.json), the [CPU timing screen](synthetic_profile.json) and the [solver trials](qualification.json). The [freeze receipt](recipe_freeze.json) records the selected recipe, seeds and source digests.

Training timing uses three-epoch prefixes and rollout timing uses 32-update prefixes on fixed synthetic inputs. Qualifying trials run all 500 epochs and the full DPC schedule on independent solver queries. [Screened qualification](screen_qualification.json) and [borderline-width confirmation](borderline64.json) record the two checks used in selection.

With the locked environment active, run these commands from the repository root to reproduce the measurements in a separate output directory.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python data/qualification/bench_native.py --output build/qualification/timing.json
python data/qualification/qualify.py --profile build/qualification/timing.json --output build/qualification/screen.json
python data/qualification/borderline64.py --profile build/qualification/timing.json --output build/qualification/borderline64.json
```

The screening and confirmation scripts also accept the archived timing profile when `--profile` is omitted. Every script defaults to the archived ladder and accepts a different path through `--ladder`. Timing screens depend on hardware.

The freeze receipt records the original inputs. [Published file digests](portable_files.json) identify the scripts with portable input and output paths and the public protocol text. The archived scientific results and the frozen experiment sources retain their original digests.
