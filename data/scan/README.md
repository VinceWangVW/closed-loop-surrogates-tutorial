# Four-tier tutorial scan

`rows.json` has one row for every pair of `sigma` in `[0, 0.0025, 0.0158, 0.04]` and base seed in `[2027, 2028, 2029, 2030]`. The four tiers match LOG0, LOG2, LOG3 and LOG4. Each case regenerates a fresh training and validation log, fits 500 epochs with the frozen recipe and designs the natural DPC with the full 1,000-update schedule. The design and truth banks are the same as the walkthrough’s. Each case records one-step error, projected response agreement, true cost, the 400-step guard, and the deployment verdict for that same natural gain. If a fit fails, its status is recorded separately and the cost field records the retained incumbent’s price.

`manifest.json` identifies the recipe, source and output SHA256s and the original timing receipts. The notebook verifies the source and table fingerprints at load. It reruns the walkthrough in either mode. Setting `RECOMPUTE = True` in Section 4 additionally recomputes this scan and reuses the walkthrough’s weak-log fit.

To reproduce the cache from the repository root with the locked environment active:

```sh
mkdir -p build/scan
export PYTHONPATH=src OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m cls_tutorial.scan --output build/scan/whole.json
python tools/merge_scan.py build/scan/whole.json --output build/scan/cache
```

For separate batches, use one `--sigma` per invocation and pass all four receipt paths to the merge script. Elapsed time and its dependent receipt checksums change on replay. Compare the scientific fields separately from timing and use numerical tolerance when comparing hardware backends.
