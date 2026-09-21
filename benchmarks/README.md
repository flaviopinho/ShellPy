# Performance experiments

These scripts were moved from `tests` because they measure time or memory rather
than assert correctness. Run from the repository root, for example:

```bash
python -m benchmarks.cache_geometry
```

The JAX scripts may require substantial memory. Compare identical model sizes,
quadrature orders, dtypes and devices. Separate compilation time from repeated
evaluation and synchronize JAX results before reading elapsed time.

The scripts retain their historical numerical setup. Timing values are not test
thresholds and the scripts are not collected by the default pytest run.

`profile_nonlinear_pipeline.py` separates model setup, JAX compilation, hot
force/tangent evaluations and dense continuation operations. Its latest analysis
is recorded in [the nonlinear performance report](../docs/nonlinear-performance-report.md).
