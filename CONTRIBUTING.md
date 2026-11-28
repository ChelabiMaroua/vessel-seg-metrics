# Contributing

Thanks for your interest in improving **vessel-seg-metrics**!

1. Fork the repository and create a branch.
2. Install the package in editable mode: `pip install -e .[dev]`
3. Add or update tests in `tests/` and run `pytest -q`.
4. Open a pull request describing the metric or fix.

New metrics should work on 2D and 3D masks, accept a voxel `spacing` when distances are involved, and handle empty masks explicitly.
