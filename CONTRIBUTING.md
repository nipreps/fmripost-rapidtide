# Contributing to *fMRIPost-Rapidtide*

*fMRIPost-Rapidtide* is a project of the
[*NiPreps* Community, which specifies the contributing guidelines](https://www.nipreps.org/community/).

## Lockfile updates

Development environments are locked in `pixi.lock`.
When a pull request changes `pyproject.toml` without updating `pixi.lock`,
a bot pushes the updated lockfile to the pull request branch.
That commit does not trigger CI on branches in this repository,
so push another commit or close and reopen the pull request to run the tests.

## Integration tests

The integration test (`tests/test_cli.py`) runs fMRIPost-Rapidtide end to end
on one run of ds006131, with fMRIPrep derivatives from ds006185.
It is skipped unless `FMRIPOST_RAPIDTIDE_DS006131` and `FMRIPOST_RAPIDTIDE_DS006185`
point to local copies of the two datasets (see the test for what they must contain).

```bash
pixi run -e dev test-integration
```
