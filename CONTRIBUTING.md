# Developing ARGaze

Keep changes focused. Describe the affected dataset, protocol and expected behavior in each pull request. For metric or sampling changes, add a small synthetic regression test and report any effect on existing results.

Run from the repository root with PyTorch installed.

```bash
python scripts/download_checkpoints.py --dry-run
python -m unittest discover -s tests -v
```

Keep credentials, participant data, local paths, logs and model binaries out of Git. Check licenses and redistribution terms before adding third-party files.

## Preparing a release

- Record the commit, environment, config, split hashes, checkpoint SHA-256 and validation threshold for each recipe.
- Check sample counts, masks and metrics against the archived experiment. Document discrepancies and distinguish reruns from original results.
- Test the published commands from a clean checkout and verify artifact links and hashes.
- Update the README and model card, then tag the reviewed commit and describe changes in GitHub Releases.
