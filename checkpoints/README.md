# EGTEA Gaze+ checkpoint

The first release will include only the EGTEA Gaze+ checkpoint. The [manifest](manifest.json) records a candidate file and SHA-256 digest. We are still verifying its correspondence to the paper. A public download is pending.

From the repository root, preview the destination without downloading weights.

```bash
python scripts/download_checkpoints.py --dry-run
```

The expected path is `checkpoints/egteagaze/best_rollout.pyth`. The downloader does not automatically verify the digest. Once the file is available, compare the following output with the manifest before loading it.

```bash
shasum -a 256 checkpoints/egteagaze/best_rollout.pyth
```

See the [model card](../MODEL_CARD.md) for intended use and limitations.
