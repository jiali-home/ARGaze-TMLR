# ARGaze checkpoints

The candidate checkpoints and their SHA-256 digests are listed in `manifest.json`. Each file is approximately 376 MB. The weights are not hosted in this repository, so downloading is not available yet.

When an approved public Hugging Face repository is ready, set `hf_repo` in the manifest or run:

```bash
python scripts/download_checkpoints.py --repo ORGANIZATION/ARGaze-checkpoints --output checkpoints
```

The downloader does not verify digests automatically. Compare each file with its manifest entry using `shasum -a 256 PATH`. A matching hash identifies the file. Its correspondence to the paper still requires verification.
