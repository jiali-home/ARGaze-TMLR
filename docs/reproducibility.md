# Training and evaluation

These development recipes require [local dataset files](../data/README.md) and a compatible checkpoint for evaluation. Verification against archived runs is pending. Run from the checkout root with the package installed in editable mode. Keep private candidate manifests outside any release archive.

## Partitions

Use the original held-out source IDs, one per line. For EGTEA supply the session directory names. For Ego4D supply the video UUIDs. The official training pool is partitioned with all windows for a clip together. The tool refuses to overwrite a revised directory.

```bash
python scripts/prepare_splits.py egteagaze /path/to/confirmed_sessions.txt
python scripts/prepare_splits.py ego4d /path/to/confirmed_videos.txt
```

For EgoExo4D supply the verified full split CSV at data/egoexo4d_splits/revised_assignments.csv. The legacy 339-row file fails the inventory check. The loaders require distinct train and validation manifests or disjoint take assignments. Count checks cannot identify the original run. Record the hashes from training together with each checkpoint.

## Training

Choose --history gt for teacher forcing, pred for detached self-feedback, or ss for scheduled sampling. In ss mode the predicted-history probability increases from 0 to 0.30 by zero-based epoch 10 using TRAIN.SS_PROB_START, TRAIN.SS_PROB_END and TRAIN.SS_PROB_RAMP_EPOCHS. A draw is shared across the batch for each historical slot at each step. Validation and test receive no GT history. The ss settings are configurable defaults. Confirm the historical mode independently.

```bash
python scripts/train_argaze.py --dataset ego4d --data-root /path/to/ego4d --history ss --output-dir output/ego4d_ss
```

Training-batch adaptive F1 is diagnostic. Epoch validation pools precision and recall across valid frames for each threshold. The selected checkpoint metric is configured separately. Review configuration, loss and preprocessing against the original training logs before a full run.

## Frozen test F1

Run calibration on the validation partition after selecting a checkpoint. Use separate output directories and a new threshold file per checkpoint and protocol. For test use the same file. For EgoExo4D reuse the corresponding source validation file with --split test_ood_site, test_ood_task or test_ood_participant.

```bash
for split in val test; do
  python scripts/eval_shortclip.py --dataset ego4d --checkpoint model.pyth --data-root /path/to/ego4d --split "$split" --threshold-file output/short.json --output-dir "output/short_$split" || exit 1
  python scripts/eval_shortclip.py --dataset ego4d --checkpoint model.pyth --data-root /path/to/ego4d --endpoint-only --split "$split" --threshold-file output/end.json --output-dir "output/end_$split" || exit 1
  python scripts/eval_longseq_rollout.py --dataset ego4d --checkpoint model.pyth --data-root /path/to/ego4d --split "$split" --threshold-file output/rollout.json --output-dir "output/rollout_$split" || exit 1
done
```

Calibration uses 0 through 0.020 in increments of 0.002. Ties take the smallest threshold. Frame min-max scaling and label-grid interpolation follow the draft evaluator. GT uses >0.001. F1 is the harmonic mean of the split-wide frame means of precision and recall, stored on a 0–1 scale. Use the final aggregate for reporting. Per-frame F1 averages can differ. The 30-step wrapper requests offsets 7–29. Verify actual trace membership, sampling and heatmap normalization with the final evaluator before claiming replication. Eq. 20 cell centers and the legacy L2 endpoint grid still need reconciliation. Use a single process for calibration to avoid distributed padding.

Run CPU tests with `python -m unittest discover -s tests -v`.
