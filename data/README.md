# Dataset preparation

Obtain the datasets under their respective access agreements. Keep recordings and annotations outside the checkout. Supply the local dataset root via `--data-root`. Paths below are relative to the repository root and ignored by Git.

| Dataset | Training pool | Held-out test file |
| --- | --- | --- |
| EGTEA Gaze+ | `data/splits/egteagaze/train_gaze_official.csv` | `data/splits/egteagaze/test_gaze_official.csv` |
| Ego4D | `data/splits/ego4d/train_ego4d_gaze_stride8.csv` | `data/splits/ego4d/test_ego4d_gaze_stride8.csv` |

With the original validation IDs, [prepare the partitions](../docs/reproducibility.md) from each training pool. The utility writes `revised/train.csv`, `revised/val.csv` and `revised/sha256.json` beside the pool. It leaves the test file untouched.

EgoExo4D uses a separate take assignment file at `data/egoexo4d_splits/revised_assignments.csv`.

Verified split files are pending. Matching inventory counts alone cannot establish membership. Do not substitute random validation IDs when reproducing the paper.
