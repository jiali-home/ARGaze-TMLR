"""ARGaze split lineage and validation-only operating points."""
import csv
import hashlib
import json
from pathlib import Path

GRID = tuple(i / 500 for i in range(11))
MODEL = "DINOv3_TwoCrossHeatmapBiasEfficientARHeatmapGaze"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def clips(path):
    with open(path, newline="") as f:
        return {row[0].strip() for row in csv.reader(f)
                if row and row[0].strip() and row[0] != "clip_path" and not row[0].startswith("#")}


def units(paths):
    return {x.split("/")[0] for x in paths}


def validate_splits(cfg):
    d = cfg.DATA
    dataset = cfg.TRAIN.DATASET.lower()
    if dataset != cfg.TEST.DATASET.lower():
        raise ValueError("Train and evaluation datasets must match")
    if dataset == "egoexo4dgaze":
        path = d.SPLIT_ASSIGNMENTS_CSV
        groups = {}
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                uid = (row.get("take_uid") or row["take_name"]).strip()
                if not uid:
                    raise ValueError("Missing take UID")
                groups.setdefault(row["split"], set()).add(uid)
        expected = {"TRAIN", "VAL", "TEST_IID", "TEST_OOD_SITE", "TEST_OOD_TASK", "TEST_OOD_PARTICIPANT"}
        if set(groups) != expected or sum(map(len, groups.values())) != len(set.union(*groups.values())):
            raise ValueError("Missing, unknown or overlapping EgoExo4D splits")
        counts = {name: len(group) for name, group in groups.items()}
        if counts != dict(TRAIN=931, VAL=136, TEST_IID=264, TEST_OOD_SITE=201,
                          TEST_OOD_TASK=63, TEST_OOD_PARTICIPANT=29):
            raise ValueError(f"Take counts differ from Table 13: {counts}")
        return {"assignments": digest(path)}
    paths = {"train": d.PATH_TO_DATA_DIR, "val": d.PATH_TO_VAL_DIR, "test": d.PATH_TO_TEST_DIR}
    for key, path in paths.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {key} manifest {path}. See scripts/prepare_splits.py")
    a, b, c = (clips(p) for p in paths.values())
    if not all((a, b, c)) or units(a) & units(b) or (a | b) & c:
        raise ValueError("Empty split, overlapping train/val units or duplicate test clips")
    # EGTEA's official test contains distinct clips from shared recording directories.
    if dataset == "ego4dgaze" and units(a | b) & units(c):
        raise ValueError("Ego4D test videos overlap train or validation")
    size = (len(a), len(b), len(c), len(units(a)), len(units(b)), len(units(c)))
    expected = {"ego4dgaze": (13843,1467,5202,18,2,7), "egteagaze": (7413,886,2022,77,9,65)}
    if size != expected[dataset]:
        raise ValueError(f"Inventory differs from Table 14: {size}")
    return {k: digest(v) for k, v in paths.items()}


def training_history(cfg, epoch):
    mode = cfg.MODEL.HEATMAP_BIAS_SOURCE_MODE
    if mode in ("gt", "pred"):
        return float(mode == "pred")
    if mode != "ss":
        raise ValueError("Choose training history explicitly: gt, ss or pred")
    t = cfg.TRAIN
    if not (0 <= t.SS_PROB_START <= 1 and 0 <= t.SS_PROB_END <= 1 and t.SS_PROB_RAMP_EPOCHS > 0):
        raise ValueError("Invalid scheduled sampling settings")
    fraction = min(1., max(0., epoch / t.SS_PROB_RAMP_EPOCHS))
    return t.SS_PROB_START + fraction * (t.SS_PROB_END - t.SS_PROB_START)


def calibration_key(cfg):
    t = cfg.TEST
    if getattr(cfg.MODEL, "USE_GT_AS_PROMPT", False) or cfg.MODEL.HEATMAP_BIAS_SOURCE_MODE != "pred":
        raise ValueError("ARGaze evaluation requires predicted history without GT prompts")
    if t.SPLIT not in {"val", "test", "test_iid", "test_ood_task", "test_ood_site", "test_ood_participant"}:
        raise ValueError("Unsupported evaluation split")
    if t.SPLIT == "val" and (t.CLIP_INDEX_FILTER or cfg.DATA.SUBSAMPLE_VAL_FRACTION != 1.0
                             or cfg.DATA.SUBSET_MAX_SAMPLES > 0):
        raise ValueError("Calibration requires full validation data")
    return dict(version=1, dataset=t.DATASET, model=cfg.MODEL.MODEL_NAME,
                checkpoint=digest(t.CHECKPOINT_FILE_PATH), manifests=validate_splits(cfg),
                target_fps=cfg.DATA.TARGET_FPS, crop=cfg.DATA.TEST_CROP_SIZE,
                stride=t.TEMPORAL_SUBSAMPLE_STRIDE, offset=t.TEMPORAL_SUBSAMPLE_OFFSET,
                frames=cfg.DATA.NUM_FRAMES, sampling_rate=cfg.DATA.SAMPLING_RATE,
                endpoint=t.ONLY_LAST_FRAME, start=t.EVAL_START_INDEX,
                streaming=t.STREAMING_ENABLE, edge=t.EDGE_THRESHOLD if t.FILTER_EDGE_GAZE else 0,
                history=cfg.MODEL.HISTORY_LENGTH, grid=list(GRID), gt_threshold=0.001,
                normalization="frame_minmax_before_bilinear_resize")


def operating_points(split, path, key):
    if not path:
        raise ValueError("Supply --threshold-file to calibrate or evaluate")
    if split == "val":
        return GRID
    record = json.loads(Path(path).read_text())
    if (record.get("split") != "val" or record.get("key") != key
            or record.get("threshold") not in GRID or record.get("valid_frames", 0) <= 0):
        raise ValueError("Missing or incompatible validation calibration")
    return (float(record["threshold"]),)


def save_calibration(path, key, threshold, count):
    if threshold not in GRID or count <= 0:
        raise ValueError("Invalid validation calibration")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x") as f:
        json.dump(dict(split="val", key=key, threshold=threshold, valid_frames=count), f, indent=2)


class HeatmapF1:
    """Harmonic mean of frame-mean precision and recall across the full split."""
    def __init__(self, thresholds):
        self.thresholds = tuple(thresholds)
        self.tp_recall = [0.] * len(self.thresholds)
        self.tp_precision = [0.] * len(self.thresholds)
        self.count = 0

    def update(self, preds, targets, labels, dataset, edge=0.):
        import torch
        import torch.nn.functional as F
        y = labels.reshape(-1, labels.shape[-1])
        if dataset.lower() in ("egoexo4dgaze", "holoassistgaze"):
            valid = y[:, 2] >= .5
        else:
            valid = y[:, 2] == int(dataset.lower() == "egteagaze")
        if edge > 0:
            valid &= ((y[:, :2] >= edge) & (y[:, :2] <= 1-edge)).all(1)
        if not valid.any():
            return
        mask = targets.reshape(-1, *targets.shape[-2:])[valid] > .001
        pred = preds.detach().reshape(-1, *preds.shape[-2:])[valid]
        if pred.shape != mask.shape:
            pred = F.interpolate(pred[:, None], size=mask.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        if not torch.isfinite(pred).all():
            raise ValueError("Non-finite heatmap on a valid frame")
        self.count += len(pred)
        area = mask.sum((1, 2))
        for i, tau in enumerate(self.thresholds):
            positive = pred > tau
            hits = (positive & mask).sum((1, 2))
            self.tp_recall[i] += (hits / (area + 1e-6)).double().sum().item()
            self.tp_precision[i] += (hits / (positive.sum((1, 2)) + 1e-6)).double().sum().item()

    def result(self):
        if not self.count:
            raise ValueError("No valid frames for F1")
        scores = []
        for r, p, tau in zip(self.tp_recall, self.tp_precision, self.thresholds):
            r, p = r / self.count, p / self.count
            scores.append((2*r*p/(r+p+1e-6), r, p, tau))
        return max(scores, key=lambda x: x[0])
