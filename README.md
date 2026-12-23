<div align="center">

# ARGaze: Autoregressive Transformers for Online Egocentric Gaze Estimation

**Transactions on Machine Learning Research (TMLR), 2026**

[Jia Li](https://jiali-home.github.io/), Wenjie Zhao, Yuheng Wu, Ruijia Chen, Bolin Lai, Shijian Deng, Jon E. Froehlich, Yuhang Zhao, Yapeng Tian

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://jiali-home.github.io/argaze/)
[![Paper](https://img.shields.io/badge/Paper-TMLR%202026-b31b1b)](https://openreview.net/forum?id=IEoQd2RT1m)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

[Release status](#release-status) · [Getting started](#getting-started) · [Pretrained models](checkpoints/) · [Reproduction guide](docs/reproducibility.md)

</div>

This is the official repository for **ARGaze**, a bounded-memory autoregressive transformer that estimates where a camera wearer is looking as video arrives. Previous gaze predictions guide the model toward relevant visual memories. Evidence from the current frame helps it follow a new target when the wearer looks away.

## 👀 Demo

<p align="center">
  <a href="https://jiali-home.github.io/argaze/">
    <img src="assets/argaze_demo.gif" width="95%" alt="GLC and ARGaze predictions as the wearer picks up a paper towel roll, turns a page and moves a vase.">
  </a>
</p>

Watch the page turn. The red marker shows recorded gaze and the green marker shows the prediction from GLC (left) or ARGaze (right). [Watch the full comparisons](https://jiali-home.github.io/argaze/#demo).

## 📰 News

- **December 2026** · 🎉 ARGaze was accepted by TMLR. The [project page](https://jiali-home.github.io/argaze/) and initial research code are now available.

## ✨ Highlights

- **Causal streaming.** Each prediction uses the current frame and a fixed-size history of visual embeddings and predicted gaze heatmaps.
- **Gaze-guided retrieval.** Past predictions help select relevant regions in earlier frames. A second attention step grounds the prediction in the current view.
- **Efficient inference.** ARGaze runs at 111.69 FPS with 8.95 ms mean model-only latency on one NVIDIA A30.
- **Evaluation across three benchmarks.** We study short clips, longer rollouts, temporal stability and generalization to unseen participants, sites and tasks.

## Release status

We are releasing ARGaze incrementally. The first priority is a verified EGTEA Gaze+ checkpoint and a runnable example that turns a first-person video into gaze heatmaps.

| Component | Available now | Next step |
| --- | --- | --- |
| [Model](slowfast/models/) and [configurations](configs/) | Source code | Validate checkpoint loading |
| [Pretrained models](checkpoints/) | EGTEA Gaze+ candidate hash | Verify and publish the EGTEA Gaze+ weights |
| Streaming inference | [Video examples](https://jiali-home.github.io/argaze/#demo) | Add a standalone inference command |
| [Data preparation](data/README.md) | [Loaders](slowfast/datasets/) and [split utility](scripts/prepare_splits.py) | Publish verified split manifests and preprocessing instructions |
| [Training](scripts/train_argaze.py) | Development script | Verify training recipes |
| [Evaluation](docs/reproducibility.md) | [Short clips](scripts/eval_shortclip.py), [rollouts](scripts/eval_longseq_rollout.py) and [protocol tests](tests/) | Validate against archived experiments |

**Planned releases** · v0.1 for inference and EGTEA Gaze+ weights, v0.2 for data preparation and splits, v0.3 for training and evaluation recipes, and v1.0 for full reproduction tests. Follow [GitHub Releases](https://github.com/jiali-home/ARGaze-TMLR/releases) for updates.

## Getting started

### Installation

The development environment targets Python 3.10 and CUDA 11.8.

```bash
git clone https://github.com/jiali-home/ARGaze-TMLR.git
cd ARGaze-TMLR
conda env create -f environment.yml
conda activate argaze
python -m pip install -e .
```

### Pretrained models and inference

**The first checkpoint release will cover EGTEA Gaze+ only.** The weights and standalone demo are pending. The Ego4D and EgoExo4D results below are from the paper. You can inspect the expected file layout with Python alone. This command downloads nothing.

```bash
python scripts/download_checkpoints.py --dry-run
```

See the [model card](MODEL_CARD.md) and [checkpoint guide](checkpoints/README.md) for details. The visual encoder uses [DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m), which may require separate access.

### Data, training and evaluation

1. Obtain EGTEA Gaze+, [Ego4D](https://ego4d-data.org/) or [EgoExo4D](https://ego-exo4d-data.org/) under the applicable data agreement. Follow the [data guide](data/README.md) for local paths and required manifests.
2. Choose a [dataset configuration](configs/) and training history mode, or provide a compatible checkpoint.
3. Follow the [reproduction guide](docs/reproducibility.md) to calibrate each protocol on validation data and evaluate with frozen thresholds.

Run the synthetic protocol tests on CPU with PyTorch. They require no video files or weights.

```bash
python -m unittest discover -s tests -v
```

## 🧠 Method

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="ARGaze decoder attending first to gaze-biased historical features and then to current-frame features before predicting a heatmap.">
</p>

At each step, the encoder processes one new frame. The decoder uses previous gaze heatmaps to bias cross-attention over cached visual features. It then attends to the current frame and reconstructs a gaze heatmap. ARGaze adds the new embedding and prediction to memory and discards the oldest entries when the cache is full.

## 📊 Main results

### Online gaze estimation

These are selected results from Table 2 of the paper. Each 30-step causal rollout begins with a state reset. We score steps 7–29 after seven warm-up steps, counting from zero. Bold marks the best value among the methods shown for each dataset.

| Dataset | Method | F1 ↑ | L2 ↓ | Jitter ↓ | Stability ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| EGTEA Gaze+ | GLC* | 37.67 | 0.1776 | 0.0266 | 0.0576 |
| | GLC+DINOv3 | 40.92 | 0.1667 | 0.0095 | 0.0325 |
| | **ARGaze** | **44.84** | **0.1660** | **0.0075** | **0.0255** |
| Ego4D | GLC* | 41.45 | 0.1497 | 0.0767 | 0.0857 |
| | GLC+DINOv3 | 41.08 | 0.1485 | 0.0530 | 0.0639 |
| | **ARGaze** | **45.13** | **0.1424** | **0.0431** | **0.0617** |
| EgoExo4D IID | GLC* | 60.29 | 0.0812 | 0.0208 | 0.0477 |
| | GLC+DINOv3 | 61.35 | 0.0792 | 0.0204 | 0.0433 |
| | **ARGaze** | **62.59** | **0.0775** | **0.0202** | **0.0426** |

F1 uses validation-selected thresholds. L2 uses heatmap expectation in normalized image coordinates. EgoExo4D lacks fixation labels, so its stability column reports prediction dispersion over valid frames. This proxy is not directly comparable to fixation stability on the other datasets.

### Streaming efficiency

Model-only measurements on one NVIDIA A30 with batch size 1 and caching enabled.

| Method | Input | Mean latency (ms) ↓ | FPS ↑ | Peak GPU memory (MiB) ↓ |
| --- | ---: | ---: | ---: | ---: |
| GLC* | 256 × 256 | 99.10 | 10.09 | 567.57 |
| GLC+DINOv3 | 224 × 224 | 104.10 | 9.61 | 641.16 |
| **ARGaze** | 224 × 224 | **8.95** | **111.69** | **196.30** |

ARGaze achieves an **11.63× model-only speedup** over GLC+DINOv3 at the same input resolution with the same visual backbone.

## 🎥 Gaze shifts and wearable video

On Ego4D, ARGaze reduces mean localization error more than either baseline in the first frame after a large gaze displacement. [Explore the recovery curve](https://jiali-home.github.io/argaze/#recovery).

<p align="center">
  <img src="assets/recovery.png" width="75%" alt="Mean normalized L2 on Ego4D at the shift and the next five frames for ARGaze, GLC* and a GRU baseline.">
</p>

In a separate wearable pilot, we evaluated EGTEA Gaze+ checkpoints on 4,098 labeled frames from one participant making coffee, organizing a desk and reading, without target-device fine-tuning. The [reading and organizing videos](https://jiali-home.github.io/argaze/#demo) illustrate model behavior. The exact checkpoints used for those videos are unverified.

## 📝 Citation

```bibtex
@article{li2026argaze,
  title   = {{ARGaze}: Autoregressive Transformers for Online Egocentric Gaze Estimation},
  author  = {Li, Jia and Zhao, Wenjie and Wu, Yuheng and Chen, Ruijia and
             Lai, Bolin and Deng, Shijian and Froehlich, Jon E. and
             Zhao, Yuhang and Tian, Yapeng},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=IEoQd2RT1m}
}
```

## 🙏 Acknowledgments

We thank the teams behind [SlowFast](https://github.com/facebookresearch/SlowFast), [DINOv3](https://github.com/facebookresearch/dinov3), GLC, EGTEA Gaze+, Ego4D and EgoExo4D for sharing their work. Thank you to everyone who has followed and supported ARGaze.

## License

The code is distributed under [Apache 2.0](LICENSE). Please observe the notices in individual files and the separate terms for datasets and pretrained models.

## Contact

For questions and bug reports, [open an issue](https://github.com/jiali-home/ARGaze-TMLR/issues). For contributions, see [Contributing](CONTRIBUTING.md). For collaborations, contact [Jia Li](mailto:Jia.Li@utdallas.edu).
