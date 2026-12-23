# ARGaze

**Autoregressive Transformers for Online Egocentric Gaze Estimation**  
*Transactions on Machine Learning Research (TMLR)*

Jia Li, Wenjie Zhao, Yuheng Wu, Ruijia Chen, Bolin Lai, Shijian Deng, Jon E. Froehlich, Yuhang Zhao, and Yapeng Tian

[Project page](https://jiali-home.github.io/argaze/) · [OpenReview](https://openreview.net/forum?id=IEoQd2RT1m) · [Model card](MODEL_CARD.md) · [Evaluation guide](docs/reproducibility.md)

ARGaze predicts where the camera wearer is looking as video arrives. At each step, the model uses past gaze predictions to retrieve relevant visual features and the current RGB frame to locate the gaze target. Its output is a spatial heatmap. Inference requires no future frames.

## Release status

This repository is under active development. The current branch contains research code. Validation against the paper's experiments is ongoing.

| Component | Status |
| --- | --- |
| [Model implementation](slowfast/models/) and [dataset configurations](configs/) | Available for development |
| [Training and evaluation scripts](scripts/) | Available with [synthetic protocol tests](tests/) |
| [Dataset preparation](data/README.md) | Split utility available, verified manifests pending |
| [Pretrained checkpoints](checkpoints/) | Candidate file hashes recorded, release pending |
| Standalone inference demo | Planned |

We plan to release inference examples first, followed by checkpoints and evaluation recipes. A tagged reproduction release will identify the code, splits, weights and settings used for each verified result.

## Getting started

From the repository root, inspect the checkpoint layout with Python alone. This command downloads nothing.

```bash
python scripts/download_checkpoints.py --dry-run
```

For development, the provided Conda environment targets Python 3.10 and CUDA 11.8.

```bash
conda env create -f environment.yml
conda activate argaze
python -m pip install -e .
python -m unittest discover -s tests -v
```

The protocol tests run on CPU with PyTorch and synthetic inputs. Training and evaluation also require local datasets, split files and access to the [DINOv3 ViT-S/16 encoder](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m).

## Working with ARGaze

1. Follow the [data guide](data/README.md) for EGTEA Gaze+, Ego4D or EgoExo4D.
2. Choose a [configuration](configs/) and a training history mode, or supply a compatible checkpoint.
3. Follow the [evaluation guide](docs/reproducibility.md) to calibrate on validation data and evaluate short clips, endpoints or causal rollouts with frozen thresholds.

For changes to the code or evaluation protocol, see [Contributing](CONTRIBUTING.md).

## Acknowledgments and license

ARGaze builds on [SlowFast](https://github.com/facebookresearch/SlowFast) and [DINOv3](https://github.com/facebookresearch/dinov3). See the [Apache 2.0 license](LICENSE) and the notices in individual files. Datasets and pretrained models are subject to their respective terms.
