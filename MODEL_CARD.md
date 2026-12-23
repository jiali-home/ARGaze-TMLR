# ARGaze model card

## Model

ARGaze is an online egocentric gaze-estimation model with a DINOv3 ViT-S/16 visual encoder and an autoregressive heatmap decoder. The decoder uses separate cross-attention blocks for history-biased retrieval and current-frame grounding.

## Intended use

The model is intended for research on causal gaze estimation in egocentric video. It is not intended for safety-critical eye tracking, biometric identification, or deployment without domain-specific validation.

## Training data

The intended benchmarks are EGTEA Gaze+, Ego4D and EgoExo4D. Checkpoint-to-split provenance is under review. This repository does not redistribute source videos, frames, or private annotations. Obtain datasets from their official sources and follow their terms of use.

## Weights and verification

The initial release targets EGTEA Gaze+ only. The [manifest](checkpoints/manifest.json) records the candidate filename and SHA-256 digest. Verification against the paper and public hosting are pending.

## Limitations

- Results depend on matching preprocessing, frame extraction, and split definitions.
- Dataset and domain shifts may affect performance.
- Checkpoint availability and a public download location remain to be configured.
