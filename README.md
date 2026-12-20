<div align="center">

# MIND: Multi-Scale Intent Diffusion for Text-Driven Physics-Based Humanoid Control

<p align="center">
  <a href="https://arxiv.org/abs/2605.26006"><img src="https://img.shields.io/badge/arXiv-2605.26006-b31b1b.svg" alt="arXiv"></a>
  <a href="https://binlee26.github.io/MIND_page/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.8%20%7C%203.10-3776AB.svg" alt="Python">
</p>

<p align="center">
  <strong>Bin Li</strong><sup>*1</sup> &nbsp;&middot;&nbsp;
  <strong>Ruichi Zhang</strong><sup>*2</sup> &nbsp;&middot;&nbsp;
  <strong>Han Liang</strong><sup>&dagger;3</sup> &nbsp;&middot;&nbsp;
  <strong>Jingyan Zhang</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Juze Zhang</strong><sup>4</sup> &nbsp;&middot;&nbsp;
  <strong>Xin Chen</strong><sup>3</sup> &nbsp;&middot;&nbsp;
  <strong>Jingya Wang</strong><sup>&dagger;1,5</sup>
</p>

<p align="center">
  <sup>1</sup>ShanghaiTech University &nbsp;&nbsp;
  <sup>2</sup>University of Pennsylvania &nbsp;&nbsp;
  <sup>3</sup>ByteDance Seed &nbsp;&nbsp;
  <sup>4</sup>Stanford University &nbsp;&nbsp;
  <sup>5</sup>InstAdapt
  <br>
  <sub><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author</sub>
</p>

</div>

---

## Overview

Controlling physics-based humanoids from natural language requires reconciling high-level textual semantics with low-level motor actuation. **MIND** is an end-to-end diffusion framework that models **multi-scale behavioral intent** in a compact, leakage-free causal latent space to bridge language and motor control:

- **Intent Variational Autoencoder (Intent VAE, Sec. 3.2):** A causal 1D convolutional VAE (`latent_dim=32`, 4&times; temporal downsampling, `window_size=16`) that compresses 16 frames of 358-dim humanoid states into 4 causal intent tokens without future leakage.
- **Text Adapter (Sec. 3.3):** A lightweight 2-layer Transformer adapter over frozen CLIP `ViT-L/14@336px` 77-token features producing shared text conditioning tokens $c$.
- **Holistic Intent Predictor (HIP, Sec. 3.3b):** Predicts sequence-level intent $Z_{\mathrm{H}} = \mathcal{E}(S_{1:N})$ from text alone, supplying global planning features $F_{\mathrm{H}}$ to both IIP and ADiT.
- **Immediate Intent Predictor (IIP, Sec. 3.3c):** Conditions on encoded state history $Z_{\mathrm{hist},t} = \mathcal{E}(H_t)$, text tokens $c$, and holistic features $F_{\mathrm{H}}$ to resolve local phase ambiguity and anticipate short-horizon intent $Z_{\mathrm{I},t}$.
- **Action Diffusion Transformer (ADiT, Sec. 3.4):** Applies dual-path history conditioning over raw 16-frame state history $H_t$ alongside multi-scale intent guidance $(F_{\mathrm{H}}, F_{\mathrm{I},t})$ and text tokens $c$ to jointly denoise 4-step 69-DoF motor action chunks $\hat{A}_t$ with classifier-free guidance (`CFG = 3.5`).

<p align="center">
  <img src="assets/fig2_framework.png" width="92%" alt="MIND Framework Overview"/>
</p>
<p align="center">
  <em><strong>Framework overview (Fig. 2).</strong> Joint diffusion over holistic intent (HIP), immediate intent (IIP), and motor action chunks (ADiT) for closed-loop physics-based humanoid control.</em>
</p>

<p align="center">
  <img src="assets/fig3_multiscale_intent.png" width="82%" alt="Multi-Scale Intent Prediction"/>
</p>
<p align="center">
  <em><strong>Multi-scale intent prediction (Fig. 3).</strong> Frozen Intent VAE encoder supervises HIP and IIP while dual-path raw state history preserves control fidelity.</em>
</p>

---

## Paper-to-Code Module Mapping

| Paper Component | Section / Eq. | Symbol | Code Path | Class / Function |
| :--- | :---: | :---: | :--- | :--- |
| **Intent VAE** (Encoder / Decoder) | Sec. 3.2, Eq. (1) | $\mathcal{E}_\phi, \mathcal{D}_\psi$ | `intent_vae/models/intent_vae.py`<br>`intent_vae/models/causal_conv.py` | `IntentVAE`, `IntentVAECore`<br>`CausalConvEncoder`, `CausalConvDecoder` |
| **Text Adapter** (CLIP 77-token) | Sec. 3.3 | $c$ | `mind/model/text_adapter.py`<br>`mind/utils/clip_wrapper.py` | `TextAdapter`<br>`load_clip`, `encode_text_tokens` |
| **Holistic Intent Predictor (HIP)** | Sec. 3.3b, Eq. (3) | $\mathcal{M}_{\mathrm{H}}, \mathcal{P}_{\mathrm{H}}$ | `mind/model/hip.py` | `HolisticIntentPredictor`, `HIPBlock` |
| **Immediate Intent Predictor (IIP)** | Sec. 3.3c, Eq. (4)–(5) | $\mathcal{M}_{\mathrm{I}}, \mathcal{P}_{\mathrm{I}}$ | `mind/model/iip.py` | `ImmediateIntentPredictor`, `IIPBlock` |
| **Action Diffusion Transformer (ADiT)** | Sec. 3.4, Eq. (6) | $\mathcal{M}_{\mathrm{A}}$ | `mind/model/adit.py` | `ActionDiffusionTransformer`, `ADiTBlock` |
| **Unified Diffusion Backbone** | Sec. 3.3–3.4 | $(\mathcal{M}_{\mathrm{H}}, \mathcal{M}_{\mathrm{I}}, \mathcal{M}_{\mathrm{A}})$ | `mind/model/mind_transformer.py` | `MINDTransformer` |
| **Diffusion Policy (Train + CFG Infer)** | Sec. 3.3a, Eq. (2) | $\mathcal{L}_{\mathrm{MIND}}$, CFG | `mind/model/mind_policy.py` | `MINDPolicy` |
| **Closed-Loop Physics Rollout** | Sec. 4 | Isaac Gym + PHC | `phc/learning/mind_player.py`<br>`phc/run_hydra.py` | `MINDPlayerContinuous` |

---

## Repository Structure

```text
MIND/
├── assets/                          # Paper figures for README
├── configs/
│   ├── intent_vae.yaml              # Intent VAE config (32-dim, ds=4, ws=16)
│   └── train_mind.yaml              # Canonical MIND training config
├── intent_vae/                      # Section 3.2: Intent Variational Autoencoder
│   ├── models/
│   │   ├── causal_resnet.py         # CausalResConv1DBlock, CausalResNet1D
│   │   ├── causal_conv.py           # CausalConv1d, CausalConvEncoder, CausalConvDecoder
│   │   └── intent_vae.py            # IntentVAE, IntentVAECore + legacy checkpoint loader
│   ├── data/
│   │   ├── prepare_state_data.py    # Extract 358-dim states, splits, and Mean/Std
│   │   ├── state_dataset.py         # Training dataset (ws=16)
│   │   └── eval_state_dataset.py    # Validation dataset
│   └── utils/
│       ├── losses.py                # IntentVAELoss (optimal-sigma recon + KL + pos/rot)
│       └── evaluator.py             # Validation MSE evaluation & checkpointing
├── mind/                            # Sections 3.3–3.4: Multi-Scale Intent Diffusion
│   ├── checkpoint.py                # Unified checkpoint loader + legacy SDP weight mapper
│   ├── workspace.py                 # MINDWorkspace (single-GPU / DDP, EMA, TensorBoard)
│   ├── model/
│   │   ├── blocks.py                # AdaLN, Attention, FFN, PositionalEncoding, TimestepEmbedder
│   │   ├── text_adapter.py          # TextAdapter (CLIP 77-token adapter)
│   │   ├── hip.py                   # HolisticIntentPredictor (HIP, Eq. 3)
│   │   ├── iip.py                   # ImmediateIntentPredictor (IIP, Eq. 4–5)
│   │   ├── adit.py                  # ActionDiffusionTransformer (ADiT, Eq. 6)
│   │   ├── mind_transformer.py      # MINDTransformer (TextAdapter + HIP + IIP + ADiT)
│   │   └── mind_policy.py           # MINDPolicy (joint training loss + CFG sampling)
│   ├── data/
│   │   ├── create_dummy_text.py     # Generate null-prompt CLIP embeddings (dummy_text.pkl)
│   │   ├── build_lmdb.py            # Encode motions & texts into LMDB + normalizer stats
│   │   └── lmdb_dataset.py          # MINDLMDBDataset
│   └── utils/
│       ├── clip_wrapper.py          # Standard openai/CLIP 77-token & global feature extractor
│       ├── common.py                # Cosine/warmup LR scheduler factory
│       ├── data.py                  # Recursive tensor dict helper
│       ├── ema_model.py             # Exponential Moving Average
│       └── normalizer.py            # LinearNormalizer
├── phc/                             # Minimal PHC / Isaac Gym closed-loop simulation runtime
│   ├── run_hydra.py                 # Closed-loop inference entrypoint
│   ├── learning/
│   │   ├── mind_player.py           # MINDPlayerContinuous
│   │   └── rollout_utils.py         # load_mind_checkpoint wrapper
│   ├── env/                         # SMPL humanoid Isaac Gym tasks
│   ├── utils/                       # Motion library & kinematics helpers
│   └── data/
│       ├── assets/                  # SMPL MJCF & marker URDF assets
│       └── cfg/                     # Hydra inference configs (im_infer_mind, env_infer_mind, smpl_humanoid_mind)
├── poselib/                         # Skeleton & rotation utilities required by PHC
├── scripts/
│   ├── prepare_data.sh              # One-click dummy_text + Intent VAE state data (+ optional LMDB)
│   ├── train_intent_vae.sh          # One-click Intent VAE training
│   ├── build_lmdb.sh                # One-click LMDB dataset construction
│   ├── train_mind.sh                # One-click MIND training (single-GPU or multi-GPU torchrun)
│   └── infer_mind.sh                # One-click closed-loop Isaac Gym inference
├── tests/
│   └── test_legacy_checkpoint_compat.py  # Key conversion & forward/loss/sampling unit tests
├── train_intent_vae.py              # Intent VAE training entrypoint
├── train_mind.py                    # MIND training entrypoint
├── environment_train.yml            # Conda environment for training (Python 3.10)
├── requirements_train.txt           # Pip requirements for training
├── environment_infer.yml            # Conda environment for Isaac Gym inference (Python 3.8)
└── requirements_infer.txt           # Pip requirements for Isaac Gym inference
```

---

## Installation

Because **Isaac Gym Preview 4** requires Python 3.8 while training runs cleanly on Python 3.10 + PyTorch 2.x, we provide dedicated training and inference environments to avoid dependency conflicts.

### 1. Training Environment (Intent VAE + LMDB + MIND)

```bash
git clone https://github.com/BinLee26/MIND.git
cd MIND

conda env create -f environment_train.yml
conda activate mind-train
pip install -e . --no-deps
```

> Or install into an existing PyTorch (CUDA) environment via `pip install -r requirements_train.txt && pip install -e . --no-deps`.

### 2. Inference Environment (Closed-Loop Isaac Gym + PHC)

1. Download **Isaac Gym Preview 4** from the [NVIDIA Isaac Gym Portal](https://developer.nvidia.com/isaac-gym).
2. Create the inference environment and install Isaac Gym + dependencies:

```bash
conda create -n mind-infer python=3.8 -y
conda activate mind-infer

# Install PyTorch compatible with your CUDA driver (e.g. CUDA 11.8)
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# Install Isaac Gym Preview 4
cd /path/to/isaacgym/python && pip install -e .
cd /path/to/MIND

# Install inference dependencies and MIND/intent_vae packages
pip install -r requirements_infer.txt
pip install -e . --no-deps
```

---

## Data & Asset Preparation

Organize your data and checkpoints under the repository root (every path can be overridden via environment variables or Hydra CLI arguments):

```text
MIND/
├── data/
│   ├── smpl/                                # SMPL v1.1.0 pkl files (from https://smpl.is.tue.mpg.de/)
│   ├── raw/
│   │   ├── train_val_data.pkl               # PHC-tracked HumanML3D/AMASS rollout trajectories
│   │   └── test_data.pkl                    # (Optional) test split trajectories
│   ├── motions/
│   │   └── test_standing.pkl                # Initial standing/test motions for closed-loop rollout
│   ├── texts/                               # HumanML3D text annotations (<motion_id>.txt)
│   ├── dummy_text.pkl                       # Generated by scripts/prepare_data.sh
│   ├── intent_vae_data/                     # Extracted 358-dim states, splits, and Mean.npy / Std.npy
│   └── lmdb_mind/                           # Built LMDB (motion.lmdb, text.lmdb, state/, raw_state/, action/)
└── checkpoints/
    ├── intent_vae/net_last.pth              # 32-dim, ds=4, ws=16 Intent VAE checkpoint
    └── mind/checkpoint_epoch_50.ckpt        # Trained MIND policy checkpoint
```

- **SMPL Models:** Register at [SMPL](https://smpl.is.tue.mpg.de/) and place `SMPL_NEUTRAL.pkl`, `SMPL_MALE.pkl`, and `SMPL_FEMALE.pkl` under `data/smpl/`. Without them, PHC falls back to the bundled MJCF templates under `phc/data/assets/mjcf/`.
- **CLIP Weights:** Standard `openai/CLIP` automatically downloads `ViT-L/14@336px` on first use. No custom CLIP fork is needed — `mind/utils/clip_wrapper.py` extracts both the 77-token sequence features and EOS global features directly.
- **Checkpoint Compatibility:** Both `mind.checkpoint.load_mind_checkpoint` and `IntentVAE.load_checkpoint` automatically detect and losslessly remap legacy `training.sdp.*` / `Causal_HumanTAE` checkpoints with `strict=True`.

---

## Quick Start

### Step 1: Prepare Data & Null-Prompt Embedding

```bash
TRAIN_PKL=data/raw/train_val_data.pkl \
TEST_PKL=data/raw/test_data.pkl \
TEXT_DIR=data/texts \
bash scripts/prepare_data.sh
```

### Step 2: Train Intent VAE (32-dim, ds=4, ws=16)

*(Skip if using a pretrained `checkpoints/intent_vae/net_last.pth`.)*

```bash
CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 \
DATA_ROOT=data/intent_vae_data \
OUT_DIR=outputs/intent_vae \
bash scripts/train_intent_vae.sh
```

### Step 3: Build MIND LMDB Dataset

```bash
TRAIN_PKL=data/raw/train_val_data.pkl \
TEXT_DIR=data/texts \
VAE_CKPT=checkpoints/intent_vae/net_last.pth \
VAE_MEAN=data/intent_vae_data/mean_std/state/Mean.npy \
VAE_STD=data/intent_vae_data/mean_std/state/Std.npy \
OUTPUT_DIR=data/lmdb_mind \
bash scripts/build_lmdb.sh
```

### Step 4: Train MIND

Single-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0 NUM_GPUS=1 \
LMDB_DIR=data/lmdb_mind \
DUMMY_TEXT_PATH=data/dummy_text.pkl \
OUTPUT_DIR=outputs/train_mind \
bash scripts/train_mind.sh
```

Multi-GPU DDP training (8 GPUs, paper default `batch_size=448` per GPU):

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NUM_GPUS=8 \
LMDB_DIR=data/lmdb_mind \
DUMMY_TEXT_PATH=data/dummy_text.pkl \
OUTPUT_DIR=outputs/train_mind \
bash scripts/train_mind.sh
```

Resume from a checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 NUM_GPUS=8 \
bash scripts/train_mind.sh \
  training.resume=true \
  training.resume_path=outputs/train_mind/checkpoints/checkpoint_epoch_50.ckpt
```

### Step 5: Closed-Loop Physics-Based Inference (Isaac Gym)

Switch to `conda activate mind-infer` and run:

```bash
CUDA_VISIBLE_DEVICES=0 \
MIND_CKPT=checkpoints/mind/checkpoint_epoch_50.ckpt \
VAE_CKPT=checkpoints/intent_vae/net_last.pth \
VAE_MEAN=data/intent_vae_data/mean_std/state/Mean.npy \
VAE_STD=data/intent_vae_data/mean_std/state/Std.npy \
DUMMY_TEXT_PATH=data/dummy_text.pkl \
MOTION_FILE=data/motions/test_standing.pkl \
TEXT_DIR=data/texts \
NUM_ENVS=256 \
HEADLESS=True \
bash scripts/infer_mind.sh
```

- Set `HEADLESS=False` to launch the interactive Isaac Gym viewer.
- Optional fast sampling: pass `SCHEDULER_TYPE=ddim INFER_STEPS=50` (defaults to the checkpoint's DDPM 100-step scheduler with `GUIDANCE_SCALE=3.5`).

---

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@article{li2026mind,
  title={MIND: Multi-Scale Intent Diffusion for Text-Driven Physics-Based Humanoid Control},
  author={Li, Bin and Zhang, Ruichi and Liang, Han and Zhang, Jingyan and Zhang, Juze and Chen, Xin and Wang, Jingya},
  journal={arXiv preprint arXiv:2605.26006},
  year={2026}
}
```

---

## Acknowledgements

This codebase builds upon several open-source projects:
- [PHC](https://github.com/ZhengyiLuo/PHC) for the Isaac Gym SMPL humanoid simulation environment and tracking infrastructure.
- [PDP](https://github.com/tairanhe/PDP) / Diffusion Policy for the diffusion training workspace and normalizer design.
- [MotionStreamer](https://github.com/zju3dv/MotionStreamer) for the causal 1D temporal autoencoder backbone.
- [OpenAI CLIP](https://github.com/openai/CLIP) for frozen text representations.
