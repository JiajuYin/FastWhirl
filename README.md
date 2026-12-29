# FastWhirl

**FastWhirl: Accelerating and Stabilizing Policy Learning for In-Hand Manipulation**

[Project page](https://fastwhirl.github.io/) | [Paper](https://arxiv.org/pdf/2612.39492)

[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-v3.0.0-76B900)](https://github.com/isaac-sim/IsaacLab)
[![Newton](https://img.shields.io/badge/Physics-Newton%201.6.1%20MJWarp-0071C5)](https://github.com/newton-physics/newton)
[![RevoSysID](https://img.shields.io/badge/SysID-RevoSysID-181717?logo=github)](https://github.com/BrainCoTech/RevoSysID)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

Official training and evaluation code for **FastWhirl**, a single-GPU differentiable world-model framework for dexterous in-hand object reorientation on the BrainCo Revo3 hand in Isaac Lab v3.0.0 + Newton 1.6.1 MJWarp.

## News

- **2026-12-29** — We released the [pretrained policy](evaluate/pretrained/fastwhirl.pt) and [evaluation code](evaluate/README.md) for 15 test objects.
- **2026-12-26** — We released the [FastWhirl training code](scripts/train.py) with [RevoSysID](https://github.com/BrainCoTech/RevoSysID) for system identification.

## Highlights

- **Contact-Aware Differentiable World Models**: Recomputes 300-D analytic local hand–object contact geometry (signed gaps, outward normals, contact points, and relative velocities across 30 hand landmarks) inside every imagined rollout step.
- **Contact-Gradient Conditioning**: Stabilizes multi-object backpropagation through contact via per-step state-gradient clipping, asymmetric STE-tanh bounds, and adaptive gradient autoclipping.
- **Twin-MinG Pessimistic Rollouts**: Trains two independent world models. The policy update uses a smooth minimum of the two predicted returns.
- **Closed-Loop Actuator System Identification**: Includes **[RevoSysID](https://github.com/BrainCoTech/RevoSysID)** as a submodule (`RevoSysID/`) for 21-DoF BrainCo Revo3 actuator identification, SI-unit joint dynamics, and posterior domain-randomization ranges.
- **Single-GPU Training**: Trains a directly deployable `10 × 124` observation-history policy end-to-end on a single **NVIDIA RTX 5090 (32 GB)** using `bf16` mixed precision, CUDA Graphs, and `torch.compile`.

## Requirements

- **GPU**: Single NVIDIA RTX 5090 (32 GB VRAM) or equivalent
- **Runtime**: Python `3.12` (`uv`), Isaac Sim `6.2.0.0`, Isaac Lab `v3.0.0` (`isaaclab==28.0.0`), Newton `1.6.1`, Warp `1.17.0`

## Installation

```bash
git clone --recursive https://github.com/JiajuYin/FastWhirl.git
cd FastWhirl

# Clone official Isaac Lab v3.0.0 alongside FastWhirl (or set ISAACLAB_PATH)
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-v3.0.0
```

Prepare `.venv-newton` following the official Isaac Lab v3.0.0 Newton setup guide, then install `fastwhirl`:

```bash
export ISAACLAB_PATH="$(pwd)/../IsaacLab-v3.0.0"
export FASTWHIRL_PYTHON="$(pwd)/.venv-newton/bin/python"

uv pip install --python "$FASTWHIRL_PYTHON" --no-build-isolation --no-deps -e .
```

[Revo3](assets/hand/revo3) includes the compact training USD in `usd/` and the original
robot descriptions and meshes in `source/`. To convert the right-hand URDF to a
separate USD under `generated/`, run

```bash
bash scripts/run_fastwhirl.sh scripts/preprocessing/prepare_revo3_newton.py
```

## Quick Start

### Evaluate the pretrained policy

After installation, run the 15-object benchmark without training a policy.

```bash
bash scripts/run_fastwhirl.sh evaluate/evaluate.py
```

The command writes aggregate and per-object results to `runs/evaluate/results.json`.
See the [evaluation guide](evaluate/README.md) for the checkpoint, metrics and reference results.

### Train a policy

Both training presets resolve asset paths at runtime and use the RTX 5090 defaults (`bf16`, CUDA Graphs, `torch.compile`).

**Multiple objects**

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_fastwhirl.sh scripts/train.py \
  --env_config configs/multi_object/env.yaml \
  --physics_execution_config configs/multi_object/physics_graph.yaml \
  --multi_object_manifest assets/objects/manifest.json \
  --output_dir runs/fastwhirl_s42 \
  --num_envs 1500 \
  --iterations 16000 \
  --seed 42
```

The [object manifest](assets/objects/manifest.json) selects the 10 training meshes
in the order listed in `train_ids`. To train on a subset, edit
`train_ids` in a copy of the manifest and pass its path to `--multi_object_manifest`.
Choose a multiple of the number of selected meshes for `--num_envs`.

**Single sphere**

The [object library](assets/objects) includes two different ball models.
`ball` is a 60 mm convex mesh used in the default training set. `sphere65` uses an
analytic collider and runs separately with the single-object preset.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_fastwhirl.sh scripts/train.py \
  --task FastWhirl-Revo3-Sphere-v1 --env_config configs/sphere/env_hold3.yaml \
  --num_envs 1536 --wm_ensemble 1 --iterations 5000 --seed 42 \
  --output_dir runs/sphere_s42
```

Both runs save an exponential moving average (EMA) of the actor for export.

### Export a policy (FP32 TorchScript)

```bash
run=runs/fastwhirl_s42  # Use runs/sphere_s42 for the sphere policy.
bash scripts/run_fastwhirl.sh scripts/export_actor.py "$run/ema_latest.pt" "$run/actor_deploy.pt"
```

## System Identification (`RevoSysID/`)

The closed-loop 21-DoF actuator and joint dynamics identification toolkit **[BrainCoTech/RevoSysID](https://github.com/BrainCoTech/RevoSysID)** is included as a Git submodule under `RevoSysID/`:

```bash
# If cloned without --recursive:
git submodule update --init --recursive

# Install and verify the system identification toolkit
pip install -e RevoSysID
revo3-unified demo
```

Both training presets use the [21-joint right-hand calibration](source/fastwhirl/fastwhirl/assets/revo3_actuators.py) from the December 24, 2026 RevoSysID export. FastWhirl maps the SI gains, armature, friction, viscous friction and peak torque by joint name. At startup, it randomizes Kp and Kd around each joint’s measured values. The example calibration in `RevoSysID/pretrained/` stays separate.

Start a fresh run with these presets. To run the pretrained policy with its original gains, follow the [evaluation guide](evaluate/README.md).

## Configurations

| Task | Config | Manifest | `--num_envs` | Steps / Iters |
| :--- | :--- | :--- | :---: | :---: |
| Multi-Object Train (10 objects) | `configs/multi_object/env.yaml` | `assets/objects/manifest.json` | `1500` | `16000` iters |
| Single sphere | `configs/sphere/env_hold3.yaml` | — | `1536` | `5000` iters |
| Pretrained evaluation (15 objects) | `evaluate/config.yaml` | `evaluate/manifest.json` | `750` | `1200` steps |

## Repository Structure

```text
FastWhirl/
├── RevoSysID/                       # Closed-loop 21-DoF Revo3 system identification (submodule)
├── assets/
│   ├── hand/revo3/                  # Robot descriptions, meshes and training USD
│   └── objects/                     # 10 training meshes and the 65 mm sphere
├── configs/
│   ├── multi_object/                # 20 Hz Hold-v1 Newton MJWarp & CUDA Graph configs
│   └── sphere/                      # Single-sphere 0.15 s hold config
├── evaluate/                        # Pretrained policy, 15 test objects and evaluation script
├── scripts/
│   ├── run_fastwhirl.sh             # Portable Newton v3.0.0 launcher
│   ├── run_newton.sh                # Locked Isaac Lab v3.0.0 + Newton 1.6.1 runner
│   ├── train.py                     # FastWhirl Twin-MinG trainer
│   ├── export_actor.py              # Standalone FP32 TorchScript exporter
│   └── preprocessing/               # Revo3 URDF -> Newton USD converter
└── source/fastwhirl/fastwhirl/      # Core world models, geometry, trainer, envs & Revo3 assets
```

## Credits & Citation

See [MODEL_CREDITS.md](MODEL_CREDITS.md) for robot and 3D mesh attributions, and [LICENSE](LICENSE) for license terms.

```bibtex
@misc{yin2026fastwhirl,
  title  = {{FastWhirl}: Accelerating and Stabilizing Policy Learning for In-Hand Manipulation},
  author = {Yin, Jiaju and Zhang, Ke and Tan, Jie and Xu, Lixin and Xu, Renjing},
  year   = {2026},
  eprint = {2612.39492},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url    = {https://arxiv.org/pdf/2612.39492}
}
```
