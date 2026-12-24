# Armor Vision v2

Clean, modular, **Ultralytics-free** pure-PyTorch + Lightning + Hydra training, evaluation, and OpenVINO 2025.2 deployment architecture for 4-corner armor detection with independent color classification.

## Key Design Highlights

- **Unified Docker Environment**: Reproducible `Dockerfile` + `docker-compose.yml` + `.devcontainer` pinning PyTorch CUDA, Lightning, Hydra, `timm`, `openvino==2025.2.0`, and `nncf<3.0`. Zero host dependency drift across teammates.
- **High Cohesion, Low Coupling**:
  - `data/`: Single-source-of-truth schema, exact leak-free recording-group split (`seed=0` -> 5,389 train / 1,323 val), domain-safe transforms (horizontal flip with `flip_idx=[3,2,1,0]`, no vertical flip, no HSV jitter, OOB corner visibility masking).
  - `models/`: Strict `BaseBackbone` / `BaseNeck` / `BaseHead` / `BaseLoss` contracts. Swap any `timm` backbone via one YAML line (`model/backbone=mobilenetv3_large_100`) with automatic channel & stride wiring into `PAFPN` and `Decoupled4PtColorHead`.
  - `eval/`: First-class real-world metrics (`conf=0.25/0.50/0.70` P/R/F1, original-image & 640px 4-corner Mean/Median/P95 L2 error, class/color accuracy), OpenVINO 2025.2 CPU latency & INT8 convolution coverage, Top-K failure visualization gallery, and multi-model side-by-side leaderboard.
  - `deploy/`: Static `batch=1` ONNX + OpenVINO 2025.2 IR export emitting the exact `[1, max_det, 11]` contract (`video_player` & RMCS compatible) with **zero `GatherElements` / `ScatterND` ops**, plus head-protected NNCF INT8 PTQ and PyTorch QAT prep.

## Quick Start (Docker)

1. Copy `.env.example` to `.env` if your dataset paths or UID/GID differ from defaults:

   ```bash
   cp .env.example .env
   ```

2. Build the team Docker image:

   ```bash
   make build
   ```

3. Run the unit test suite inside Docker (verifies flip alignment, split integrity, multi-backbone forward/backward, and PyTorch↔ONNX↔OpenVINO↔INT8 parity):

   ```bash
   make test
   ```

4. Train the Phase 1 MVP baseline (`hgnetv2_b0` + `PAFPN` + `Decoupled4PtColorHead` + `TAL`):

   ```bash
   make train ARGS="experiment=baseline_mvp"
   ```

   Swap backbone or logger on the fly with Hydra overrides:

   ```bash
   make train ARGS="experiment=mobilenetv3_mvp logger=mlflow"
   make train ARGS="model/backbone=resnet18d model.neck.out_channels=[96,128,192]"
   ```

5. Export checkpoint to static ONNX + OpenVINO 2025.2 FP32 & PTQ INT8 IR:

   ```bash
   make export ARGS="checkpoint=outputs/train/.../checkpoints/best.ckpt quantize.enable=true"
   ```

6. Compare new models and legacy baselines side-by-side on the exact 1,323-image validation split:

   ```bash
   make eval ARGS="'models=[outputs/export/.../best.xml,outputs/export/.../best_ptq_int8.xml,/data/models/baselines/yolo26n_pose_color_qat_int8.xml]'"
   ```

7. Launch TensorBoard:

   ```bash
   make tb
   ```

## 个人的一些拙见

1. 形成一个高内聚低耦合的架构是很重要

2. 在ai时代完全有必要使用更强的代码规范上的要求，减少ai犯很多低级错误，通过代码分析工具减少自己debug或者ai debug的token消耗

3. 规范的测试是不可或缺

4. 由于自瞄模型是个长期工作在赛场上几乎无法实现迭代，迭代也是靠ai，所以加入这么多限制是正确的，没有像其他项目的赛场修改需求
