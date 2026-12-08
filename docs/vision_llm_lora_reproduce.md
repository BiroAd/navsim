# Reproducing the vision_llm_lora planner

This guide rebuilds the final model of this fork from scratch. It covers the environment, data and caches, the four
training stages, the official evaluation, and the figures and GIFs. Every command and flag below was copied from the
Hydra configs of the runs that produced the reported numbers (`<run>/code/hydra/overrides.yaml`). Two forms are given:

- **Plain commands**: one machine with GPUs, no scheduler.
- **SLURM**: the batch scripts in `scripts/` that the thesis runs used.

The training stages share one SLURM form, given once in [section 6](#6-training). The other steps without a SLURM line
need no GPU and have no batch script of their own. On a cluster, run their plain command inside a CPU job.

Final model: RL-3 β = 0.005, epoch 1 (`rl3_b0.005_ep01`). Its sub-scores come from its start model's heads
(`p3_aux_policy_ep03`).

| Benchmark | Selection rule | Score |
|---|---|---|
| navtest, NAVSIM v2 EPDMS (human filter on / off) | mixture λ 10 + consistency rule n 64 | 0.906 / 0.873 |
| navtest, NAVSIM v1 PDMS (v1 comfort) | mixture_v1 λ 10 | 0.918 |
| navhard two-stage EPDMS | shortlist k 256 + consistency rule n 64 | 0.434 (0.435 ± 0.007 over 4 pipeline runs) |

The trained weights are on Hugging Face: [BiroAd/trajectory-aware-vlm](https://huggingface.co/BiroAd/trajectory-aware-vlm).
It holds `final_policy/stage4_rl_policy.ckpt` and `scorer/stage3_scorer.ckpt`, each with its `code/hydra/overrides.yaml`.
To evaluate without training, download them and go straight to [section 7](#7-evaluation), using `--run-dir <download>/final_policy
--checkpoint stage4_rl_policy.ckpt` and `--run-dir <download>/scorer --checkpoint stage3_scorer.ckpt`. On 64 navtest
scenes, the downloaded weights reproduce the thesis predictions bit for bit.

Results and the reasoning behind each choice: [final_evaluation.md](final_evaluation.md) and
[experiments.md](experiments.md). Known issues: [vision_llm_lora_findings.md](vision_llm_lora_findings.md).

## Contents

1. [Pipeline overview](#1-pipeline-overview)
2. [Hardware](#2-hardware)
3. [Environment](#3-environment)
4. [Data](#4-data)
5. [Caches](#5-caches)
6. [Training](#6-training)
7. [Evaluation](#7-evaluation)
8. [Selection rules and scoring flags](#8-selection-rules-and-scoring-flags)
9. [Figures and GIFs](#9-figures-and-gifs)
10. [Model flags used](#10-model-flags-used)
11. [Output layout](#11-output-layout)
12. [Tests](#12-tests)

## 1. Pipeline overview

```
navtrain logs + sensors ──► training cache (features, targets) ──► + PDM score targets (from codebook scoring)
                                                                    + aux BEV targets
                                                                         │
 stage 1  p1d_total      phase 1: frozen Qwen3.5-4B; heads, planner queries, ego encoders     (best val FDE: ep 10)
 stage 2  p3_aux         phase 3: + LLM and vision LoRA, sub-score heads, aux BEV losses     (best head gap: ep 5)
 stage 3  p3_aux_policy  policy head only, on frozen stage-2 features     (offline val argmax: ep 3) ──► merge
 stage 4  rl3_b0.005     RL-3 (exact objective, β 0.005) from stage 3, reference = stage-3 policy   (ep 1)
                                                                         │
 predictions (GPU) ──► selection rule + NAVSIM scoring (CPU) ──► consistency rule (CPU) ──► EPDMS
```

Each stage starts from the previous stage's checkpoint (`agent.checkpoint_path`). The model scores all 16,384
trajectories of a fixed codebook, `navsim/agents/vision_llm_lora/codebook/16384_8step.npy` (committed). Two components
score them:

- a policy head, which gives log p;
- eight sub-score heads, which predict the EPDMS terms.

## 2. Hardware

The runs used 4 × A100-SXM4-40GB for training and 1 GPU for inference and caching. The evaluation itself runs on CPUs.

| Step | Resources | Time |
|---|---|---|
| Stage 1 | 4 GPUs | ~15 h (20 epochs) |
| Stage 2 | 4 GPUs | ~10 h (9 epochs) |
| Stage 3 | 4 GPUs | ~2 h (4 epochs) |
| Stage 4 | 4 GPUs | ~2.5 h (2 epochs) |
| Predictions, navtest + navhard | 1 GPU | 16–18 min |
| Scoring one rule on navtest | 4 CPUs | ~19 min |

Stage 1 runs with batch 8 per GPU and peaks at 39.5 GB per GPU. The LoRA stages (2–4) do not fit batch 8 on a 40 GB GPU
and use batch 4 with gradient accumulation 8. Every stage trains
with an effective batch of 128 (batch per GPU × accumulation × GPUs). With fewer GPUs, raise the accumulation to keep
128. [Section 6](#6-training) explains how.

## 3. Environment

Python 3.10, CUDA 12. The versions are pinned in `requirements_vlm.txt`; the resolved set is in `requirements_vlm_lock.txt`.
The essentials:

- torch 2.8.0
- transformers 5.20.2
- peft 0.21.2
- pytorch-lightning 2.2.1
- flash-linear-attention 0.5.2

flash-attn is not needed: attention uses PyTorch SDPA.

**With pip (any machine):**

```bash
git clone <this repository> navsim && cd navsim
python3.10 -m venv ~/envs/navsim_vlm && source ~/envs/navsim_vlm/bin/activate
pip install torch==2.8.0 torchvision==0.23.0
pip install -r requirements.txt -c requirements_vlm.txt
pip install flash-linear-attention -c requirements_vlm.txt
pip install --no-deps -e .
# or reproduce the exact set: pip install -r requirements_vlm_lock.txt && pip install --no-deps -e .
```

**With uv:** `scripts/setup/create_vlm_env.sh` does the same. Its default locations are cluster paths, so set yours:

```bash
ENV_PREFIX=~/envs/navsim_vlm UV_CACHE_DIR=~/.cache/uv UV_PYTHON_INSTALL_DIR=~/.local/uv_python \
    bash scripts/setup/create_vlm_env.sh
```

**Environment variables.** Every command below assumes these are set. The repository's `bashrc` sets the cluster's
values; adapt them:

```bash
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_DEVKIT_ROOT=/path/to/navsim            # this repository
export OPENSCENE_DATA_ROOT=/path/to/dataset          # see section 4
export NUPLAN_MAPS_ROOT=$OPENSCENE_DATA_ROOT/maps
export NAVSIM_EXP_ROOT=/path/to/exp                  # caches, runs, predictions, scores
export HF_HOME=/path/to/hf_cache
export PYTHONPATH=$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}
E=$NAVSIM_EXP_ROOT                                   # shorthand used below
```

**Base model.** Download Qwen/Qwen3.5-4B once (about 9 GB):

```bash
hf download Qwen/Qwen3.5-4B          # older huggingface_hub: huggingface-cli download Qwen/Qwen3.5-4B
```

The scripts set `HF_HUB_OFFLINE=1` and load the model from `HF_HOME`.

To check the environment on a GPU, run `python scripts/setup/check_vlm_env.py`.

**Weights & Biases.** `navsim/planning/script/run_training.py` logs to W&B (project `vision_llm_project`) and calls
`wandb.login()`, which reads your key from `WANDB_API_KEY` (or a previous `wandb login`). Set it before training:
`export WANDB_API_KEY=<your key>`. The learning-curve figure reads the offline `.wandb` files in each run folder.

## 4. Data

To download the data, follow [install.md](install.md) (scripts in `download/`). This pipeline needs four splits:

| Split | Use | Download |
|---|---|---|
| navtrain | training | `download_navtrain.sh` or `download_navtrain_fast.sh`: trainval logs + navtrain sensor blobs; cameras are enough |
| test | navtest evaluation | `download_test.sh` |
| navhard_two_stage | navhard evaluation | `download_navhard_two_stage.sh` |
| maps | everything | `download_maps.sh` |

Expected layout:

```
$OPENSCENE_DATA_ROOT/
  maps/
  navsim_logs/{trainval,test}/
  sensor_blobs/{trainval,test}/
  navhard_two_stage/{openscene_meta_datas,sensor_blobs,synthetic_scene_pickles}/
```

The SLURM scripts read the camera images from squashfs images instead of the folders. They expect:

- `$OPENSCENE_DATA_ROOT/images/navtrain_sensor_blobs.sqfs`
- `$OPENSCENE_DATA_ROOT/images/test_sensor_blobs.sqfs`

`download/build_navtrain_sqfs.sh` and `download/build_test_camera_sqfs.sh` build these images; `mksquashfs <dir>
<image>` also works. The plain commands read the folders and do not need squashfs.

## 5. Caches

Run the caches in this order. All of them run on CPU except the training cache, which runs the model's feature builder
and needs no GPU. Each block gives the plain command, then the SLURM equivalent.

### 5.1 Training cache (features and targets of navtrain)

103,288 scenes go into `$E/training_cache`. Every worker loads the agent, including the 4B model, so RAM grows with
`max_workers` (SLURM run: 32 CPUs, 200 GB, 8 workers).

```bash
cd $NAVSIM_DEVKIT_ROOT
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python navsim/planning/script/run_dataset_caching.py \
    agent=vision_llm_lora_agent train_test_split=navtrain cache_path=$E/training_cache \
    worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers=8 \
    experiment_name=navtrain_caching
# SLURM: THREADS=8 sbatch scripts/training/run_vision_llm_lora_dataset_caching.sh
#        (mounts navtrain_sensor_blobs.sqfs at sensor_blobs/trainval)
```

Optional check: `python scripts/training/verify_training_cache.py` (see its `--help`).

### 5.2 Codebook scoring (PDM sub-scores of all 16,384 trajectories per navtrain scene)

This writes one `.npz` per log to `$E/codebook_scores_navtrain`. It reads no images. The cost is large: the script's
docstring gives about 2 CPU-minutes per scene per worker. The work is resumable: existing logs are skipped.

```bash
OMP_NUM_THREADS=1 python scripts/evaluation/score_codebook_trajectories.py --split navtrain \
    --out-dir $E/codebook_scores_navtrain --workers 32
# time a few logs first: add --max-logs 2
# SLURM, as an array (each task scores every N-th log):
#   SPLIT=navtrain OUT_DIR=$E/codebook_scores_navtrain sbatch --array=0-15 scripts/evaluation/run_codebook_scoring_slurm.sh
```

These scores have three uses:

- the sub-score heads' training targets ([5.3](#53-pdm-score-targets-into-the-training-cache));
- the offline checkpoint evaluation ([7.1](#71-offline-checkpoint-evaluation-navtrain-val-1-gpu-no-simulation));
- the RL rewards ([6.4](#64-stage-4-rl-fine-tuning-rl3_b0005)).

### 5.3 PDM score targets (into the training cache)

This adds `vision_llm_pdm_scores.gz` to every scene folder of the training cache. Stage 1 already needs these targets
(`pdm_score_loss_weight=1`).

```bash
python scripts/training/cache_pdm_score_targets.py --scores $E/codebook_scores_navtrain \
    --cache $E/training_cache --workers 16
```

### 5.4 Auxiliary BEV targets (stage 2)

This computes the BEV semantic map, drivable area, lane heading and agent boxes for every training-cache scene. It reads
logs and maps only. `--run-config` takes any training run's saved config, for its scene filter and `cache_path`. The
first run after the training cache is stage 1, so train stage 1 first or point to its config.

```bash
python scripts/training/cache_aux_targets.py --run-config <stage-1 run>/code/hydra/config.yaml \
    --out-dir $E/aux_targets_navtrain --workers 24
# SLURM (packs the ~103k files into one squashfs image; the stage-2 SLURM run mounts it with AUX_TARGETS=1):
#   RUN_CONFIG=<stage-1 run>/code/hydra/config.yaml sbatch scripts/training/run_cache_aux_targets_slurm.sh
```

### 5.5 Metric caches (evaluation)

```bash
for SPLIT in navtest navhard_two_stage; do
  EXTRA=(); [ $SPLIT = navhard_two_stage ] && EXTRA=(
      synthetic_scenes_path=$OPENSCENE_DATA_ROOT/navhard_two_stage/synthetic_scene_pickles
      synthetic_sensor_path=$OPENSCENE_DATA_ROOT/navhard_two_stage/sensor_blobs)
  OMP_NUM_THREADS=1 python navsim/planning/script/run_metric_caching.py train_test_split=$SPLIT \
      metric_cache_path=$E/metric_cache_$SPLIT worker=single_machine_thread_pool \
      worker.use_process_pool=true worker.max_workers=16 "${EXTRA[@]}"
done
# SLURM: SPLIT=navtest sbatch scripts/evaluation/run_metric_caching_slurm.sh   (and SPLIT=navhard_two_stage)
```

The SLURM wrappers use `worker.use_process_pool=true` instead of Ray because Ray cannot start on that cluster. On a
normal machine, either works.

## 6. Training

All four stages call `navsim/planning/script/run_training.py` with the same base arguments. The helper below mirrors
`scripts/training/run_vision_llm_lora_agent_training_slurm.sh` line by line. Lightning starts one DDP process per GPU
itself, so plain `python` is enough on one machine.

```bash
cd $NAVSIM_DEVKIT_ROOT
GPUS=4   # with fewer GPUs, raise <accum> so that batch x accum x GPUS stays 128
# train <experiment> <batch/GPU> <accum> <epochs> <patience> <monitor> <loader workers> [Hydra overrides ...]
train() {
  local name=$1 bs=$2 acc=$3 ep=$4 pat=$5 mon=$6 nw=$7; shift 7
  local steps=$(( (85109 + bs * GPUS - 1) / (bs * GPUS) ))   # batches per GPU per epoch (85,109 train scenes)
  HF_HUB_OFFLINE=1 python navsim/planning/script/run_training.py \
    agent=vision_llm_lora_agent experiment_name=$name train_test_split=navtrain \
    cache_path=$E/training_cache trainer.params.precision=bf16-mixed ++trainer.params.devices=$GPUS \
    trainer.params.max_epochs=$ep early_stopping_patience=$pat checkpoint_monitor=$mon \
    trainer.params.accumulate_grad_batches=$acc dataloader.params.batch_size=$bs dataloader.params.num_workers=$nw \
    ++agent.config.num_epochs=$ep ++agent.config.gradient_accumulation_steps=$acc \
    ++agent.config.total_training_steps=$steps "$@"
}
latest() { ls -d $E/$1/*/ | sort | tail -1 | sed 's:/$::'; }   # newest run folder of an experiment
```

Keep these pairs in sync by hand:

- `num_epochs` ↔ `max_epochs`
- `gradient_accumulation_steps` ↔ `accumulate_grad_batches`

`total_training_steps` sizes the cosine learning-rate schedule. Each run writes to `$E/<experiment>/<timestamp>/`, with
checkpoints in `checkpoints/epochs/` (every epoch) and `checkpoints/best/` (by `checkpoint_monitor`). For another seed,
add `++seed=N` (default 0). The four pipeline replicas used seeds 1–3 at every stage.

**SLURM form of every stage:** the helper's positional values become environment variables, and the Hydra overrides
are passed as arguments. Stage 1, for example:

```bash
BATCH_SIZE=8 ACCUM=4 NUM_EPOCHS=20 PATIENCE=10 MONITOR=stabilize/val/fde_loss NUM_WORKERS=8 EXPERIMENT_NAME=p1d_total \
  sbatch --gres=gpu:4 --ntasks-per-node=4 scripts/training/run_vision_llm_lora_agent_training_slurm.sh <Hydra overrides>
```

The thesis jobs used `-c 10 --mem=156G -t 16:00:00` for stage 2. The script reads the GPU count from
`SLURM_NTASKS_PER_NODE`. It also accepts:

- `AUX_TARGETS=1`: mounts the aux squashfs image for stage 2;
- `RL_REFERENCE=<name>`: builds the RL reference cache for stage 4 (see [6.4](#64-stage-4-rl-fine-tuning-rl3_b0005)).

### 6.1 Stage 1: frozen backbone (`p1d_total`)

```bash
train p1d_total 8 4 20 10 stabilize/val/fde_loss 8 \
  ++agent.config.training_phase=1 ++agent.config.head_type=trajectory_embedding ++agent.config.head_hidden_dim=1024 \
  ++agent.config.num_planner_queries=8 ++agent.config.label_temperature=1.0 \
  ++agent.config.expected_distance_loss_weight=1.0 \
  ++agent.config.pdm_score_loss_weight=1.0 ++agent.config.pdm_total_score_loss_weight=1.0
S1=$(latest p1d_total)
S1_CKPT=$(ls $S1/checkpoints/best/*.ckpt)    # best val FDE; epoch 10 in the thesis run
```

### 6.2 Stage 2: LoRA fine-tuning with auxiliary losses (`p3_aux`)

Phase 3 trains the LLM LoRA, the vision LoRA and the sub-score heads, with the policy loss off. The flags shared by
stages 2–4 are collected in `ARCH`:

```bash
ARCH=(++agent.config.training_phase=3 ++agent.config.head_type=trajectory_embedding
      ++agent.config.head_hidden_dim=1024 ++agent.config.num_planner_queries=8 ++agent.config.label_temperature=1.0
      ++agent.config.vision_lora_r=16 ++agent.config.vision_lora_alpha=32
      ++agent.config.lang_lr_multiplier=0.2 ++agent.config.vision_lr_multiplier=0.1)
train p3_aux 4 8 10 3 val/pdm_scores/head_score_gap 8 \
  "agent.checkpoint_path='$S1_CKPT'" "${ARCH[@]}" \
  ++agent.config.aux_target_cache_path=$E/aux_targets_navtrain \
  ++agent.config.trajectory_token_loss_weight=0.0 ++agent.config.expected_distance_loss_weight=0.0 \
  ++agent.config.pdm_score_loss_weight=5.0 ++agent.config.pdm_total_score_loss_weight=5.0 \
  ++agent.config.aux_bev_semantic_loss_weight=3.0 ++agent.config.aux_drivable_area_loss_weight=3.0 \
  ++agent.config.aux_lane_heading_loss_weight=1.0
S2=$(latest p3_aux)
S2_CKPT=$(ls $S2/checkpoints/best/*.ckpt)    # epoch 5; the offline evaluation (7.1, head_all) agrees
```

SLURM: add `AUX_TARGETS=1` and leave out the `aux_target_cache_path` override.

### 6.3 Stage 3: policy head on frozen stage-2 features (`p3_aux_policy`)

```bash
train p3_aux_policy 8 4 4 2 val/pdm_scores/argmax_score_gap 8 \
  "agent.checkpoint_path='$S2_CKPT'" "${ARCH[@]}" \
  ++agent.config.train_policy_head_only=true ++agent.config.traj_lr_multiplier=1.0 \
  ++agent.config.score_weighted_labels=true ++agent.config.trajectory_token_loss_weight=1.0 \
  ++agent.config.expected_distance_loss_weight=1.0 \
  ++agent.config.pdm_score_loss_weight=5.0 ++agent.config.pdm_total_score_loss_weight=5.0
S3=$(latest p3_aux_policy)
```

Pick the epoch with the offline evaluation's val argmax score (`sel_score`, [section 7.1](#71-offline-checkpoint-evaluation-navtrain-val-1-gpu-no-simulation)): epoch 3. The training
monitor's `checkpoints/best/` holds epoch 1. A policy-only run saves only the policy head, so first write full
checkpoints (start checkpoint + this epoch's policy head) to `$S3/checkpoints/merged/`:

```bash
python scripts/evaluation/merge_policy_only_checkpoint.py --run-dir $S3 --epochs 3
S3_CKPT=$S3/checkpoints/merged/epoch-epoch=03.ckpt
```

### 6.4 Stage 4: RL fine-tuning (`rl3_b0.005`)

RL-3 needs a per-scene reference from the stage-3 model:

- the reward of every codebook entry (the PDM total from [5.2](#52-codebook-scoring-pdm-sub-scores-of-all-16384-trajectories-per-navtrain-scene));
- the start model's fused state;
- the start model's sub-score shortlist.

**Step 1: policy-head features (GPU).** This runs one 4B forward pass per navtrain scene, about 19 scenes/s, and
writes `$E/rl_features/p3_aux_policy_ep03/` (`shard_*.pt`, `head.pt`).

```bash
python scripts/training/cache_policy_head_features.py --run-dir $S3 \
    --checkpoint checkpoints/merged/epoch-epoch=03.ckpt --out-dir $E/rl_features/p3_aux_policy_ep03
# split across GPUs/jobs: --shard i --num-shards n
# SLURM: MODE=cache RUN=p3_aux_policy/<timestamp> CKPT=checkpoints/merged/epoch-epoch=03.ckpt NAME=p3_aux_policy_ep03 \
#            SHARD=0 NUM_SHARDS=3 sbatch -c 8 --mem=32000M -t 00:50:00 scripts/training/run_rl_policy_head_slurm.sh
#        (and SHARD=1, SHARD=2)
```

**Step 2: per-scene RL reference (CPU, ~1.5 GB in ~103k files).**

```bash
python scripts/training/cache_rl_reference.py --features-dir $E/rl_features/p3_aux_policy_ep03 \
    --scores-dir $E/codebook_scores_navtrain --out-dir $E/rl_reference/p3_aux_policy_ep03
```

**Step 3: RL training.** The policy and the LoRA train under the RL loss alone, with KL weight β = 0.005 to the
stage-3 policy. Validation runs twice per epoch.

```bash
train rl3_b0.005 4 8 2 10 val/rl/shortlist_256_gap 4 \
  "agent.checkpoint_path='$S3_CKPT'" "${ARCH[@]}" \
  ++agent.config.traj_lr_multiplier=0.2 ++agent.config.trajectory_token_loss_weight=0.0 \
  ++agent.config.expected_distance_loss_weight=0.0 ++agent.config.pdm_score_loss_weight=0.0 \
  ++agent.config.pdm_total_score_loss_weight=0.0 ++agent.config.score_weighted_labels=false \
  ++agent.config.rl_loss_weight=1.0 ++agent.config.rl_beta=0.005 \
  ++agent.config.rl_reference_cache_path=$E/rl_reference/p3_aux_policy_ep03 \
  ++agent.config.rl_reference_head_path=$E/rl_features/p3_aux_policy_ep03/head.pt \
  ++trainer.params.val_check_interval=0.5
S4=$(latest rl3_b0.005)
S4_CKPT=$S4/checkpoints/epochs/epoch-epoch=01.ckpt    # final model (last epoch)
```

SLURM: set `RL_REFERENCE=p3_aux_policy_ep03` and leave out both `rl_reference_*` overrides. The script then runs
step 2 into `/dev/shm` itself.

## 7. Evaluation

### 7.1 Offline checkpoint evaluation (navtrain val, 1 GPU, no simulation)

This evaluates every saved epoch on the 18,179 val scenes. Each chosen trajectory's score is looked up in the codebook
scores ([5.2](#52-codebook-scoring-pdm-sub-scores-of-all-16384-trajectories-per-navtrain-scene)). For policy-only runs, the script loads the start checkpoint itself.

```bash
python scripts/evaluation/eval_vision_llm_lora_checkpoints.py --run-dir $S2 --epochs 0 1 2 3 4 5 6 7 8 \
    --out-dir $E/checkpoint_eval --train-log-stride 0
# SLURM: OUT_DIR=$E/checkpoint_eval TRAIN_LOG_STRIDE=0 sbatch scripts/evaluation/run_vision_llm_lora_checkpoint_eval_slurm.sh \
#            p3_aux/<timestamp>:0,1,2,3,4,5,6,7,8
```

Outputs:

- `summary_<run>.csv`: `sel_score` is the val score of the argmax trajectory.
- `heads_<run>.csv`: for runs with heads. `head_all` is the score of the heads' best trajectory; it also reports the
  `shortlist_<k>` and `comb_<λ>` rules.

Columns: [checkpoint_evaluation.md](checkpoint_evaluation.md). Stage 2 is chosen by `head_all` and stage 3 by
`sel_score`.

### 7.2 Official navtest / navhard scores

The official scoring has two parts:

- **predictions (GPU)**: the model's raw outputs per scene;
- **scoring (CPU)**: the unchanged NAVSIM scripts, through `VisionLLMLoRAPrecomputedAgent`.

The selection rule is applied in the scoring part, so scoring several rules needs only one prediction run.

**Predictions:** `$E/predictions/<name>/<split>/`, containing `tokens.json`, `trajectory_logits.npy`,
`pdm_score_logits.npy`, `trajectory.npy`, `codebook.npy` and `meta.json`.

The final model's sub-scores come from its start model (stage 3): the RL run changes the LoRA but does not train the
heads. Predict both models:

```bash
predict() {  # predict <run dir> <checkpoint> <name>
  HF_HUB_OFFLINE=1 python scripts/evaluation/predict_vision_llm_lora.py --run-dir $1 --checkpoint $2 \
      --splits navtest navhard_two_stage --original-sensor-path $OPENSCENE_DATA_ROOT/sensor_blobs/test \
      --out-dir $E/predictions/$3 --batch-size 64 --num-workers 8
}
predict $S3 checkpoints/merged/epoch-epoch=03.ckpt p3_aux_policy_ep03   # the scorer
predict $S4 checkpoints/epochs/epoch-epoch=01.ckpt rl3_b0.005_ep01      # the final policy
# smoke test: add --max-scenes 64
# SLURM: RUN=rl3_b0.005/<timestamp> CKPT=checkpoints/epochs/epoch-epoch=01.ckpt NAME=rl3_b0.005_ep01 \
#            sbatch scripts/evaluation/run_vision_llm_lora_predict_slurm.sh
```

**Scoring:** `scripts/evaluation/run_vision_llm_lora_score_predictions_slurm.sh` takes its settings from environment
variables ([section 8](#8-selection-rules-and-scoring-flags)). It runs with plain `bash`: the `#SBATCH` lines are only comments there. Results go to
`$E/pdm_<split>/<SCORE_NAME>/<timestamp>/<timestamp>.csv`, one row per scene plus the average. The script prints the
EPDMS and the sub-score means at the end.

```bash
S=scripts/evaluation/run_vision_llm_lora_score_predictions_slurm.sh
PRED=rl3_b0.005_ep01 SPLIT=navtest SELECTION=argmax WORKERS=8 bash $S
PRED=rl3_b0.005_ep01 SCORES_PRED=p3_aux_policy_ep03 SPLIT=navtest SELECTION=mixture LAMBDA=10 WORKERS=8 bash $S
PRED=rl3_b0.005_ep01 SCORES_PRED=p3_aux_policy_ep03 SPLIT=navhard_two_stage SELECTION=shortlist K=256 WORKERS=8 bash $S
# SLURM: the same variables with sbatch --cpus-per-task=4 --mem=8000M --time=01:00:00 (navtest)
#        or --mem=6G --time=01:30:00 (navhard)
```

`scripts/evaluation/submit_vision_llm_lora_eval.sh` submits one prediction job and the scoring jobs that depend on it,
in one call:

```bash
RUN=... CKPT=... NAME=... SELECTIONS="argmax shortlist:256 shortlist_v1:256" scripts/evaluation/submit_vision_llm_lora_eval.sh
```

### 7.3 Final rule: consistency (EC) rule on top of a base rule

The consistency rule ranks the candidates by a base rule and takes the first of the top N whose two-frame extended
comfort (EC) passes. EC compares the plan with the plan made 0.5 s earlier, simulated exactly as the official scorer
does it.

`scripts/evaluation/ec_aware_selection.py` writes a prediction folder holding only the chosen trajectories. That
folder is then scored with `SELECTION=argmax`.

- navtest: `--previous chosen` processes each log in time order, so the previous plan is the rule's own earlier choice.
- navhard: the scene pairs come from the split's mapping, so it uses `--previous base`.

```bash
# navtest: mixture λ 10 base, n 64  -> predictions/rl3_b0.005_ep01_own_ecseq_mix10_n64
python scripts/evaluation/ec_aware_selection.py --split navtest \
    --predictions $E/predictions/rl3_b0.005_ep01/navtest --scores $E/predictions/p3_aux_policy_ep03/navtest \
    --metric-cache $E/metric_cache_navtest --out-root $E/predictions --name rl3_b0.005_ep01_own \
    --candidates 64 --previous chosen --bases mixture --mixture-lambda 10 --workers 8
PRED=rl3_b0.005_ep01_own_ecseq_mix10_n64 SPLIT=navtest SELECTION=argmax WORKERS=8 bash $S   # EPDMS 0.906
PRED=rl3_b0.005_ep01_own_ecseq_mix10_n64 SPLIT=navtest SELECTION=argmax HUMAN_FILTER=false \
    SCORE_NAME=rl3_b0.005_ep01_own_ecseq_mix10_n64_argmax_non_reactive_filteroff WORKERS=8 bash $S   # 0.873

# navhard: shortlist k 256 base, n 64  -> predictions/rl3_b0.005_ep01_own_ec_short256_n64
python scripts/evaluation/ec_aware_selection.py --split navhard_two_stage \
    --predictions $E/predictions/rl3_b0.005_ep01/navhard_two_stage \
    --scores $E/predictions/p3_aux_policy_ep03/navhard_two_stage \
    --metric-cache $E/metric_cache_navhard_two_stage --out-root $E/predictions --name rl3_b0.005_ep01_own \
    --candidates 64 --previous base --bases shortlist --shortlist-size 256 --workers 8
PRED=rl3_b0.005_ep01_own_ec_short256_n64 SPLIT=navhard_two_stage SELECTION=argmax WORKERS=8 bash $S   # 0.434
```

Other options:

- `--bases argmax shortlist mixture heads` and `--candidates 16 64` write every combination in one call. The thesis
  ran `argmax shortlist mixture` with `16 64`.
- SLURM: wrap the call in `sbatch -p cpu -c 8 --mem=16G --time=01:00:00 --wrap "..."`; navhard took 40 min.

### 7.4 NAVSIM v1 PDMS with the v1 comfort term

This devkit is NAVSIM v2 and has no v1 comfort column. To get the v1 number:

1. Score a `_v1` rule.
2. Recompute the comfort term exactly as v1 did, from the same run's settings.

```bash
PRED=rl3_b0.005_ep01 SCORES_PRED=p3_aux_policy_ep03 SPLIT=navtest SELECTION=mixture_v1 LAMBDA=10 WORKERS=8 bash $S
CSV=$(ls $E/pdm_navtest/rl3_b0.005_ep01_mixture_v1_lam10_non_reactive_split/*/*.csv | grep -v _v1_comfort | sort | tail -1)
python scripts/evaluation/v1_pdms_official_comfort.py --csv $CSV --from-run-config \
    --metric-cache $E/metric_cache_navtest --workers 8                                          # v1 PDMS 0.918
```

Always pass `--metric-cache` explicitly. If `NAVSIM_EXP_ROOT` is unset, the default path is relative and the workers
restart forever.

### 7.5 Intermediate stages and the human reference

The stage figures ([section 9](#9-figures-and-gifs)) and the per-stage table compare each stage under the rule matching what it trains:

| Stage | Prediction name | Run / checkpoint | Rule |
|---|---|---|---|
| 1 | `p1d_total_ep10` | `$S1`, `checkpoints/epochs/epoch-epoch=10.ckpt` | `SELECTION=argmax` |
| 2 | `p3_aux_ep05` | `$S2`, `checkpoints/epochs/epoch-epoch=05.ckpt` | `SELECTION=score_heads` (v1: `score_heads_v1`) |
| 3 | `p3_aux_policy_ep03` | the scorer above | `SELECTION=argmax`, `shortlist K=256` (v1: `shortlist_v1`) |

The logged human trajectory (navtest, one-stage, as `pdm_navtest/human_agent_non_reactive`):

```bash
python scripts/evaluation/run_pdm_score_balanced.py run_pdm_score_one_stage train_test_split=navtest \
    metric_cache_path=$E/metric_cache_navtest original_sensor_path=$OPENSCENE_DATA_ROOT traffic_agents=non_reactive \
    worker=single_machine_thread_pool worker.use_process_pool=true worker.max_workers=8 agent=human_agent \
    scorer.config.human_penalty_filter=true experiment_name=pdm_navtest/human_agent_non_reactive
```

### 7.6 Aux decoder metrics (stage 2)

This measures how well the BEV decoder predicts the semantic map, drivable area and lane heading on navtrain val:

```bash
python scripts/evaluation/eval_aux_maps.py --aux-run-dir $S2 --aux-epoch 5 --aux-target-root $E/aux_targets_navtrain \
    --out-dir $E/aux_eval --name p3_aux_ep05
# drift check: the same decoder on the RL model's features: add --backbone-checkpoint $S4_CKPT
# SLURM (mounts the aux squashfs image, runs both): AUX_RUN=$S2 AUX_EPOCH=5 BACKBONES=rl3_b0.005_ep01:$S4_CKPT \
#            sbatch scripts/evaluation/run_eval_aux_maps_slurm.sh
```

### 7.7 navhard leaderboard submission

The leaderboard takes a `submission.pkl` with the plan of every stage-one and stage-two scene and scores it itself.
`create_submission_from_predictions.py` builds it from saved predictions on CPU, so it can submit the final rule: the
folder that the consistency rule wrote for navhard ([7.3](#73-final-rule-consistency-ec-rule-on-top-of-a-base-rule)),
with `argmax` on top.

```bash
TEAM_NAME=<team> AUTHORS=<names> EMAIL=<address> \
python scripts/submission/create_submission_from_predictions.py \
    --predictions $E/predictions/rl3_b0.005_ep01_own_ec_short256_n64/navhard_two_stage --selection argmax \
    --out $E/submission_navhard_two_stage/final
```

`INSTITUTION` and `COUNTRY` are read the same way. A policy and a scorer from two models can also be submitted together
with `--scores <scorer folder> --selection shortlist --shortlist-size 256`. On SLURM,
`scripts/submission/run_vision_llm_lora_create_submission_slurm.sh` builds the pickle from one checkpoint and the raw
images on one GPU instead, for a single model without the consistency rule.

## 8. Selection rules and scoring flags

Environment variables of `run_vision_llm_lora_score_predictions_slurm.sh`:

| Variable | Values (default) | Meaning |
|---|---|---|
| `PRED` | folder under `$E/predictions/` | predictions to score |
| `SCORES_PRED` | folder (none) | take the sub-score logits from this folder instead (the RL model: its start model) |
| `SPLIT` | `navtest` \| `navhard_two_stage` (`navtest`) | navtest: one stage, non-reactive; navhard: two stages, reactive |
| `SELECTION` | see below (required) | how one trajectory is picked from the 16,384 |
| `K` | int (64) | shortlist size |
| `LAMBDA` | float (10) | mixture weight |
| `HUMAN_FILTER` | `true` \| `false` (`true`) | NAVSIM's human-penalty filter; leaderboard = true |
| `TRAFFIC` | `non_reactive` \| `reactive` | navtest only; reactive is ~7× slower |
| `SCORE_NAME` | folder name | default `<PRED>_<selection>[_k<K>\|_lam<λ>]_<traffic>_split` |
| `WORKERS` | int (job CPUs, else 8) | scoring processes |

Selection rules (p = policy, ŝ = predicted sub-scores):

| `SELECTION` | Rule |
|---|---|
| `argmax` | the policy's most likely trajectory |
| `score_heads` | the best predicted EPDMS total |
| `shortlist` | the most likely trajectory among the K with the best predicted total |
| `mixture` | argmax of log p + λ · log(predicted total) |
| `*_v1` (`score_heads_v1`, `shortlist_v1`, `mixture_v1`) | the same with the NAVSIM v1 PDMS formula of the predicted sub-scores |
| `local`, `local_v1` | search among the codebook neighbours of the policy's choice (`LOCAL_N`, `LOCAL_LAMBDA`) |

The consistency rule is not a `SELECTION` value. It is the separate step in [7.3](#73-final-rule-consistency-ec-rule-on-top-of-a-base-rule), followed by `SELECTION=argmax`.

## 9. Figures and GIFs

The figures read the predictions and per-scene CSVs from [section 7](#7-evaluation). They run on CPU.

Scripts that draw camera images need the test (or navtrain) sensor images under `--sensor-path`. Pass:

- the folder `$OPENSCENE_DATA_ROOT/sensor_blobs/test` (navtrain: `.../trainval`); or
- a squashfuse mount of the matching squashfs image.

The defaults name the final model's folders (`--model rl3_b0.005_ep01 --scorer p3_aux_policy_ep03 --ec-folder
rl3_b0.005_ep01_own_ecseq_mix10_n64`). Folders a script needs but cannot find raise `FileNotFoundError` with their name.

**README GIFs** (`assets/readme/*.gif`, `index.md`):

- Four drives of 16 consecutive navtest frames: left turn, right turn, stop-and-go, busy traffic.
- Each frame shows three cameras, a BEV with the 64 candidates of the consistency rule, the plan and the human.
- The drives are chosen by fixed rules: every plan scores ≥ 0.8, at most one drive per log, seed 0.
- Needs the navtest scores of `rl3_b0.005_ep01_own_ecseq_mix10_n64` and the two prediction folders.

```bash
python scripts/visualization/make_readme_gifs.py --sensor-path $OPENSCENE_DATA_ROOT/sensor_blobs/test \
    --out-dir assets/readme   # --window 16 --min-score 0.8 --frame-ms 500 --seed 0
```

**Trajectory figures:**

```bash
SENSORS=$OPENSCENE_DATA_ROOT/sensor_blobs/test
# selection rules side by side (policy, score heads, shortlist, mixture, each with the consistency rule)
python scripts/visualization/plot_qualitative.py --figure rules --sensor-path $SENSORS --out-dir $E/qualitative
# consecutive frames: how the rules' choices change over 0.5 s
python scripts/visualization/plot_qualitative.py --figure consecutive --sensor-path $SENSORS --out-dir $E/qualitative
# one scene through the four training stages
python scripts/visualization/plot_stages.py --sensor-path $SENSORS --out-dir $E/qualitative/stages   # --tokens <t> ...
# navhard two-stage groups (front camera + BEV per stage)
python scripts/visualization/plot_navhard.py --sensor-path $SENSORS --out-dir $E/qualitative/navhard
# a driving-direction-compliance (DDC) penalty explained on one scene
python scripts/visualization/plot_ddc_example.py --token 349606982fb252ae --sensor-path $SENSORS --out $E/qualitative/ddc.png
```

Each folder gets an `index.md` listing the scenes and their scores. The inputs, besides the predictions from [7.2](#72-official-navtest--navhard-scores):

- `plot_qualitative.py` needs the navtest scores of:
  - the model's `argmax`, `shortlist K=256` and `mixture λ 10` rules;
  - the four consistency folders (`--bases argmax shortlist mixture heads`, n 64);
  - stage 2's `score_heads`;
  - `human_agent_non_reactive`.
- `plot_stages.py` needs the stage rows of [7.5](#75-intermediate-stages-and-the-human-reference).

**Input formation and aux maps** (navtrain sensor images):

```bash
python scripts/visualization/plot_input_formation.py --sensor-path $OPENSCENE_DATA_ROOT/sensor_blobs/trainval \
    --tokens 72b2f93b877f5c7c e9bc97fbf494563b          # cameras -> tiles -> model input
python scripts/visualization/plot_aux_maps.py --maps $E/aux_eval/maps_p3_aux_ep05.npz \
    --sensor-path $OPENSCENE_DATA_ROOT/sensor_blobs/trainval --out-dir $E/qualitative/aux
```

**Charts** (no images needed):

```bash
python scripts/visualization/plot_learning_curves.py --out-dir $E/qualitative/learning_curves   # from the .wandb files
python scripts/visualization/plot_stage_scores.py --out $E/qualitative/stage_scores.png
python scripts/visualization/plot_rule_scatter.py --out $E/qualitative/rule_scatter.png
```

`plot_stage_scores.py` and `plot_rule_scatter.py` average over the four pipeline runs: seed 0 and the seed 1–3
replicas. The replicas are named `p3_aux_s{1,2,3}`, `p3_aux_policy_s{1,2,3}` and `rl3_b0.005_pipe_s{1,2,3}`. With
only seed 0, these two scripts lack inputs.

On SLURM, `scripts/visualization/run_qualitative_slurm.sh` mounts the test image and runs `plot_qualitative.py`
(`FIGURES="rules consecutive"`, `OUT_DIR`).

## 10. Model flags used

These are agent-config flags (`++agent.config.<flag>`). Their defaults are in
`navsim/agents/vision_llm_lora/vision_llm_lora_config.py` and
`navsim/planning/script/config/common/agent/vision_llm_lora_agent.yaml`.

| Flag | Stages | Meaning |
|---|---|---|
| `training_phase` | 1 / 3 | 1 = heads, planner queries, ego encoders on a frozen backbone; 3 = + LLM LoRA + vision LoRA |
| `head_type=trajectory_embedding`, `head_hidden_dim=1024`, `num_planner_queries=8` | all | policy head over learned embeddings of the 16,384 codebook trajectories, read from 8 planner-query states |
| `label_temperature=1.0` | all | soft labels softmax(−d/T) over the codebook (distance to the logged trajectory) |
| `trajectory_token_loss_weight` | 1, 3 | imitation loss (soft-label cross-entropy) |
| `expected_distance_loss_weight` | 1, 3 | Σ p_k · ADE_k |
| `pdm_score_loss_weight`, `pdm_total_score_loss_weight` | 1–3 | BCE of the eight predicted sub-scores and of the predicted total, against the codebook scores |
| `aux_bev_semantic_loss_weight`, `aux_drivable_area_loss_weight`, `aux_lane_heading_loss_weight`, `aux_target_cache_path` | 2 | BEV decoder losses on the image tokens, and where their targets are |
| `vision_lora_r=16`, `vision_lora_alpha=32` | 2–4 | vision-tower LoRA (LLM LoRA: r 32, α 64, YAML) |
| `lang_lr_multiplier`, `vision_lr_multiplier`, `traj_lr_multiplier` | 2–4 | learning rate per group, × the base LR 5e-4 |
| `train_policy_head_only=true` | 3 | trains only the policy head; LoRA, sub-score heads and queries frozen |
| `score_weighted_labels=true` | 3 | soft labels weighted by each trajectory's codebook score |
| `rl_loss_weight`, `rl_beta` | 4 | RL-3 objective and its KL weight to the reference policy ([theoretical.md](theoretical.md)) |
| `rl_reference_cache_path`, `rl_reference_head_path` | 4 | the reference cache ([6.4](#64-stage-4-rl-fine-tuning-rl3_b0005)) |

Trainer and run flags:

| Flag | Meaning |
|---|---|
| `checkpoint_monitor` | metric for `checkpoints/best/` and early stopping |
| `early_stopping_patience` | early-stopping patience, in validation passes |
| `trainer.params.val_check_interval` | 0.5 = validate twice per epoch |
| `agent.checkpoint_path` | start checkpoint; loads head, planner, ego and LoRA weights |
| `+ckpt_path=` | resume a run in Lightning |
| `++seed=` | random seed |

## 11. Output layout

```
$NAVSIM_EXP_ROOT/
  training_cache/<log>/<token>/          features, targets, vision_llm_pdm_scores.gz
  codebook_scores_navtrain/<log>.npz     sub-scores of all 16,384 codebook entries per scene
  aux_targets_navtrain/                  aux BEV targets (SLURM: one .sqfs image instead)
  metric_cache_{navtest,navhard_two_stage}/
  <experiment>/<timestamp>/              training run: code/hydra/{config,overrides}.yaml, checkpoints/{epochs,best,merged}
  checkpoint_eval/                       offline evaluation: summary_<run>.csv, heads_<run>.csv
  rl_features/<name>/, rl_reference/<name>/
  predictions/<name>/<split>/            model outputs; EC folders <name>_own_ec[seq]_<base>_n<N>
  pdm_navtest/<score name>/<timestamp>/  official per-scene CSVs (+ _v1_comfort CSVs)
  pdm_navhard_two_stage/<score name>/<timestamp>/
```

## 12. Tests

These run on CPU only, with no data, network access or model weights, and take ~2–3 minutes:

```bash
OMP_NUM_THREADS=4 python -m pytest tests/
```
