# delta0 engineering design

<!-- ste-allow: engineering, training, matching, ensembling, sampling, padding, rendering, embedding, learning, scaling, caching, streaming, chunking, weighting, Hugging, tracking, floating, multiprocessing, raytracing, preprocessing -->

| Field | Value |
|---|---|
| Status | Active. It changes with each feature commit. |
| Last change | 2026-12-02, `phase1/data-and-eval` |
| Language standard | ASD-STE100 (Simplified Technical English) |
| Code | `delta0/` at the commit of this file |

This document gives the design of `delta0`. It tells you what each component does, why it has its current design, and how the tests verify it. Each commit that adds or changes a feature also changes this document (refer to [section 10](#10-maintenance)).

Read sections 1 to 4 for an overview. Read section 5 for the design of one component. Sections 8 and 9 give the history of decisions and changes.

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [Terms](#2-terms)
3. [Requirements](#3-requirements)
4. [System overview](#4-system-overview)
5. [Component design](#5-component-design)
6. [Hard problems](#6-hard-problems)
7. [Open questions](#7-open-questions)
8. [Decision log](#8-decision-log)
9. [Change log](#9-change-log)
10. [Maintenance](#10-maintenance)

## 1. Purpose and scope

`delta0` is a research codebase for a small vision-language-action policy in the style of pi0.5. It tests whether a small pretrained VLM backbone with a flow-matching action expert generalizes better than a policy trained from scratch on the same data. All experiments target one Windows laptop with an 8 GB VRAM RTX 4060 GPU and 16 GB system RAM.

The project follows [LC-ACT](https://github.com/gouthamk16/lc-act). LC-ACT reaches 97.15% on LIBERO with 8M parameters and no VLM, so LIBERO has no headroom left to measure visual or language generalization. `delta0` uses [RoboCasa365](https://arxiv.org/abs/2603.04356) on MuJoCo to compare a from-scratch baseline and a VLM-backed policy on seen and unseen kitchen scenes and objects.

**In scope for phase 1 (benchmark subset and data pipeline):**

- Acquisition of the 18 `atomic_seen` tasks from RoboCasa365 (`pretrain` human split, 1,800 demonstrations, ~2.5 GB) and `objs_objaverse` (~2.16 GB) for default `target` evaluation.
- One canonical `PandaOmron` state, camera and action contract shared by `training/` and `sim/`.
- A one-pass 256 px JPEG memmap frame cache built from native RoboCasa365 LeRobot folders, without the `lerobot` package dependency.
- An episode-safe PyTorch data loader with per-task holdout splits and train-only normalization statistics.
- A closed-loop MuJoCo evaluation harness on `split="pretrain"` (seen) and `split="target"` (unseen) with paired seeds and a trivial policy.

**Out of scope for phase 1:**

- Model architectures (`delta0/models/`), training loop (`delta0/training/train.py`) and checkpoints. Those start after phase 1 passes verification.
- Option 3 scale-up (`target` human 500 demos per task, `composite_seen`, `composite_unseen`, or MimicGen data). Phase 1 keeps the format compatible with Option 3.
- Real robot hardware control and Isaac Lab / SO-101 Bench support.

## 2. Terms

Each term has only one definition in this document.

| Term | Definition |
|---|---|
| RoboCasa365 | A MuJoCo household manipulation benchmark (`robocasa` 1.0.1 on `robosuite` 1.5.2) with `pretrain` and `target` kitchen splits. |
| `PandaOmron` | The default RoboCasa365 mobile manipulator: a 7-DoF Franka arm, parallel gripper and mobile base with 12 action dimensions and 16 state dimensions. |
| Task | One registered RoboCasa365 environment class, such as `PickPlaceCounterToCabinet`. Phase 1 uses the 18 `atomic_seen` tasks. |
| Instruction | One natural-language goal string for an episode, read from `meta/tasks.jsonl` or `env.get_ep_meta()["lang"]`. |
| Split | A RoboCasa365 environment partition: `pretrain` (seen kitchens and objects) or `target` (10 held-out kitchen styles, layouts and unseen object instances). |
| Episode | One human demonstration in a dataset or one closed-loop rollout in the simulator. |
| Row | One control step of one episode in the frame cache. RoboCasa365 runs 20 control steps per second (20 Hz). |
| Frame | The three `256x256` top-down RGB uint8 camera images (`agentview_left`, `agentview_right`, `eye_in_hand`) and the 16-D robot state at one row. |
| History | The sequence of `n_obs` frames that a policy reads for one prediction, oldest first, spaced by `obs_stride` rows. |
| Chunk | A sequence of `H` actions predicted from one history. Each action has 12 float32 values in `[-1, 1]`. |
| `H` | The number of actions in one chunk (`HORIZON`, default 16). |
| Frame cache | The local disk store of packed q95 JPEG blobs (`<cam>.jpg.bin`), offset arrays (`<cam>.jpg.offsets.npy`), `state.npy`, `action.npy`, index arrays, `tasks.json` and `meta.json`. |
| Holdout | The last 10% of the episodes of each task, kept out of the train split and out of normalization statistics. |
| Modality order | The 16-D state slice order and 12-D action slice order defined in `PandaOmron_modality.json` (LeRobot dataset order). |
| Env order | The 12-D action vector order accepted by `robosuite` `env.step(action)`. |
| Paired seeds | Identical `(task, split, seed)` rollout tuples used to compare two policies without layout variance. |

## 3. Requirements

| Id | Requirement | Verification | Status |
|---|---|---|---|
| REQ-1 | `delta0` runs headless RoboCasa365 evaluation within 8 GB VRAM and 16 GB RAM, with at least 5 GB VRAM free for a policy. | Smoke test measured +0.95 GiB VRAM delta, 1.6-1.9 GB RSS, 42.5-43.4 steps/s at `256x256`. | Met |
| REQ-2 | Action conversion between modality order and env order is an exact bijection. | `test_action_round_trip_matches_modality_json`, `test_action_conversion_supports_batched_arrays` | Met |
| REQ-3 | Live environment images match cached video frame orientation (top-down RGB uint8, `256x256`). | `test_extract_images_flips_and_is_contiguous`, `test_env_wrapper_flips_opengl_images_to_top_down` | Met |
| REQ-4 | No holdout episode appears in the train split, and every task has at least one holdout episode. | `test_split_by_task_isolates_episodes` | Met |
| REQ-5 | History windows never cross an episode start, and action chunks never cross an episode end. | `test_history_and_chunk_clamp_to_episode_bounds` | Met |
| REQ-6 | Normalization statistics use train rows only, and standard deviations clamp at `1e-6` or higher. | `test_std_is_clamped_away_from_zero`, `test_load_cached_excludes_val_from_stats` | Met |
| REQ-7 | The cache builder verifies `modality.json` and frame counts on every task and refuses partial or mismatched datasets. | `test_cache_rejects_modality_mismatch`, `test_cache_rejects_missing_frames` | Met |
| REQ-8 | The cache builder runs without `lerobot`, `robocasa` or `mujoco` imports and writes no uncompressed `.u8` intermediate file. | `test_cache_build_streams_direct_to_jpeg`, `test_cache_resolves_standard_robocasa_tree_and_rejects_ambiguous` | Met |
| REQ-9 | Paired-seed evaluation on `pretrain` and `target` produces order-independent layout resets and grep-friendly result lines. | `test_eval_runs_paired_seeds_and_reports_rates`, `test_reset_seed_is_order_independent` | Met |
| REQ-10 | One downloaded LeRobot episode replays via its bundled `extras/` state to task success and matches frame 0 state and image orientation. | `test_live_demo_replay_matches_cached_episode` | Met |

## 4. System overview

`delta0` has two paths that share one contract. The offline path builds a JPEG frame cache for PyTorch training. The online path wraps MuJoCo RoboCasa365 for closed-loop evaluation.

```mermaid
flowchart LR
    raw["RoboCasa365 Box tars<br/>18 atomic_seen tasks"] --> cache["delta0.training.cache<br/>Parquet + PyAV to JPEG"]
    cache --> store["Frame cache on disk<br/>jpg.bin + npy + json"]
    store --> loader["delta0.training.data_loader<br/>CachedRoboCasa + splits"]
    contract["delta0.shared.contract<br/>16-D state, 12-D action, 3 cams"] --> cache
    contract --> env["delta0.sim.env<br/>RoboCasaEnv wrapper"]
    norm["delta0.shared.normalize<br/>NormStats"] --> loader
    norm --> eval["delta0.sim.eval<br/>Paired-seed runner"]
    loader --> train["delta0.training.train<br/>Planned"]
    train --> eval
    env --> eval
    classDef planned fill:#fff3cd,stroke:#856404,color:#533f03
    class cache,loader,contract,norm,env,eval,train planned
```

| Component | Module | Status | Section |
|---|---|---|---|
| Shared contract | `delta0/shared/contract.py` | Implemented | [5.1](#51-shared-contract) |
| Normalization | `delta0/shared/normalize.py` | Implemented | [5.2](#52-normalization) |
| Frame cache builder | `delta0/training/cache.py` | Implemented | [5.3](#53-frame-cache-builder) |
| Data loader | `delta0/training/data_loader.py` | Implemented | [5.4](#54-data-loader) |
| Sim wrapper and eval | `delta0/sim/env.py`, `delta0/sim/eval.py` | Implemented | [5.5](#55-sim-wrapper-and-eval) |
| Models and train loop | `delta0/models/`, `delta0/training/train.py` | Planned | [5.6](#56-planned-components) |

## 5. Component design

Each subsection has the same parts: function, interface, design, rationale, limits and verification.

### 5.1 Shared contract

**Function:** Defines the canonical `PandaOmron` task list, camera keys, 16-D state layout, and 12-D action conversion between modality order and env order. Both `training/` and `sim/` import this module so train and eval never diverge.

**Interface:**

```python
ATOMIC_SEEN_TASKS: tuple[str, ...]  # 18 official RoboCasa365 atomic_seen tasks
CAMERAS: dict[str, str]  # short name -> LeRobot video key
IMAGE_SIZE: int = 256  # native RoboCasa365 RGB height and width
CONTROL_HZ: int = 20  # RoboCasa365 control frequency
STATE_DIM: int = 16  # PandaOmron modality state dimension
ACTION_DIM: int = 12  # PandaOmron action dimension
HORIZON: int = 16  # default action chunk length
CONTROL_MODE_SLICE: slice = slice(4, 5)  # binary base-mode dim in modality order
GRIPPER_SLICE: slice = slice(11, 12)  # binary gripper dim in modality order

def extract_state(raw_obs: dict[str, np.ndarray]) -> np.ndarray: ...
def extract_images(raw_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...
def modality_action_to_env(action: np.ndarray) -> np.ndarray: ...
def env_action_to_modality(action: np.ndarray) -> np.ndarray: ...
def validate_modality(modality: dict) -> None: ...
```

**Design:**

1. `CAMERAS` maps short cache names to LeRobot video keys and `robosuite` observation keys:
   - `agentview_left` -> `observation.images.robot0_agentview_left` / `robot0_agentview_left_image`
   - `agentview_right` -> `observation.images.robot0_agentview_right` / `robot0_agentview_right_image`
   - `eye_in_hand` -> `observation.images.robot0_eye_in_hand` / `robot0_eye_in_hand_image`
2. `extract_state` concatenates five `robosuite` keys in `PandaOmron_modality.json` order as float32 `(16,)`. The slices are `robot0_base_pos[0:3]`, `robot0_base_quat[3:7]`, `robot0_base_to_eef_pos[7:10]`, `robot0_base_to_eef_quat[10:14]` and `robot0_gripper_qpos[14:16]`.
3. `extract_images` flips each `robosuite` OpenGL `(256, 256, 3)` array vertically (`np.ascontiguousarray(img[::-1])`) to top-down RGB uint8. This matches `RoboCasaGymEnv.get_basic_observation`.
4. `modality_action_to_env` permutes LeRobot modality order into `robosuite` `env.step` order. Modality order is `base_motion[0:4]`, `control_mode[4:5]`, `eef_pos[5:8]`, `eef_rot[8:11]` and `gripper[11:12]`. Env order is `eef_pos[0:3]`, `eef_rot[3:6]`, `gripper[6:7]`, `base_motion[7:11]` and `control_mode[11:12]`. `env_action_to_modality` applies the inverse permutation.
5. `validate_modality` checks that a dataset `meta/modality.json` matches these exact slices before cache ingest.

**Rationale:**

- RoboCasa365 reorders actions during HDF5-to-LeRobot conversion (`lerobot_utils.py`). One shared permutation module prevents silent train-vs-eval axis swaps (D-4).
- Native `256x256` matches the published RoboCasa365 videos and supports both LC-ACT and small VLM vision encoders without re-caching (D-5).

**Limits:** Supports `PandaOmron` only. Other RoboCasa robots (such as GR1 or G1) have different state and action dimensions and require their own contract.

**Verification:**

| Test | What it shows |
|---|---|
| `test_action_round_trip_matches_modality_json` | `modality_action_to_env` and `env_action_to_modality` are exact inverses and match `PandaOmron_modality.json`. |
| `test_extract_state_matches_modality_slices` | `extract_state` packs all five `robosuite` keys into the exact 16-D slice offsets. |
| `test_validate_modality_rejects_drift` | Any changed slice offset in `modality.json` raises `ValueError`. |

### 5.2 Normalization

**Function:** Computes, stores and applies per-dimension statistics for the 16-D robot state and 12-D action chunks.

**Interface:**

```python
@dataclasses.dataclass
class NormStats:
    state_mean: torch.Tensor   # (16,) float32
    state_std: torch.Tensor    # (16,) float32, clamped >= 1e-6
    state_q01: torch.Tensor    # (16,) float32
    state_q99: torch.Tensor    # (16,) float32
    action_mean: torch.Tensor  # (12,) float32
    action_std: torch.Tensor   # (12,) float32, clamped >= 1e-6
    action_q01: torch.Tensor   # (12,) float32
    action_q99: torch.Tensor   # (12,) float32

    @classmethod
    def from_tensors(cls, state: torch.Tensor, action: torch.Tensor) -> "NormStats": ...
    @classmethod
    def from_dict(cls, data: dict[str, torch.Tensor]) -> "NormStats": ...
    def to_dict(self) -> dict[str, torch.Tensor]: ...
    def to(self, device: torch.device) -> "NormStats": ...
    def normalize_state(self, state: torch.Tensor) -> torch.Tensor: ...
    def normalize_state_quantile(self, state: torch.Tensor) -> torch.Tensor: ...
    def normalize_action(self, action: torch.Tensor) -> torch.Tensor: ...
    def unnormalize_action(self, action: torch.Tensor) -> torch.Tensor: ...
    def normalize_action_quantile(self, action: torch.Tensor) -> torch.Tensor: ...
    def unnormalize_action_quantile(self, action: torch.Tensor) -> torch.Tensor: ...
```

**Design:**

1. `from_tensors` computes mean, population standard deviation (`unbiased=False`, floored at `1e-6`), and `0.01` / `0.99` quantiles over every axis except the last.
2. Z-score methods (`normalize_state`, `normalize_action`, `unnormalize_action`) match `lc_act.shared.normalize.NormStats` for the LC-ACT baseline.
3. Quantile methods map `[q01, q99]` to `[-1, 1]` with the denominator floored at `1e-6`, to match pi0 / pi0.5 flow-matching scaling.
4. `NormStats` normalizes all 16 state dimensions and all 12 action dimensions uniformly. Future models or losses can handle `CONTROL_MODE_SLICE` and `GRIPPER_SLICE` separately and keep the checkpoint schema fixed.
5. `to_dict` and `from_dict` convert to CPU tensors so checkpoints embed stats directly.

**Rationale:**

- `NormStats` holds both z-score and `q01`/`q99` statistics, so the LC-ACT baseline and the future pi0.5-style policy share one class without schema churn (D-6).
- A `1e-6` floor on standard deviation and quantile span prevents `NaN` values on constant dimensions such as fixed torso height or inactive `control_mode`.

**Limits:** Does not clip extreme outliers outside `[-1, 1]` during quantile normalization unless a caller adds an explicit clamp.

**Verification:**

| Test | What it shows |
|---|---|
| `test_std_is_clamped_away_from_zero` | Constant state or action dimensions stay finite after normalization. |
| `test_zscore_and_quantile_round_trip` | `unnormalize(normalize(x))` recovers `x` within `1e-5`. |
| `test_dict_round_trip_preserves_values` | `from_dict(stats.to_dict())` preserves every tensor exactly. |

### 5.3 Frame cache builder

**Function:** Reads downloaded RoboCasa365 LeRobot task directories and packs all episodes into one flat, fast-read JPEG memmap cache on local disk.

**Interface:**

```python
@dataclasses.dataclass(frozen=True)
class CacheConfig:
    datasets_root: pathlib.Path   # root of RoboCasa datasets (v1.0/...)
    out: pathlib.Path             # output frame cache directory
    tasks: tuple[str, ...] = _contract.ATOMIC_SEEN_TASKS
    split: str = "pretrain"       # RoboCasa split: pretrain or target
    source: str = "human"         # dataset source: human or mg
    quality: int = 95             # JPEG quality (1-100)
    workers: int = 6              # parallel video decode processes

def build_cache(cfg: CacheConfig) -> pathlib.Path: ...
```

Entry point: `python -m delta0.training.cache` (parsed with `tyro`).

**Design:**

1. Resolve each task directory on the local filesystem under `datasets_root`, with no `robocasa` or `mujoco` imports. Match either the RoboCasa tree (`v1.0/<split>/*/<TaskName>/*/lerobot` for `human`, or `v1.0/<split>/*/<TaskName>/*/mg/**/lerobot` for `mg`) or a direct `<datasets_root>/<TaskName>/lerobot` layout for synthetic tests. Fail fast if zero or more than one directory matches.
2. Validate `meta/modality.json` in every task directory with `_contract.validate_modality`.
3. Read all Parquet files (`data/chunk-*/*.parquet`) with `pyarrow.parquet` and sort rows by `(episode_index, frame_index)`.
4. Concatenate rows across tasks with global `episode_index`, `task_index` (0..17) and `instruction_index`. Write `tasks.json` and `instructions.json`.
5. Write `state.npy` `(N, 16)` float32, `action.npy` `(N, 12)` float32, and int64 index arrays (`episode_index.npy`, `task_index.npy`, `instruction_index.npy`, `frame_index.npy`).
6. Decode every episode H.264 MP4 per camera with `av` in a bounded thread pool. Encode each `256x256` RGB frame to q95 JPEG with `Pillow`.
7. Append JPEG bytes in global row order into `<cam>.jpg.bin`. Write int64 byte offsets `(N + 1,)` to `<cam>.jpg.offsets.npy`.
8. Check that the decoded frame count equals `N` for every camera. Write `meta.json` last as the atomic completion marker.

**Rationale:**

- Follows the JPEG memmap design from `lc_act/training/cache.py`. It keeps random-access DataLoader reads fast on Windows without H.264 seek stalls (D-3).
- Direct MP4-to-JPEG conversion avoids the raw `.u8` intermediate file of `lc-act` (~97 GB for 493,658 frames × 3 cameras × `256x256`). Total Option 1 cache size on disk is 30.6 GB across 2,311 episodes (D-5).
- Pure filesystem resolution plus `pyarrow` and `av` keeps `delta0.training` completely independent of `lerobot`, `robocasa` and `mujoco` (D-3).

**Limits:** Requires downloaded RoboCasa365 LeRobot folders on disk before build. A rebuild after new tasks join the set writes a new cache directory instead of an in-place edit.

**Verification:**

| Test | What it shows |
|---|---|
| `test_cache_build_streams_direct_to_jpeg` | Synthetic two-task LeRobot fixture builds a valid cache with no `.u8` file and exact table alignment. |
| `test_cache_rejects_modality_mismatch` | Altered `modality.json` causes `build_cache` to fail before write. |
| `test_cache_rejects_missing_frames` | Truncated MP4 raises `RuntimeError` and does not write `meta.json`. |

### 5.4 Data loader

**Function:** Serves episode-safe observation histories, action chunks and instructions from the frame cache as PyTorch `Sample` and `Batch` objects.

**Interface:**

```python
@dataclasses.dataclass
class Sample:
    """One row: (t, h, w, 3) uint8 images per camera, (t, 16) state, (horizon, 12) action, instruction."""
    agentview_left: torch.Tensor
    agentview_right: torch.Tensor
    eye_in_hand: torch.Tensor
    state: torch.Tensor
    action: torch.Tensor
    instruction: str
    task_name: str

@dataclasses.dataclass
class Batch:
    agentview_left: torch.Tensor
    agentview_right: torch.Tensor
    eye_in_hand: torch.Tensor
    state: torch.Tensor
    action: torch.Tensor
    instructions: list[str]
    task_names: list[str]

    def to(self, device: torch.device) -> "Batch": ...

def collate(samples: list[Sample]) -> Batch: ...
def episode_bounds(episode: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
def split_by_task(episode: np.ndarray, task: np.ndarray, val_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]: ...
def load_cached(
    root: pathlib.Path,
    *,
    tasks: tuple[str, ...] | None = None,
    n_obs: int = 1,
    obs_stride: int = 1,
    horizon: int = _contract.HORIZON,
    holdout: bool = True,
    val_stride: int = 8,
    state_norm: typing.Literal["zscore", "quantile", "none"] = "zscore",
    action_norm: typing.Literal["zscore", "quantile", "none"] = "zscore",
) -> tuple[CachedRoboCasa, CachedRoboCasa | None, _normalize.NormStats, list[str]]: ...
```

**Design:**

1. `load_cached` verifies `meta.json` and loads `tasks.json`, `instructions.json`, `task_index.npy`, `episode_index.npy`, `state.npy` and `action.npy`.
2. Optional `tasks` filter selects a subset of cached tasks for quick ablations without a cache rebuild. `load_cached` returns `(train_ds, val_ds, stats, task_names)` where `task_names` is the ordered active task list.
3. When `holdout=True`, `split_by_task` reserves the last `max(1, round(num_episodes * val_frac))` episodes of every task for validation and leaves the rest for training.
4. `NormStats.from_tensors` runs strictly on train rows and train action chunks clamped to each episode end with `episode_bounds`.
5. `CachedRoboCasa.__getitem__` computes `history = np.maximum(row + obs_stride * np.arange(-(n_obs - 1), 1), first[row])` and `chunk = np.minimum(np.arange(row, row + horizon), last[row])`.
6. `CachedRoboCasa.__getitem__` applies `state_norm` and `action_norm` (`"zscore"`, `"quantile"`, or `"none"`) with the train `NormStats`. It returns raw tensors when a mode is `"none"` or `stats` is `None`.
7. Each worker lazily opens `<cam>.jpg.bin` as a read-only `np.memmap` and decodes frames with `torchvision.io.decode_jpeg`.
8. Validation dataset subsamples every `val_stride`-th row across held-out episodes to keep validation passes fast.

**Rationale:**

- Matches `lc_act/training/data_loader.py` closely so future training loops and tests stay familiar and simple.
- Explicit `state_norm` and `action_norm` modes prevent silent double-normalization between the data loader and training loops.
- Lazy per-worker `np.memmap` avoids serialization of open file handles under Windows `spawn` multiprocessing.
- Separate `task_name` and `instruction` fields preserve exact object names and spatial phrases from RoboCasa365 demonstrations.

**Limits:** Keeps `state.npy` and `action.npy` in RAM (~30 MB for Option 1, ~150 MB for Option 3). Assumes rows of each episode are contiguous in the cache (enforced by `cache.py`).

**Verification:**

| Test | What it shows |
|---|---|
| `test_split_by_task_isolates_episodes` | Zero overlap between train and val episode IDs, and every task appears in val. |
| `test_history_and_chunk_clamp_to_episode_bounds` | Start-of-episode history repeats frame 0; end-of-episode chunk repeats the final action. |
| `test_load_cached_excludes_val_from_stats` | Altered val states or actions do not change returned `NormStats`. |
| `test_load_cached_applies_norm_modes` | `"zscore"`, `"quantile"`, and `"none"` produce exact expected `state` and `action` tensors. |
| `test_cached_dataset_shapes_and_collate` | Batch tensors have exact shapes `(b, t, 256, 256, 3)`, `(b, t, 16)`, `(b, H, 12)`. |

### 5.5 Sim wrapper and eval

**Function:** Wraps RoboCasa365 MuJoCo environments with the shared contract and runs paired-seed closed-loop rollouts for any policy that satisfies the `Policy` protocol.

**Interface:**

```python
@dataclasses.dataclass(frozen=True)
class Observation:
    agentview_left: np.ndarray   # (256, 256, 3) uint8 top-down RGB
    agentview_right: np.ndarray  # (256, 256, 3) uint8 top-down RGB
    eye_in_hand: np.ndarray      # (256, 256, 3) uint8 top-down RGB
    state: np.ndarray            # (16,) float32 modality order
    instruction: str

class Policy(typing.Protocol):
    def reset(self, instruction: str) -> None: ...
    def act(self, obs: Observation) -> np.ndarray: ...  # (12,) float32 modality order

class RoboCasaEnv:
    def reset(self, *, seed: int | None = None) -> Observation: ...
    def step(self, modality_action: np.ndarray) -> tuple[Observation, bool, bool]: ...
    def close(self) -> None: ...

@dataclasses.dataclass(frozen=True)
class EvalConfig:
    tasks: tuple[str, ...] = _contract.ATOMIC_SEEN_TASKS
    splits: tuple[str, ...] = ("pretrain", "target")
    episodes_per_task: int = 10   # paired seeds 0..episodes_per_task-1
    seed_offset: int = 0
    max_steps: int | None = None  # override per-task horizon when set (for quick smoke runs)
    obj_registries: tuple[str, ...] = ("objaverse", "lightwheel")
    policy: str = "zero"          # trivial policy for pipeline check; later checkpoint path

def run_eval(cfg: EvalConfig, policy: Policy) -> dict[str, float]: ...
```

Entry point: `python -m delta0.sim.eval` (parsed with `tyro`).

**Design:**

1. `RoboCasaEnv` calls `create_env` with `robots="PandaOmron"`, `camera_widths=256`, `camera_heights=256`, `render_onscreen=False`, `split` and `obj_registries`.
2. `reset(seed=...)` sets `self._env.rng = np.random.default_rng(seed)` before `self._env.reset()` so every `(task, split, seed)` layout is order-independent. It returns an `Observation` built with `_contract.extract_images` and `_contract.extract_state`, plus `instruction = env.get_ep_meta()["lang"]`.
3. `step(modality_action)` converts the 12-D action with `_contract.modality_action_to_env`, clips to `[-1, 1]`, steps MuJoCo, and returns `(obs, success, done)`.
4. `run_eval` creates one `RoboCasaEnv` per `(split, task)` pair, loops `seed in range(seed_offset, seed_offset + episodes_per_task)` with `env.reset(seed=seed)`, and closes the env in a `finally` block. Each episode uses `get_task_horizon(task)` unless `max_steps` overrides it.
5. `run_eval` calls `policy.act(obs)` at every control step and expects one `(12,)` action. Each policy owns its observation history buffer, open-loop chunk queue (`exec_steps`) and optional temporal ensembling. The episode stops early if `env._check_success()` returns `True`.
6. The runner prints one grep-friendly line per `(split, task)`: `EVAL split=... task=... success=k/n rate=... steps=... wall_s=...`. It also prints the mean rate per split.
7. `ZeroPolicy` returns zero actions `(12,)` in modality order. Thus `python -m delta0.sim.eval` verifies the harness end to end before any model exists.
8. Phase 1 sign-off replays one downloaded LeRobot episode from its bundled `extras/episode_000000/` files (`model.xml.gz`, `ep_meta.json`, `states.npz`) through `RoboCasaEnv` and `_contract.modality_action_to_env`. It checks frame 0 state and image alignment and confirms that open-loop action replay reaches task success.

**Rationale:**

- Paired seeds across `split="pretrain"` and `split="target"` isolate the seen-vs-unseen generalization gap cleanly (D-1, D-2).
- One `RoboCasaEnv` per `(split, task)` with `reset(seed=...)` creates 36 envs instead of 360 and keeps each seed strictly order-independent.
- Per-step `policy.act(obs) -> (12,)` matches `lc_act/sim/policy.py`, feeds intermediate frames to history-based policies (`n_obs > 1`), and lets `delta0.sim.policy` run temporal ensembling without changes to `eval.py`.
- Replay of a bundled `extras/` episode proves action permutation, image orientation and MuJoCo physics end to end with no extra HDF5 downloads.

**Limits:** Requires `robocasa` and `robosuite` with `tex`, `tex_generative`, `fixtures_lw`, `objs_lw` and `objs_objaverse` assets.

**Verification:**

| Test | What it shows |
|---|---|
| `test_env_wrapper_flips_opengl_images_to_top_down` | Mock `robosuite` obs flips vertically and maps state to 16-D modality order. |
| `test_eval_runs_paired_seeds_and_reports_rates` | Mock env verifies exact seed pairs, per-step policy calls, early stop on success and summary rates. |
| `test_reset_seed_is_order_independent` | Marked sim: a reset with seed 5 after seed 1 matches a fresh env reset with seed 5. |
| `test_eval_live_smoke_zero_policy` | Marked sim: runs 1 short episode on real `PickPlaceCounterToCabinet` (`pretrain` and `target`) cleanly. |
| `test_live_demo_replay_matches_cached_episode` | Marked sim: replays one downloaded episode from `extras/` and confirms frame 0 match and task success. |

### 5.6 Planned components

These components are not in the code yet. Each section will get the full set of parts when that component lands.

- **`delta0.models.lc_act`:** An LC-ACT-style from-scratch baseline adapted to 3 cameras, 16-D state and 12-D actions. It trains on the same RoboCasa365 cache for a fair comparison.
- **`delta0.models.vla`:** A pi0.5-style policy with a small pretrained VLM (SmolVLM2 or Florence-2), a flow-matching action expert over VLM keys and values, and knowledge insulation.
- **`delta0.training.train` and `delta0.training.checkpoints`:** Training loop with gradient accumulation and bf16 mixed precision for 8 GB VRAM, plus checkpoint payloads that embed `NormStats` and config.
- **`delta0.sim.policy`:** Closed-loop inference wrapper for action chunk execution and optional temporal ensembling across replans.

## 6. Hard problems

### 6.1 Shared 8 GB VRAM and 16 GB RAM budget on Windows

**Problem:** One laptop GPU (8 GB VRAM, ~1.1–1.5 GB used by Windows desktop) and 16 GB RAM must host both training and closed-loop simulation. Isaac Lab / SO-101 Bench used +4.8 GiB VRAM and 14.1 GB private commit for the simulator alone, with `<2 GiB` VRAM free and 4.8 steps/s.

**Fix:** Switch to MuJoCo + RoboCasa365 (+0.95 GiB VRAM, 1.7 GB RSS, 43 steps/s). Stream H.264 demos directly into a packed q95 JPEG memmap cache (30.6 GB on disk, no 97 GB raw temp file).

**Estimate:** During closed-loop eval, MuJoCo leaves >6 GiB VRAM free, which fits a ~300–500M bf16 VLM + action expert (~1.5–2.5 GiB).

**Trade-off:** MuJoCo classic OpenGL rendering is less photorealistic than Isaac Sim RTX raytracing, and RoboCasa365 lacks a real SO-101 arm digital twin.

### 6.2 MuJoCo 4.0.1 vs RoboCasa 3.3.1 pin

**Problem:** `mujoco.studio` (WebViewer) ships in `mujoco>=4.0.1`, whereas `robocasa==1.0.1` asserts `mujoco.__version__ == "3.3.1"` and `robosuite` calls the MuJoCo 3.x `mj_fullM(m, dst, d.qM)` signature. `python -O -m pytest` cannot bypass the `robocasa` assert safely because `-O` disables plain `assert` statements.

**Fix:** Pin `mujoco==3.3.1` in the main `delta0/.venv` for all training, evaluation and `pytest` runs (zero version patches, exact RoboCasa365 parity). Run `studio/` in a separate `mujoco==4.0.1` environment only when you inspect scenes in WebViewer.

**Trade-off:** Interactive Studio Web visualization uses a separate virtual environment (or `uv run --with mujoco==4.0.1`) instead of `delta0/.venv`.

### 6.3 Train vs eval observation and action alignment

**Problem:** The RoboCasa365 LeRobot Parquet files permute the 12-D action vector (`base_motion` first vs `eef_pos` first in `robosuite`). Raw `robosuite` OpenGL also renders upside-down while cached MP4 frames are top-down. Any mismatch silently produces 0% closed-loop success even at low val loss.

**Fix:** Put all permutations, slice offsets and image flips in `delta0.shared.contract`. Validate `meta/modality.json` on every dataset during cache build. Replay one downloaded episode from its bundled `extras/` state to confirm frame 0 match and task success.

**Trade-off:** Hard-coded `PandaOmron` slices reject other robots until explicit contracts exist for them.

## 7. Open questions

| Question | Effect |
|---|---|
| Which small VLM backbone (SmolVLM2-256M/500M, Florence-2-base, or Qwen2.5-VL-3B quantized) fits best within 8 GB VRAM training? | Sets `delta0/models/vla.py` architecture, image preprocessing and batch size. |
| Do RoboCasa365 `pretrain` human demos rely on `objs_objaverse` only, or also `objs_aigen` during `split="pretrain"` / `split="target"` eval? | Determines whether we must download `objs_aigen` (5.77 GB) alongside `objs_objaverse` (2.16 GB). |
| Should Phase 2 policies treat discrete action dimensions (`gripper_close`, `control_mode`) with binary heads or continuous regression? | Affects gripper and base-mode control accuracy on both LC-ACT and VLM policies, while `NormStats` stays fixed. |

## 8. Decision log

| Id | Decision | Reason | Rejected alternative | PR |
|---|---|---|---|---|
| D-1 | Use RoboCasa365 on MuJoCo as the benchmark instead of SO-101 Bench on Isaac Lab. | Smoke test on RTX 4060 8 GB / 16 GB RAM: SO-101 Bench took +4.8 GiB VRAM, 14.1 GB RAM commit and 4.8 steps/s (~8 h/val). RoboCasa365 took +0.95 GiB VRAM, 1.7 GB RSS and 43 steps/s. | Keep SO-101 Bench locally or rent cloud GPUs for every eval; rejected as too slow and costly for closed-loop iteration. | smoke test |
| D-2 | Start with Option 1: 18 `atomic_seen` tasks on `pretrain` human (2,311 demos, 493,658 frames), eval on `pretrain` vs `target`. Scale to Option 3 later. | Fits 8 GB VRAM and ~143 GB free disk. Measures a clean seen-vs-unseen kitchen and object gap across 18 skills. | 6-task subset (too narrow for VLM priors); full `target_atomic_seen` 9,000 demos upfront (~5x heavier before pipeline verification). | `phase1` |
| D-3 | Use an LC-ACT-style JPEG memmap cache built directly from RoboCasa LeRobot Parquet + MP4 with `pyarrow` and `av`, with no `lerobot` package dependency. | Proven fast random-access I/O on Windows without H.264 seek stalls, and avoids `lerobot==0.3.3` dependency conflicts with modern VLM stacks. | `gouthamk16/plitzer` (text tokens only, no images or episode bounds); `LeRobotDataset` wrapper (old pins and slow Windows video decode); raw HDF5/Zarr store (too large on disk). | `phase1` |
| D-4 | Put all state/action permutations and image flips in `delta0.shared.contract` and validate `modality.json` at cache time. | RoboCasa365 LeRobot action order differs from `robosuite` `env.step` order, and OpenGL renders upside-down. | Separate ad-hoc conversions in loader and eval; rejected due to high risk of silent train/eval mismatch. | `phase1` |
| D-5 | Encode MP4 frames directly to q95 JPEG at native `256x256` with Pillow in a bounded thread pool, with no raw `.u8` intermediate file. | Keeps Option 1 cache at 30.6 GB (avoids ~97 GB temp file) and avoids multi-process CUDA torch RAM stalls on 16 GB Windows. | Two-pass `.u8` + `pack` as in LC-ACT; 6-worker `spawn` pool with `torchvision.io.encode_jpeg` (stalled on 16 GB Windows). | `phase1` |
| D-6 | Store both z-score (`mean`/`std`) and quantile (`q01`/`q99`) stats in `NormStats`. | Lets LC-ACT (z-score) and pi0.5-style flow matching (quantile) share one checkpoint schema. | Z-score only; would force a checkpoint schema break when the VLM policy lands. | `phase1` |
| D-7 | Pin `mujoco==3.3.1` in `delta0/.venv` and keep `studio/` isolated on `mujoco==4.0.1`. | Exact RoboCasa365 physics parity and normal `pytest` with `assert` active. | Stay on `mujoco==4.0.1` in `delta0/.venv` with local patches in `robocasa`. | `phase1` |

## 9. Change log

| Date | PR | Change |
|---|---|---|
| 2026-11-27 | `f78ac3e` | Add project setup, `README.md`, `CLAUDE.md`, `pyproject.toml` and pi0 / pi0.5 study notes. |
| 2026-12-01 | — | Add `GEMINI.md`, update `README.md` with smoke-test verdicts, and create `docs/design.md` for phase 1. |
| 2026-12-01 | `phase1` | Implement `delta0.shared.contract`, pin `mujoco==3.3.1`, and update project docs. |
| 2026-12-01 | `phase1` | Implement `delta0.shared.normalize` with z-score and quantile statistics. |
| 2026-12-01 | `phase1` | Implement `delta0.training.cache` direct H.264-to-JPEG memmap cache builder. |
| 2026-12-01 | `phase1` | Implement `delta0.training.data_loader` with per-task splits and episode bounds. |
| 2026-12-01 | `phase1` | Implement `delta0.sim.env` wrapper and `delta0.sim.eval` paired-seed runner. |
| 2026-12-02 | `phase1` | Acquire 18 `atomic_seen` tasks and `objs_objaverse`, build 30.6 GB cache (2,311 episodes, 493,658 frames), and pass all 25 unit and live sim tests. |

## 10. Maintenance

Each commit that adds or changes a feature, a design or an interface must also change this document. Do these steps in the same commit:

1. Change the status table in section 4.
2. Change or add the component section in section 5. Keep the six parts.
3. Change the status of each requirement that the commit affects (section 3).
4. Add each new decision to section 8, with the rejected alternative.
5. Add one line to section 9.
6. Change the "Last change" field at the top.

Write in ASD-STE100:

- Write one topic in each paragraph, with six sentences or fewer.
- Write sentences with 20 words or fewer for instructions, and 25 words or fewer for descriptions.
- Use the active voice and simple tenses.
- Use each word with only one definition. Section 2 defines the terms.
- Write instructions as commands, with one instruction in each sentence.
- Code names, such as `CachedRoboCasa`, are technical names. You can use them as they are.
