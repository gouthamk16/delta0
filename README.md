# delta0

A small vision-language-action policy (inspired from pi0.5), evaluated on RoboCasa365 (MuJoCo). See [docs/design.md](docs/design.md) for the engineering design, contracts, and decisions.

delta0 is the next stage after [LC-ACT](https://github.com/gouthamk16/lc-act). LC-ACT is an 8M-parameter policy trained from scratch on LIBERO. Its 4-model ensemble scores 97.15% at MINERVA's 50-init protocol, close to the 97.45% of MINERVA-9.66M. But LIBERO is nearly solved, and it cannot show what a vision-language backbone adds: generalization to new objects, words and scenes. `research/` holds the pi0 and pi0.5 study that led here.

## Research goal

Find out if a small VLM backbone with a flow-matching action expert generalizes better than a from-scratch policy trained on the same data, on one 8 GB laptop GPU.

The benchmark is [RoboCasa365](https://arxiv.org/abs/2603.04356) ([robocasa/robocasa](https://github.com/robocasa/robocasa)), a MuJoCo-based household manipulation benchmark with seen and unseen generalization splits (Atomic-Seen, Composite-Seen, and Composite-Unseen; MIT code, CC BY 4.0 assets and datasets).

The Windows smoke test passed comfortably on this 8 GB VRAM / 16 GB RAM laptop (MuJoCo + `robosuite 1.5.2` + `robocasa 1.0.1`, `PandaOmron`, 3× `256×256` RGB cameras, 20 Hz control, 12-DoF action space):

- **VRAM & RAM:** `+0.95 GiB` VRAM delta (`>6 GiB` free for the policy), `~1.7–1.9 GB` process RSS, `3–4s` env build + reset.
- **Throughput:** `42.5–43.4` control steps/s (`2.1×` real time) at `256×256` (`36.7–41.2` steps/s at `512×512`).
- **Visualization:** Live MuJoCo Studio Web server (`mujoco>=4.0.1`) streams kitchens without a desktop sim window. (Note: `robocasa` pins `mujoco==3.3.1` for official leaderboard parity.)

### Why RoboCasa365 first, not SO-101 Bench (Isaac Lab)?

The earlier Windows smoke test of [SO-101 Bench](https://arxiv.org/abs/2610.36420) (Isaac Sim 5.1.0 + Isaac Lab 2.3.2, 3 headless episodes with both 640×480 cameras against a zero-VRAM dummy policy) was a **no-go**:

- **VRAM:** Sim alone added `+4.8 GiB` on just 9 pre-spawned objects, peaking at `6,233 / 8,188 MiB` (`<2 GiB` left for a VLM policy, and full validation pre-spawns ~100 objects).
- **RAM & speed:** `14.1 GB` private commit on 16 GB RAM caused heavy paging and `4.8` control steps/s (`~8+ hours` per 135-episode validation run).
- **Windows friction:** Required pre-importing `h5py` (HDF5 DLL collision) and forcing D3D12 headless rendering (Vulkan crash on driver `610.88`).

## What we expect to have

- A pi0.5-style model at a few hundred million parameters:
  - a small pretrained VLM, such as SmolVLM2 or Florence-2;
  - an action expert that attends to the VLM's keys and values and is trained with flow matching;
  - knowledge insulation, so fine-tuning on robot data does not erase the VLM's knowledge.
- An LC-ACT-style baseline trained on the same RoboCasa365 data, for a fair comparison.
- Scores across seen and unseen splits, and a clear answer on whether the VLM helps on the unseen ones.

## Next step

Phase 1 (RoboCasa365 `atomic_seen` subset, `PandaOmron` contract, 30.6 GB JPEG frame cache over 2,311 episodes / 493,658 frames, episode-safe PyTorch data loader, and paired-seed `pretrain`/`target` eval harness) is complete and verified end to end.

Next (Phase 2):

1. Build `delta0/models/lc_act.py`, `delta0/training/train.py`, `delta0/training/checkpoints.py`, and `delta0/sim/policy.py` for the from-scratch LC-ACT-style baseline on RoboCasa365.
2. Establish paired-seed `pretrain` (seen) vs. `target` (unseen) closed-loop baseline scores before adding the small VLM + flow-matching action expert.

After RoboCasa365, evaluate delta0 on SO-101 Bench (Isaac Lab) as a second benchmark, on a GPU with more VRAM than this laptop's 8 GB.
