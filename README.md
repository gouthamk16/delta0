# delta0

A small vision-language-action policy (inspired from pi0.5), for the SO-101 arm.

delta0 is the next stage after [LC-ACT](https://github.com/gouthamk16/lc-act). LC-ACT is an 8M-parameter policy trained from scratch on LIBERO. Its 4-model ensemble scores 97.15% at MINERVA's 50-init protocol, close to the 97.45% of MINERVA-9.66M. But LIBERO is nearly solved, and it cannot show what a vision-language backbone adds: generalization to new objects, words and scenes. `research/` holds the pi0 and pi0.5 study that led here.

## Research goal

Find out if a small VLM backbone with a flow-matching action expert generalizes better than a from-scratch policy trained on the same data, on one 8 GB laptop GPU.

The benchmark is [SO-101 Bench](https://arxiv.org/abs/2610.36420), an Isaac Lab digital twin of a real SO-101 setup:

- Four tasks: bin, next-to, between and move-to-boundary.
- Test splits with seen objects, unseen objects of a seen class, and unseen classes.
- Sim rankings that matched the real arm in the paper (5 policies, Spearman 1.00). Sim success rates were 9–31 points higher than real.
- Wide headroom: the best learned policy scores 61.4% and pi0.5 41.0%.

## What we expect to have

- A pi0.5-style model at a few hundred million parameters:
  - a small pretrained VLM, such as SmolVLM2 or Florence-2;
  - an action expert that attends to the VLM's keys and values and is trained with flow matching;
  - knowledge insulation, so fine-tuning on robot data does not erase the VLM's knowledge.
- An LC-ACT-style baseline trained on the same `so101_bench_sim` data, for a fair comparison.
- Scores on all three object splits, and a clear answer on whether the VLM helps on the unseen ones.
- Later: a real SO-101 arm, using the benchmark's released real data.

## Next step

Smoke-test SO-101 Bench on this Windows machine before writing any model code:

1. Install it from [5hadytru/so101_bench](https://github.com/5hadytru/so101_bench) and note the Isaac Lab version it needs.
2. Run a few eval episodes with a trivial policy.
3. Measure VRAM, RAM and sim steps per second, with both 640×480 cameras on.
4. Write down the action space, the code license and how the harness calls a policy.

If the sim and a policy fit in 8 GB, SO-101 Bench is the benchmark. If not, the fallback is RoboCasa365, which runs on MuJoCo.
