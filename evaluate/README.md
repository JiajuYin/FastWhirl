# Evaluate FastWhirl on 15 objects

Follow the [installation instructions](../README.md#installation), then run this command from the repository root.

```bash
bash scripts/run_fastwhirl.sh evaluate/evaluate.py
```

The script loads [the pretrained actor](pretrained/fastwhirl.pt) and its observation
normalizer. It runs one policy on all 15 objects, with 50 environments per object,
1,200 control steps and seed 100. It uses the repository's Revo3 hand and Newton
MJWarp backend. No training or additional object downloads are required.

## Reference results

The checkpoint corresponds to **FastWhirl + geometry augmentation (64M steps)**.
The reference run recorded 16,681 goals, 614 drops and 33 timeouts with no goals.

| Goal success P | Trial SR ≥ 3 | Trial SR ≥ 5 | Drop rate | Goals per drop |
| ---: | ---: | ---: | ---: | ---: |
| 96.27% | 73.35% | 65.77% | 3.54% | 27.17 |

These are simulation results for the [15 test instances](manifest.json). The
six-sided die shares the training die's base mesh at a different size. See
[model credits](../MODEL_CREDITS.md) for details. Individual runs can vary,
especially goals per drop on objects with few drops.

The actor was fine-tuned with additional shapes. Its [evaluation preset](config.yaml)
uses a 0.65 rad action offset scale and randomized gains around the original
uniform nominal values. The current training presets use per-joint calibration.
Keep the supplied checkpoint and evaluation preset together.

## Reading the output

`runs/evaluate/results.json` contains `summaries.unseen`, `per_object`, the live
collision audit, run settings and the checkpoint SHA-256. Use `--output_json PATH`
to save another run separately.

A goal requires orientation error below 0.10 rad and angular speed below
0.5 rad/s for 0.50 s. The policy acts at 20 Hz with sensor noise and no
exploration. A trial ends at 20 s, after 50 goals or on a drop.

- **Goal success** (`pooled_P_pct`) pools goals G, drops D and zero-goal
  timeouts Z across objects and reports `100 G / (G + D + Z)`. The drop rate
  uses D in the numerator. Goals per drop is `G / D`. The separate
  `mean_single_target_sr_pct` gives every object equal weight.
- **Trial success** (`mean_episode_3goal_sr_pct` and `mean_episode_5goal_sr_pct`)
  averages the per-object percentages of completed trials reaching at least
  three or five goals without a drop. A drop after the third goal still fails
  the trial. Goals from unfinished trials count toward G only.
- **Shape groups** follow the manifest order. The first five objects are curved,
  the next five faceted and the last five complex. Average the five per-object
  trial rates to obtain each group's score.

For a quick setup check, append `--num_envs 30 --eval_steps 10 --output_json runs/evaluate/smoke.json`.
Short runs may have no completed trials or drops. Undefined ratios appear as
`null`. Use the defaults for comparisons with the reference run.
