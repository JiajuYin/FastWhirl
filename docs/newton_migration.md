# Revo3 actuator calibration and Newton validation

## Training configuration

The right-hand calibration comes from the 2026-12-24 RevoSysID export
`isaaclab_actuator_params_si.json` (SI v2, SHA-256
`690d915fd3338199f0eaf4de6af55a205289b30b13357c50b3e34cd82725da40`).
The [joint table](../source/fastwhirl/fastwhirl/assets/revo3_actuators.py) maps values by
joint name. The file, the policy and the simulator each order the fingers differently.

| Isaac Lab field | Source field | Unit |
| --- | --- | --- |
| `stiffness` | `stiffness_nm_per_rad` | N m/rad |
| `damping` | `damping_nms_per_rad` | N m s/rad |
| `armature` | `armature` | kg m² |
| `friction` | `friction_nm` | N m |
| `viscous_friction` | `viscous_b_mech_nms_per_rad` | N m s/rad |
| `joint_effort_limit` | `effort_limit_peak_nm` | N m |

The export already accounts for the reference MIT commands (2.0, 0.2).
Newton applies mechanical viscous friction separately from controller damping.
The peak torque limits apply to simulated joints only. The velocity cap remains 10 rad/s.
The implicit drives model independent joints. Motor delays, thumb differential coupling,
passive spring nonlinearities and thermal limits remain outside this model.

The compact hand USD is unchanged. Isaac Lab applies the drives at startup and scales
each joint's Kp by 0.6–1.5 and Kd by 0.75–1.5 with the original log-uniform draws.
The world model receives the sampled gains. Both YAML files store complete name maps
so each saved environment contract includes its nominal dynamics. Use a fresh run
when moving from uniform gains. Both `--resume` and `--init_weights` check this contract.

All parallel environments now contribute samples. The former default reserved about 10%
for deterministic rollouts. At fixed environment count, plan for more host replay memory.
The hold event still drives the reward, goal changes and episode limit.

## Validation on 2026-12-25

The tests used the Isaac Lab v3.0.0 workspace, Python 3.12.13, Isaac Sim 6.2.0.0
packages, Newton 1.6.1, Warp 1.17.0, PyTorch 2.11.0+cu130 and one RTX 3090.
The default preset remains `physics=newton_mjwarp`. FastWhirl uses its own Twin-MinG
trainer with Isaac Lab's `launch_simulation`. The unified `isaaclab train` and
`isaaclab play` commands list six built-in backends and do not expose Twin-MinG.

- Checked all 126 SI values against the source export, both Python tasks, the two
  saved presets and the configuration dumps from the running tasks.
- Ran 12 updates each with `--smoke --no_compile --seed 42`, using 32 sphere environments
  and 40 environments across the 10 training meshes. The latter used the CUDA Graph
  execution fragment. Live nominal gains and the four other fields matched the float32
  references exactly. Randomized simulator gains matched the world-model inputs.
- Counted 116 active hand colliders and one object collider per environment. Verified
  the sphere radius of 32.5 mm and 10 distinct convex object signatures. No contact
  or constraint capacity warnings occurred. Reward and observation parity checks passed.
- Verified finite losses, the removal of goal-rate fields from training logs, two-process
  CPU metric aggregation, and FP32 TorchScript export for both runs. Resumed the
  multi-object checkpoint from update 12 to 14.
- Ran `scripts/preprocessing/prepare_revo3_newton.py` into a temporary directory.
  The local runtime lacked the standalone importer files, so this check used a
  temporary copy of the official `isaacsim-asset-isolated` wheel verified against
  the v3.0.0 lockfile. The converter checked all 21 angular drive pairs after unit
  conversion, 22 rigid bodies, 82 colliders and resolved USD dependencies. An
  intermediate screen-texture lookup warned during import. The final USD included
  the texture. This generated hand is separate from the compact training asset.

These short runs check integration only. Full training, convergence, runtime at
production batch sizes and physical deployment still need validation with this calibration.

Run the configuration regression tests from the repository root with PyYAML installed.

```bash
PYTHONPATH=source/fastwhirl python -m unittest discover -s tests -v
```

## Asset layout check on 2026-12-26

The original ten training meshes and the separate 65 mm sphere live under
`assets/objects/`. Pass `--multi_object_manifest assets/objects/manifest.json`
for the mesh preset. Keep the listed order to resume a run. The single-sphere
preset reads the sphere USD directly. Revo3 source files and the compact USD are
under `assets/hand/revo3/`.

The final layout was checked offline. Both presets resolve the compact hand.
The retained model, texture and mesh files match the original release byte for
byte. USD dependencies and checkpoint geometry were checked without training.
The earlier short runs used the previous hand path. No simulator run was made
after moving the hand.

## Pinned Isaac Lab references

Use the v3.0.0 workspace with the `importers` extra and the release's
[dependency overrides](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/pyproject.toml).
See the [migration guide](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/isaaclab/migrating.rst),
[Newton asset preparation](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/how-to/prepare_asset_for_newton.rst),
[backend presets](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/concepts/backends_and_presets.rst)
and [MJWarp solver tuning](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/how-to/solver_tuning_mjwarp.rst).
