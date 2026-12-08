# Minimum-fleet UAV relaying for ground convoys in hilly terrain

Code for the paper *Minimum-fleet UAV relaying for ground convoys in hilly terrain: Learning-guided search with optimality bounds* (Ad Hoc Networks, under review).

A position value network ranks candidate positions. An exact fleet recursion searches the top-ranked candidates in increasing order of fleet size and widens to the full lattice when needed, so every returned plan meets coverage and connectivity at every step. A bounded exact reference brackets the optimum for three-UAV missions.

## Contents

- `src/`: the core pipeline and the internal modules it imports. File names keep the experiment IDs used during development, because later stages import functions from earlier ones.
- `docs/`: real-terrain tile coordinates and scene split ranges.

Trained networks and `data/pseudo_ds/` are not included. See Data availability.

## Requirements

Python 3.11 with a CUDA-capable GPU for the planner and the bounded reference. Packages used for the paper:

```text
pillow==12.2.0
matplotlib==3.10.9
numpy==2.4.6
psutil==7.2.2
rasterio
scipy==1.17.1
torch==2.11.0
pyyaml==6.0.3
```

## Pipeline

All commands are run from the repository root. Scripts read and write `data/` and `results/` next to `src/`.

| Stage | Script | Purpose |
| --- | --- | --- |
| 1 Scenes | `src/scene_gen.py` | Synthetic terrain (spectral synthesis) and road generation. Scene `idx` uses the RNG seed `seed_base*100003 + idx`. |
|  | `src/make_pool.py` | Generates synthetic scenes and their dataset files for a range of scene indices. |
|  | `src/make_ood_pool.py` | Generates the two synthetic transfer groups (gentler 2000-, more rugged 2100-). |
|  | `src/make_real_pool.py` | Cuts real-terrain scenes from FABDEM tiles. Set the tile folder in the script. See `docs/real_dem_tiles.csv`. |
|  | `src/relay_dataset_v2.py` | Per-scene dataset files: windows, candidate lattice, and single-step labels. |
| 2 Labels | `src/e12_joint_labels.py` | Exact labels for missions with at most two UAVs (forward and backward recursion, Eqs. (9)-(10)). Also gives the minimum fleet size. |
|  | `src/e18_pseudo_labels.py` | Pseudo-labels for three-UAV training missions. The resulting `data/pseudo_ds/` is not included. |
| 3 Network | `src/v3_common.py` | Position value network (first U-Net stage of RadioUNet), input channels, and label loading. |
|  | `src/e23_train_rank2.py` | Trains the position value network with the listwise and top-rank losses (three seeds). |
| 4 Planner | `src/gpu_los.py` | GPU line-of-sight engine and link table. |
|  | `src/gpu_fleet.py` | GPU fleet recursion for two and three UAVs. |
|  | `src/e48_planner3.py` | Final planner: network level, full-lattice level, static check, and local refinement. |
| 5 Evaluation | `src/e56_review.py` | Unified evaluation of the final planner (three seeds, all test groups) and robustness checks. |
| 6 Bounded reference | `src/exact3_core.py` | Core of the bounded exact reference: block and pairwise relaxations, pruned recursion. |
|  | `src/e41_b1b_exact3.py` | Bounded exact reference for three-UAV missions: upper bound, relaxation lower bounds, pruned GPU recursion. |
|  | `src/e42_exact3_more.py` | Reference table for the 47 three-UAV test missions. |

### 1. Scenes

Synthetic scenes are reproducible from their indices (RNG seed `0*100003 + idx`):

```bash
python src/make_pool.py --scenes 0-499
python src/make_pool.py --scenes 500-999
python src/make_pool.py --scenes 1000-1999
python src/make_pool.py --scenes 4000-5999
python src/make_ood_pool.py --kind gentle --n 60
python src/make_ood_pool.py --kind rugged --n 60
```

Real-terrain scenes are cut from FABDEM V1-2 1-arc-second tiles (Hawker et al., 2022), which are not redistributed here. Download the tiles listed in `docs/real_dem_tiles.csv`, set the tile folder in `src/make_real_pool.py`, and run:

```bash
python src/make_real_pool.py --select
python src/make_real_pool.py --kind real_mid --n 40
python src/make_real_pool.py --kind real_rugged --n 30
```

Each scene is a 2560 m square (2048 m core plus a 256 m buffer) resampled bilinearly to an 8 m grid. `docs/real_dem_tiles.csv` gives its centre and its south, north, west, and east bounds.

### 2. Labels

```bash
python src/e12_joint_labels.py --scenes 0-499
python src/e12_joint_labels.py --scenes 500-999
python src/e12_joint_labels.py --scenes 1000-1999
python src/e12_joint_labels.py --scenes 4000-5999
```

The 152 three-UAV training missions use pseudo-labels produced once by an early planner version with `src/e18_pseudo_labels.py`. These labels are not included in this repository. See Data availability.

### 3. Training

Before this step, place the three-UAV pseudo-labels in `data/pseudo_ds/`. Then run:

```bash
python src/e23_train_rank2.py --seed 0 --tag v3rank2
python src/e23_train_rank2.py --seed 1 --tag v3rank2_s1
python src/e23_train_rank2.py --seed 2 --tag v3rank2_s2
```

The networks are saved to `data/models/`, where the planner looks for them.

### 4. Planning and evaluation

```bash
python src/e56_review.py --only R1
```

Stage R1 plans every test group with the final planner for the three network seeds. The other stages of the script are the robustness checks of the paper.

### 5. Bounded exact reference (three UAVs)

```bash
python src/e42_exact3_more.py
```

## Internal modules

Imported by the entry scripts above:

`convoy.py`, `e13_rh_baseline.py`, `e14_repair.py`, `e15_final_eval.py`, `e16_fallback.py`, `e20_eval_v3.py`, `e21_v4.py`, `e22_diag.py`, `e24_diag_rank.py`, `e24_diag_rank2.py`, `e26_cov_channels.py`, `e27_final_eval.py`, `e39_three_fix_rerun.py`, `e3_pruned_exact.py`, `e45_eval3.py`, `e53_timing3.py`, `e55_overnight.py`, `e9b_learned_joint.py`, `e9c_joint_oracle.py`, `e9d_eval_jnet.py`, `e9g_final_eval.py`, `e9h_refine.py`, `eval_relay_v3.py`, `joint_common.py`, `planner_v5.py`, `relay.py`, `relay_alt.py`, `relay_net.py`, `relay_net_v2.py`, and `train_relay.py`.

## Data availability

The code and the scene generators are released here. Synthetic terrain and routes are regenerated from the scene indices. Real terrain comes from the public FABDEM dataset; the corner coordinates of all 70 real-terrain scenes are listed in `docs/real_dem_tiles.csv`.

Trained networks are not included. They can be retrained with the commands above once the data and pseudo-labels are in place. The 152 three-UAV pseudo-labels (`data/pseudo_ds/`) are not included and are available from the authors on request.

## License

See `LICENSE`.

## Citation

To be added after publication.
