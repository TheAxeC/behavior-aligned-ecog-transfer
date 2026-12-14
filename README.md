# Behavior-supervised alignment for cross-subject ECoG finger decoding

Code for *"Behavior-Supervised Alignment for Cross-Subject Neural Decoding across Non-Corresponding Electrode Grids"* (W. Ceyssens, A. Faes). Every ECoG implant places a different electrode grid over a different patch of cortex, so two subjects share no channel index and no geometry. The method bridges them with behavior: a per-subject spatial filter projects each grid onto shared axes defined by the decode target itself ("the cortical projection of finger f"), and a single shared temporal convolutional network (TCN), trained on donor subjects, decodes a new subject after a few minutes of calibration. On the Stanford fingerflex dataset (leave-one-subject-out, 7 subjects), minimal-calibration cross-subject mean Pearson r is 0.566, comparable to the CORTEG foundation model (0.554) while staying interpretable and pretraining-free.

## What the contribution is

The contribution is the **alignment**, not the decoder (a stock dilated-causal TCN). The shared axes are defined by behavior, so they mean the same thing across subjects whose grids share nothing; a same-protocol ablation shows that generic statistical alignment (Euclidean Alignment), and even a principled anatomical-coordinate alignment, cannot bridge non-corresponding grids, while behavior-supervised alignment can. Because each axis is a per-channel correlation between high-gamma activity and a finger's flexion, the shared space is a set of forward cortical maps one can plot and read against known motor somatotopy.

## Layout

This is a Python package; run modules from this directory (`python -m experiments.run_baselines`, etc.).

```
core/          the method (importable library)
  run_xsubject_hd.py   data loading, features (spectral bands + CAR), and the behavior-aligned
                       spatial filter `spatial_filters` (the alignment)
  seq_decoder.py       the shared TCN decoder + donor-pretrain / minimal-calibration training
  bttn_finger.py       the aligned spectro-spatial tensor builder (set_preset, aligned_TCB)
experiments/   the runners that produce the results + figures
  run_loso_tcn.py        LOSO TCN sweep         -> results/ward_tcn_loso_<0-3>.csv
  run_baselines.py       same-protocol ablation -> results/ward_baselines.csv
  run_calib_curve.py     calibration curve      -> results/ward_calib_curve.csv
  run_anat_ablation.py anatomical-align + donor-count -> results/ward_anat_ablation.csv
  run_robustness.py       robustness (full9ens | permute | seedsweep | donorbars) -> results/ward_*.csv
  plot_method.py, plot_method_detail.py, plot_interp.py, plot_calib.py   the figures -> results/interp/
hpc/           the SLURM scripts (.slurm) for the cluster runs, the one command run_all.sh, the
               cluster settings cluster.sh, the env build env_build.sh with python.sh and the
               lock files requirements-lock-<env>.txt, the env staging env_stage.sh and
               env_guard.sh, and the node-local scratch scratch.sh and scratch_common.sh
results/       generated CSVs + figures (regenerable; not in the deposit)
paper.py       rebuild the figures
```

The algorithm lives in `core/`: the alignment in `run_xsubject_hd.py::spatial_filters`, the decoder in `seq_decoder.py::TCN`.

## Reproduce

This is an HPC project: the result tables are GPU leave-one-subject-out sweeps (one SLURM job each, on the UTwente cluster or any other SLURM cluster), and the four figures draw locally on any machine. Three steps.

**1. Set up (once).**
```bash
pip install -r requirements.txt          # numpy scipy scikit-learn torch matplotlib
```
- Copy this project to the cluster (any folder; re-sync `code/` after any edit) and build the env tarballs on the login node, from `code/`: `bash -l hpc/env_build.sh` builds `~/envs/afnet_env3.tar.gz` (every job except the CORTEG ones and `ward_ajile_prep.slurm`) and `~/envs/corteg_env.tar.gz` (the CORTEG jobs and `ward_ajile_prep.slurm`). Each env carries its own Python 3.10.12 and installs the exact packages of `hpc/requirements-lock-afnet_env3.txt` or `hpc/requirements-lock-corteg_env.txt`; each job extracts its env once per node to node-local disk (`$SCRATCH_ROOT`, default `/local`).
- For the revision jobs: clone CORTEG to `external/CORTEG` beside `code/` (or set `CORTEG_REPO` to the clone) and download the ST-EEGFormer-small checkpoint to `~/models/corteg/experiment3_small/checkpoint-300.pth`.
- Download the data (public): Stanford fingerflex library to `~/data/stanford_fingerflex/<c>/<c>_fingerflex.mat` (Stanford Digital Repository PURL `zk881ps0522`, CC BY-SA). For the revision jobs also: the cursor-tracking archives `mouse_track.zip` and `joystick_track.zip` of the same PURL to `~/data/miller-ecog-library/` (`curl -fsSL -o ~/data/miller-ecog-library/<task>.zip https://stacks.stanford.edu/file/druid:zk881ps0522/<task>.zip`), AJILE12 to `~/data/ajile12` (DANDI dandiset 000055, the 12 sessions the coverage audit read, 171 GB: `bash hpc/fetch_data.sh ajile12`) and WAY-EEG-GAL to `~/data/way-eeg-gal` (figshare collection 988376, 10 GB: `bash hpc/fetch_data.sh way-eeg-gal`).

**2. Run every table (one command, on the cluster).**
```bash
bash hpc/run_all.sh submission   # submits the 8 GPU jobs of the original submission, then exits; watch: squeue -u $USER
bash hpc/run_all.sh              # the same plus the revision jobs
```
Job logs go to `code/logs/`. Each job of the original submission writes one CSV to `results/`:

| SLURM job | runner | output CSV | manuscript |
|---|---|---|---|
| `ward_tcn.slurm` (array 0-3) | `run_loso_tcn <0-3>` | `ward_tcn_loso_<0-3>.csv` | Table 2; config 2 (`full`/R4/w128) = the headline r 0.566 |
| `ward_baselines.slurm` | `run_baselines` | `ward_baselines.csv` | Table 3 (alignment ablation) |
| `ward_calib.slurm` | `run_calib_curve` | `ward_calib_curve.csv` | calibration curve |
| `ward_anat_ablation.slurm` | `run_anat_ablation` | `ward_anat_ablation.csv` | anatomical-align + donor-count |
| `ward_full9ens.slurm` | `run_robustness full9ens` | `ward_full9ens.csv` | full-9 auditable mean (0.550, matched to CORTEG) |
| `ward_permute.slurm` | `run_robustness permute` | `ward_permute.csv` | shared-vs-permuted control (p=0.016) |
| `ward_seed.slurm` (array 0-11) | `run_robustness seedsweep <s>` | `ward_seed<NN>.csv` | 12-seed CI |
| `ward_donor.slurm` (array 1,2,4,6) | `run_robustness donorbars <k>` | `ward_donorbars_k<N>.csv` | donor-count curve |

The `run_loso_tcn` argument `<0-3>` picks one config from a 4-way sweep (`hd` vs `full` features, width 128 vs 192); config 2 (`full`/R4/width 128) is the headline, the other three justify that choice. The committed `results/ward_tcn_full_w128.csv` is exactly that config-2 output (renamed). GPU runs are nondeterministic: expect the means in-band (~0.56), not byte-exact. To run one job by hand instead of all: `python -m experiments.run_loso_tcn 2`, etc.

**3. Draw the figures (locally, no GPU).**
```bash
python paper.py        # all 4 figures -> results/interp/  (Figures 1-3 need ~/data/stanford_fingerflex)
```

| figure | script | reads |
|---|---|---|
| Figure 1, method overview | `experiments/plot_method.py` | `~/data/stanford_fingerflex` |
| Figure 2, method detail | `experiments/plot_method_detail.py` | `~/data/stanford_fingerflex` |
| Figure 3, finger spatial maps | `experiments/plot_interp.py` | `~/data/stanford_fingerflex` |
| Figure 4, calibration curve | `experiments/plot_calib.py` | `results/ward_calib_curve.csv` (no raw data) |

### Running on another cluster

`hpc/run_all.sh` reads its cluster settings from environment variables, each defaulting to the value the reported runs used (`hpc/cluster.sh`), passes them to every `sbatch` call, and stops before it submits anything when one of them does not exist on the cluster it runs on (`sbatch --test-only` on every job script it submits):

| Variable | Default | What it sets |
| --- | --- | --- |
| `GPU_PARTITION` | `main-gpu` | partition of the GPU jobs |
| `GPU_GRES` | `gpu:1` | GPU request of each GPU job; empty: the `--gres` line of each job script |
| `GPU_CONSTRAINT` | empty | node feature of the GPU jobs (the GPU model); empty: any node |
| `GPU_EXCLUDE` | `ctit088` | nodes the GPU jobs avoid; empty: none |
| `CPU_PARTITION` | `main-cpu` | partition of the jobs that use no GPU; empty: the `--partition` line of each job script |
| `SLURM_QOS` | empty | quality of service of every job; empty: the cluster default |
| `SCRATCH_ROOT` | `/local` | node-local disk the jobs stage the environments and work on |
| `ENV_PYTHON` | empty | the Python that builds the packed environments and runs them on the nodes; empty: the Python 3.10.12 each environment carries in its `python/` folder |

For example: `GPU_PARTITION=gpu CPU_PARTITION=cpu GPU_EXCLUDE= SCRATCH_ROOT=/scratch bash hpc/run_all.sh`. Every job finds the code in the folder it was submitted from (`$SLURM_SUBMIT_DIR`), so a job submitted by hand is submitted from `code/` as well, with the options of `hpc/cluster.sh`: `cd code && source hpc/cluster.sh && sbatch "${GPU_SBATCH[@]}" hpc/ward_tcn.slurm`.

- `GPU_EXCLUDE`: the reported GPU runs avoided `ctit088`, a node whose system Python is 3.12 while the environments are built for 3.10. The jobs run the Python the environment carries, so that node can run them; the default keeps the GPU jobs on the nodes the reported runs used. On another cluster set it empty or to the nodes to avoid there. The CPU jobs exclude no node.
- `ENV_PYTHON`: when set, it must be a Python 3.10 on the login node, where `hpc/env_build.sh` builds the environments with it, and at the same path on the compute nodes; a job stops on a node where it is a different minor version (`hpc/env_guard.sh`).
- GPU model: the reported runs did not pin one (any GPU of `main-gpu` except `ctit088`). The GPU runs are nondeterministic, so a rerun is compared with the reported values within their seed band, not byte for byte.
- Modules: no job script, and neither `hpc/run_all.sh` nor `hpc/env_build.sh`, has a `module load` line; each environment carries its own Python and its packages, so there is nothing to load instead on another cluster.

## Method

The alignment (`core/run_xsubject_hd.py::spatial_filters`): per finger f, the first filter is the l2-normalized per-channel correlation between high-gamma envelope and finger-f flexion (a forward/activation pattern); the remaining R-1 filters are the leading singular vectors of the correlation-magnitude-reweighted high-gamma covariance, sign-aligned to the correlation pattern. With R=4 this gives 5R=20 shared components. Features are spectral power in 24 bands spanning 2-300 Hz at a 100 Hz rate, common-average referenced. The decoder (`core/seq_decoder.py::TCN`) is a dilated causal TCN, dilations 1 to 64 (about a one-second receptive field), width 128, trained on the pooled donors and lightly fine-tuned on a few minutes of target calibration, averaged over three seeds. Evaluation is leave-one-subject-out, mean Pearson r over five fingers, with validation-split model selection (never test-set max).

License: MIT (`LICENSE`).
