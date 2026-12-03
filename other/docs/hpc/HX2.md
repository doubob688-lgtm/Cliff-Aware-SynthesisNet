# Imperial HX2 submission

This job first generates frozen tree embeddings from the published 3-RXN model,
then trains the chemistry-condition interaction head on three scaffold folds.

## Required inputs

After pulling the repository, make sure the pinned Doyle workbook is present at
`data/raw/buchwald_hartwig/Dreher_and_Doyle_input_data.xlsx` (it is tracked).
The Slurm script uses `params/checkpoints/3-RXN/ckpts.epoch=27-val_accuracy_loss=0.36.ckpt`.
If the checkpoint is absent, it downloads the published file from Figshare and
checks its MD5 before inference. It writes `process/pathway/z_tree.npy` and a
matching `process/pathway/summary.json` with the `route_index` mapping.

## Required Python environment

The submission script does not create or activate an environment. Choose either
Conda or suitable HX2 modules before submission. The training path requires:

- Python 3.9;
- NumPy 1.26;
- pandas 2.1;
- openpyxl 3.0;
- RDKit 2023.09;
- PyTorch 2.1 (CPU is sufficient).
- PyTorch Geometric 2.4, PyTorch Lightning 2.1, and the upstream tree utilities
  listed in `environment.yaml`.

The repository-root `environment.yaml` lists the inference and training stack.
If `cliffsyn` was created before this update, make sure it has the added PyTorch
Geometric, Lightning, and upstream utility packages before submitting. The
Slurm job uses the Python interpreter supplied by `PYTHON_BIN`.

To generate only the cache after the checkpoint is present:

```bash
PYTHONPATH=other/src:other python script/preprocess/generate-z-tree.py \
  --checkpoint params/checkpoints/3-RXN/ckpts.epoch=27-val_accuracy_loss=0.36.ckpt \
  --output process/pathway
```

Confirm the chosen interpreter can import the required packages, then submit
from the repository root:

```bash
export PYTHON_BIN=/absolute/path/to/python  # optional; defaults to python
sbatch --export=ALL script/train/hx2-condition-interaction.slurm
```

Monitor or cancel with:

```bash
squeue -u "$USER"
scancel JOB_ID
```

The job creates `process/pathway/z_tree.npy`, the three scaffold folds under
`process/benchmark/doyle/`, and one selected model and summary per fold under
`result/condition_interaction/`. Slurm writes stdout and stderr to
`process/hpc_log/cliff-condition-JOB_ID.{out,err}`. The tracked
`process/hpc_log/.gitkeep` ensures the log directory exists before `sbatch`.

## Resource choice

The ranker has a few hundred thousand parameters and trains on fewer than 20,000
preference pairs using an in-memory frozen feature matrix. The HX2 `small`
partition with one task, 4 CPU cores, 16 GB RAM, and a 3-hour walltime is
therefore deliberately conservative. A GPU/H200 allocation would be wasteful
for this stage.

Official HX2 guidance:

- https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/slurm/
- https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/software/
- https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/storage/
