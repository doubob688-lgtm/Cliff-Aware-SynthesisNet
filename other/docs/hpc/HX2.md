# Imperial HX2 submission

This job trains only the chemistry-condition interaction head. It reuses frozen
SynthesisNet tree embeddings and therefore does not request a GPU.

## Required inputs

After pulling the repository, make sure the pinned Doyle workbook is present at
`data/raw/buchwald_hartwig/Dreher_and_Doyle_input_data.xlsx` (it is tracked).
Also provide a baseline artifact directory containing:

- `z_tree.npy`: validated `[15, 1200]` frozen 3-RXN embeddings;
- `summary.json`: the corresponding `route_index` mapping.

These two derived baseline files are intentionally not committed. Point
`BASELINE_DIR` to their location.

## Required Python environment

The submission script does not create or activate an environment. Choose either
Conda or suitable HX2 modules before submission. The training path requires:

- Python 3.9;
- NumPy 1.26;
- pandas 2.1;
- openpyxl 3.0;
- RDKit 2023.09;
- PyTorch 2.1 (CPU is sufficient).

For the Conda option, the repository-root `environment.yaml` installs this stack
through pip while Conda supplies only Python and the packaging tools. Creating or
activating it remains a user decision; the Slurm job does neither.

PyTorch Geometric and Lightning are not needed when the frozen `z_tree.npy`
cache is supplied. They are required only to regenerate SynthesisNet embeddings
from a released GNN checkpoint.

Confirm the chosen interpreter can import the required packages, then submit
from the repository root:

```bash
export BASELINE_DIR=/absolute/path/to/result/pathway
export PYTHON_BIN=/absolute/path/to/python  # optional; defaults to python
sbatch --export=ALL script/train/hx2-condition-interaction.slurm
```

Monitor or cancel with:

```bash
squeue -u "$USER"
scancel JOB_ID
```

The job creates the three scaffold folds under `data/benchmark/doyle/` and writes
one selected model and summary per fold under `result/condition_interaction/`.
Each training run prints one final JSON line; Slurm captures these in
`cliff-condition-JOB_ID.out`.

## Resource choice

The ranker has a few hundred thousand parameters and trains on fewer than 20,000
preference pairs using an in-memory frozen feature matrix. The HX2 `small`
partition with one task, 4 CPU cores, 16 GB RAM, and a 2-hour walltime is
therefore deliberately conservative. A GPU/H200 allocation would be wasteful
for this stage.

Official HX2 guidance:

- https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/slurm/
- https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/software/
- https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/storage/
