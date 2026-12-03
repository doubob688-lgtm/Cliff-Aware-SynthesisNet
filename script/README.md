# Script directory

Run commands from the repository root so relative `data/`, `process/`,
`result/`, and `other/` paths resolve consistently.

| Directory | Purpose |
| --- | --- |
| `preprocess/` | Building-block preparation, synthetic-tree generation, skeleton analysis, and GNN dataset preparation |
| `train/` | GNN, recognizer, and reinforcement-learning training entry points |
| `generate/` | Reconstruction, MCMC, genetic search, listeners, and cluster launchers |
| `evaluate/` | Target prediction, similarity analysis, ranking metrics, and baseline evaluation |
| `utilities/` | Cache cleanup, artifact migration, test launchers, and CSV export helpers |
| `notebooks/` | Exploratory and historical Jupyter notebooks |

The numbered preprocessing stages remain ordered `00` through `07`; legacy
evaluation stages remain ordered `20` through `23`.

For Imperial HX2, submit `train/hx2-condition-interaction.slurm`; see
[`other/docs/hpc/HX2.md`](../other/docs/hpc/HX2.md) for required inputs and the
environment contract.
The Slurm job runs `preprocess/generate-z-tree.py` before training.
