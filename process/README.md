# Benchmark splits

`process/` holds generated inputs and intermediate artifacts for training.
`process/hpc_log/` holds Slurm stdout and stderr. Final model checkpoints and
evaluation summaries go to `result/`.

Generate three scaffold-disjoint outer folds from the pinned Doyle workbook:

```bash
PYTHONPATH=other/src python script/preprocess/make-benchmark-splits.py
```

The command writes `process/benchmark/doyle/fold_{0,1,2}/`. Every fold contains:

- `train/`: labeled records used to fit the condition/ranking model;
- `benchmark/`: the former validation scaffold, used for model selection;
- `test/`: an untouched scaffold used only for final reporting;
- `manifest.json`: counts, target assignments, provenance, and leakage rules.

Each partition contains `reactions.jsonl` and `pairs.jsonl`. Numerical yields are
never exported; pairs contain binary preference labels. Targets, product
scaffolds, and underlying observations cannot cross partitions.
For compatibility with the existing trainer, each pair's `split` field remains
`train`, `validation`, or `test`; the additional `partition` field and directory
name use `train`, `benchmark`, or `test`.

`protocol.json` records the three scientific benchmark levels. The single-step
Doyle level is available. Controlled multistep and true multistep levels remain
unmaterialized until experimentally grounded multistep routes are supplied;
Enamine catalog entries and unlabeled SynthesisNet templates are not substituted
for missing experimental outcomes.
