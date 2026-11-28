# Module 38: Essential t=0 baselines

`scripts/38_complete_baselines.py` runs only Hidden-State MLP, 1D-CNN, and
Transformer Encoder on the saved TriviaQA and HotpotQA 1,858/398/399 samples.
It never generates answers or extracts activations. The two correctness label
variants are trained separately. Each run uses seeds 42–46 and the original
Module 26 or 33 architecture, AdamW settings, class weighting, validation AUROC
early stopping, and a threshold selected by validation balanced accuracy.

Inputs are the existing Module 35/36 t=0 hidden states and transitions, labels,
sample manifests, and within-dataset train-fitted transition PCA-16. CNN and
Transformer receive 27 × 22 features: 16 transition PCA coordinates, four
geometry coordinates standardized on target training nodes, normalized layer
position, and the zero t=0 time coordinate. The hidden MLP receives 28 × 16
target-training PCA hidden states, standardized on target training nodes;
Module 26's MLP adds layer position internally. The target hidden PCA is new
preprocessing, fitted only on target training examples. It does not refit the
existing transition PCA or alter earlier outputs. Geometry scaling uses t=0
training nodes; the original NQ Module 33 scaler used its saved graph scaler.

New preprocessing and checkpoints: `models/essential_baselines/`.
Per-seed JSON and validation/test CSV predictions: `results/essential_baselines/`.
`evaluate` verifies every seed and writes a five-seed aggregate with a
2,000-replicate paired, class-stratified AUROC confidence interval against
the existing degree-3 Path Signature predictions. `report` writes
`results/essential_baselines/summary.md` and `.json`, retaining missing cells
for unfinished runs. It also reads historical NQ, Transition + Geometry MLP,
and Path Signature results; it never reruns them.

Run from the repository root. Repeat any `train` command to resume a partial
epoch-checkpointed run or skip a completed run. `evaluate` requires all five
seeds. `report` can run at any time and leaves unfinished configurations blank.

## PowerShell

```powershell
$py = '.\venv\Scripts\python.exe'
$s = '.\scripts\38_complete_baselines.py'
foreach ($dataset in @('triviaqa','hotpotqa')) {
  foreach ($variant in @('exact','semantic')) {
    foreach ($model in @('hidden_mlp','cnn','transformer')) {
      & $py $s validate --dataset $dataset --variant $variant --model $model
      if ($LASTEXITCODE -ne 0) { throw "Validation failed: $dataset $variant $model" }
      & $py $s train --dataset $dataset --variant $variant --model $model --seeds 42 43 44 45 46
      if ($LASTEXITCODE -ne 0) { throw "Training failed: $dataset $variant $model" }
      & $py $s evaluate --dataset $dataset --variant $variant --model $model
      if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $dataset $variant $model" }
    }
  }
}
& $py $s report
if ($LASTEXITCODE -ne 0) { throw 'Report failed' }
```

## Bash (Git Bash or Linux)

```bash
set -e
if [[ -x ./venv/Scripts/python.exe ]]; then py=./venv/Scripts/python.exe; else py=./venv/bin/python; fi
s=./scripts/38_complete_baselines.py
for dataset in triviaqa hotpotqa; do
  for variant in exact semantic; do
    for model in hidden_mlp cnn transformer; do
      "$py" "$s" validate --dataset "$dataset" --variant "$variant" --model "$model"
      "$py" "$s" train --dataset "$dataset" --variant "$variant" --model "$model" --seeds 42 43 44 45 46
      "$py" "$s" evaluate --dataset "$dataset" --variant "$variant" --model "$model"
    done
  done
done
"$py" "$s" report
```

`validate` checks labels and a saved t=0 tensor in each split without fitting
preprocessing or training. Python dependencies are those already used by
Modules 26, 33, 35–37: PyTorch, NumPy, scikit-learn, joblib, and tqdm.
