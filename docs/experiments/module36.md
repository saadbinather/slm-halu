# Module 36: TriviaQA MLP and HotpotQA Path Signatures

## Inputs and outputs

`scripts/36_triviaqa_mlp.py` reuses the completed Module 35 TriviaQA sample,
saved t=0 hidden states/transitions, exact and semantic labels, and the
TriviaQA train-fitted PCA-16 model. Each of the 27 nodes has 16 PCA transition
coordinates plus four raw Module 21 geometric features. A separate 20-channel
StandardScaler is fitted on TriviaQA training nodes only. The classifier and
training protocol are Module 26 arm C: 20-to-16 projection, normalized layer
position, two 64-unit node layers, mean pooling, 64-to-32-to-2 head, AdamW,
weighted cross-entropy, batch 64, maximum 100 epochs, patience 15, and
validation AUROC selection. The validation split also selects the threshold.
Models and feature cache go to `models/triviaqa_mlp/`; metrics, predictions,
and the paired comparison go to `results/triviaqa_mlp/`.

`scripts/36_hotpotqa_generalization.py` uses the already prepared
`hotpotqa_data/splits/` CSV files and Module 35's resumable extraction,
labeling, NQ transfer, and degree-3 signature training. It selects 1,858
official-training questions, 398 official-validation questions, and a disjoint
399-question holdout from official validation, using seeds 42/43/44.
The prompt contains only the question. All HotpotQA run artifacts go to
`results/hotpotqa/`; existing NQ and TriviaQA results are inputs only.
Labels mean reference-correct (0) or reference-incorrect (1), not verified
factual hallucination. `balance` reports small correctness classes without
changing labels or sampling. If a split contains only one class, Module 35
validation stops transfer and training because AUROC is undefined.

Both scripts require the existing project Python environment with PyTorch,
Transformers, scikit-learn, SciPy, NumPy, joblib, and tqdm. No dataset download
is needed for these commands. The HotpotQA semantic stage runs the configured
Qwen judge for nonmatching answers and may require the judge model locally.

## PowerShell commands (run from the repository root)

```powershell
$py = ".\venv\Scripts\python.exe"
$mlp = ".\scripts\36_triviaqa_mlp.py"
$hot = ".\scripts\36_hotpotqa_generalization.py"

# TriviaQA: existing data, five seeds per label variant.
& $py $mlp validate --variant exact
& $py $mlp validate --variant semantic
& $py $mlp train --variant exact
& $py $mlp train --variant semantic
& $py $mlp evaluate --variant exact
& $py $mlp evaluate --variant semantic
& $py $mlp report

# HotpotQA: select, generate and extract once, then make transitions.
& $py $hot select
& $py $hot validate --scope sample
& $py $hot extract --batch-size 16
& $py $hot transitions
& $py $hot validate --scope extraction

# Label both variants; check class balance before model evaluation.
& $py $hot label --variant exact
& $py $hot label --variant semantic
& $py $hot validate --scope labels --variant exact
& $py $hot validate --scope labels --variant semantic
& $py $hot balance --variant exact
& $py $hot balance --variant semantic

# Transfer existing NQ signature models, then fit HotpotQA signature models.
& $py $hot transfer --variant exact
& $py $hot transfer --variant semantic
& $py $hot train --variant exact
& $py $hot train --variant semantic
& $py $hot summary
```

Rerun an interrupted command to resume. HotpotQA extraction records failures
under `results/hotpotqa/manifests/`; `extract --retry-failed-only` retries
those examples. TriviaQA MLP and HotpotQA within-dataset training save epoch
states until a run completes. The TriviaQA report requires all five MLP seeds
and the saved Module 35 Path Signature predictions for both label variants.
