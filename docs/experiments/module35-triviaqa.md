# Module 35: TriviaQA Path Signature generalization

Run `scripts/35_triviaqa_generalization.py` from the repository root. It reads
the already prepared `triviaqa_data/splits/{train,val,test}.csv` and its
manifest; it does not call the Hugging Face downloader. **The official test
answers in the prepared CSV are `<unk>`, so they cannot be labeled.** The
corrected run reuses the 1,858 completed official-train examples and 398
completed official-validation examples, then selects 399 disjoint,
answerable official-validation questions as a held-out test. The permanent
sample manifest records source IDs,
questions, official splits, gold answers, aliases, and sampling settings.
No 300-question pilot is used.

Stages are separate and resumable:

1. `select` saves `results/triviaqa/manifests/sample.json`.
2. `extract` loads Qwen2.5-1.5B-Instruct once, reuses Module 02's chat prompt,
   greedily generates at most 12 tokens, and takes 28 block outputs at the
   **last prompt token** from the first generation prefill. A left-padded
   batch supports configurable size (default 16), with automatic batch-size
   reduction on failures. It atomically saves each successful answer and
   hidden record. `--retry-failed-only` limits work to recorded failed IDs.
3. `transitions` saves 27 exact adjacent differences per example. It skips
   completed tensors after validating them.
4. `label --variant exact` uses Module 03's normalization and all official
   aliases. `label --variant semantic` reuses Module 03's Qwen2.5-3B-Instruct
   equivalence judge for exact nonmatches; its model can be changed with
   `--judge-model`. Unparseable judge responses stay *uncertain* and block
   semantic evaluation until reviewed or retried. Exact and semantic labels
   are saved separately.
5. `validate` rejects missing samples, mismatched IDs, invalid shapes,
   nonfinite tensors, incorrect transitions, uncertain labels, or a split
   lacking either correctness class.
6. `transfer` loads the actual saved NQ 1536→16 PCA, 16→5 PCA, node scaler,
   degree-3 signature scaler and five `order3` checkpoints. It does **no
   TriviaQA fitting or fine-tuning**, and applies each NQ validation-selected
   threshold. Missing NQ assets cause a hard error.
7. `train` fits separate TriviaQA train-only PCA/scalers and trains the same
   Module 30 `SignatureMLP(258)` for seeds 42–46 with class-weighted loss,
   AdamW, 100-epoch limit, patience 15, and validation AUROC selection.
   Best and last-epoch states are saved separately for resumption.
8. `summary` validates both label variants and all results, writes
   `results/triviaqa/summary.{json,md}`, and samples 50 QA/label decisions
   for human audit.

The original invalid-test results stay untouched under `results/triviaqa/`.
The corrected run writes under `results/triviaqa/answerable_validation_holdout/`
and reads completed train/validation records from the original run without
regenerating or rewriting them. New outputs use `manifests/`, `generations/`,
`hidden_states/`, `transitions/`, `labels/`, `models/`, `predictions/`, and
`evaluations/`. Saved predictions use `prob_incorrect` because label 1 means
**reference incorrect**, not necessarily factually hallucinated. Every step
can be repeated after interruption; successful per-example extraction and
completed model runs are skipped. An incomplete extraction/label set is never
reported as complete.

The selected Module 30 path consists of five projected transition values and
the original normalized layer coordinate, with an explicit zero basepoint.
The degree-3 signature has 258 features. No geometry or temporal branch is
added. The within-dataset PCA16 output is cast to float32 before the 16→5
stage to match the saved NQ pipeline. Both transfer and within experiments
use identical 399 TriviaQA test questions for paired uncertainty analysis.

Dependencies: the existing virtual environment with PyTorch, Transformers,
pandas, NumPy, SciPy, scikit-learn, joblib, and tqdm. The source TriviaQA CSVs
and NQ model/preprocessing artifacts must already exist. Run all commands
from the repository root. Do not run Module 30 with `--overwrite` when
preparing the NQ transfer assets.
