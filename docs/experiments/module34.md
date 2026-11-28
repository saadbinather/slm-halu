# Module 34

## Fixed layer-order permutations

`scripts/34_path_signature_permutations.py` compares the prespecified natural
order with 100 fixed random permutations of the 27 t=0 layer transitions.
Each permutation is shared by every example. It reuses Module 30's saved
train-fitted PCA 16-to-5 projection and node scaler, degree-3 zero-basepoint
signature (six coordinates including layer position), and classifier/training
protocol. Each new permutation gets a **train-only** signature scaler. It
reuses natural-order and permutation seeds 30–34 from complete Module 30/31
results after checking test prediction IDs, labels, and AUROC.

The first 20 permutations use RNG seeds 30–49. Expanding to 100 uses 30–129,
so existing runs are skipped. A cache of projected paths and labels is saved
under `models/path_signature_permutations/`, with a source fingerprint that
detects changed graphs or preprocessing. New checkpoints/scalers and results
are kept in `models/path_signature_permutations/` and
`results/path_signature_permutations/`.

The summary reports natural-order mean AUROC and a test-example bootstrap
95% CI; mean permutation AUROC, a bootstrap CI of that mean, and central 95%
of permutation means; and a one-sided Monte Carlo p-value
`(1 + #permutations with mean AUROC >= natural mean)/(N + 1)`. Five training
seeds 42–46 are used throughout. The p-value tests this fixed-order
training procedure on the same test examples; it does not establish a causal
role for particular layers. No test data are used to fit preprocessing or
select epochs.

## HotpotQA preparation

`scripts/34_prepare_hotpotqa.py` uses the official Hugging Face
[`hotpotqa/hotpot_qa` `distractor` configuration](https://huggingface.co/datasets/hotpotqa/hotpot_qa/blob/main/README.md).
It preserves its **train and validation** splits and maps validation to `val`
in CSV files for NQ pipeline compatibility. This configuration has **no
official test split**, so the script does not create `test.csv`. The output
schema matches Module 33 TriviaQA preparation: `sample_id`, `question`,
`gold_answer`, JSON `answers`, `split`, `official_split`, `question_id`.
HotpotQA supplies one reference answer, so `answers` contains that answer.
Context and supporting facts are excluded. No hallucination labels are
created. Future labeling requires actual generated model answers.

Output is separate under `hotpotqa_data/splits/`. `prepare` may download the
dataset; `validate` checks only local CSVs and the manifest. Both support
configurable sample limits and seed 42. The dataset is deduplicated by ID and
question across official splits before sampling.

Run from the repository root using the existing Python environment with
PyTorch, PyTorch Geometric, NumPy, SciPy, scikit-learn, joblib, and `datasets`.
