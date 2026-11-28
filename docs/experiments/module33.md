# Module 33: sequence baselines and TriviaQA preparation

## Sequence baselines

`scripts/33_train_sequence_baselines.py` reads the existing PCA-16 transition graphs in
`processed_graphs/transitions_pca16/{train,val,test}/`. It takes only t=0, yielding
27 ordered transition nodes with 22 features each: 16 PCA coordinates, four
train-standardized geometry coordinates, normalized layer position, and zero
time position. The PCA and geometry scaler were fitted by Modules 22–23 on
training data. All three architectures use identical saved inputs, 1,858/398/399
examples, AdamW, class-weighted cross-entropy, validation AUROC selection,
and a validation-selected balanced-accuracy threshold. CNN, BiLSTM, and
Transformer have 64-dimensional sequence outputs and a shared-size head;
parameter counts are reported, not forced to be identical.

Models are saved under `models/sequence_baselines/`; per-seed JSON, validation
and test prediction CSVs, and the aggregate JSON are under
`results/sequence_baselines/`. The historical Path Signature and matched MLP
AUROCs in the summary are references only. A completed run is skipped; a
partial run stops for manual inspection rather than overwriting files.

## TriviaQA preparation

`scripts/33_prepare_triviaqa.py prepare` loads the official Hugging Face
[`mandarjoshi/trivia_qa` `rc.nocontext` configuration](https://huggingface.co/datasets/mandarjoshi/trivia_qa/blob/main/README.md).
It uses the official train/validation/test splits, maps `validation` to `val`
in the NQ-compatible CSVs, keeps the original split and question ID, and
stores `answer.value` plus `answer.aliases`. It excludes repeated question
IDs or identical questions before seeded sampling. No contexts, evidence,
model answers, or hallucination labels are saved. The official test split
must have reference answers in the loaded version; schema checks fail if not.
Preparation may download the dataset; validation reads only local CSVs and
the manifest. Both use `triviaqa_data/splits/` by default. Existing prepared
files cause preparation to stop, preventing accidental overwrite.

`scripts/33_triviaqa_pipeline.py` is an optional future adapter that routes
the unchanged NQ generation, labeling, and trace-extraction modules into
`triviaqa_data/` (rather than NQ directories). It uses the same
Qwen2.5-1.5B-Instruct closed-book prompt; labels must come from actual model
answers assessed against TriviaQA aliases. Do not use this adapter until
prepared data has been validated and you intend to run model inference.

Dependencies: Python, PyTorch, PyTorch Geometric (for loading saved graph
objects), NumPy, scikit-learn; `datasets` and `pyarrow` for TriviaQA
preparation; `transformers` and `pandas` for the optional QA adapter.
Run commands from the repository root. On Git Bash with the existing Windows
venv use `./venv/Scripts/python.exe`; on Linux replace it with your Python
environment's executable.
