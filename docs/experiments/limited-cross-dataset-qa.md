# Limited TriviaQA and HotpotQA closed-book pilot

The two new scripts leave Modules 01–34 and all Natural Questions artifacts
unchanged. They reuse `33_prepare_triviaqa.py` / `34_prepare_hotpotqa.py` for
the official QA row schemas, Module 02's exact Qwen chat prompt, and Module
03's semantic-equivalence judge prompt when explicitly requested.

## Preparation

`scripts/35_prepare_limited_qa.py prepare --dataset triviaqa|hotpotqa --total N`
creates a deterministic master roster of **2,655** unique examples (seed 42)
on its first call, but activates only the requested prefix in CSV files.
Default `N=300`. The pilot uses 210 train / 45 validation / 45 test; the full
sample uses 1,858 / 398 / 399. Expansion reuses the saved roster and the
pilot IDs, without downloading again. The first preparation call may download
the official Hugging Face dataset. No Qwen inference is run by preparation.

TriviaQA uses official `rc.nocontext` train, validation, and test. HotpotQA
uses official `distractor` train and validation; its test partition is held
out from official training examples. Official validation remains separate.
Duplicate IDs and normalized questions are rejected across selected splits.
Only questions, gold answers, aliases, IDs and split origins are stored;
retrieved contexts and supporting facts are excluded.

The existing preparers' directories (`triviaqa_data/splits/` and
`hotpotqa_data/splits/`) are untouched. New files are under
`triviaqa_data/limited/` or `hotpotqa_data/limited/`:

- `master_roster.json`: fixed 2,655-example selection;
- `splits/{train,val,test}.csv`: active pilot or expanded sample;
- `records/{train,val,test}/*.pt`: one committed generation with t=0
  `[28,1536]` hidden states and `[27,1536]` adjacent differences;
- `generations/{train,val,test}_generations_labeled.csv`: answer, reference,
  token IDs and reference-correctness label;
- `inference_config.json`: fixed generation configuration.

## Inference, labels, and validation

`scripts/35_generate_t0_qa.py infer` uses Qwen2.5-1.5B-Instruct, greedy
decoding, Module 02's closed-book 1–5-word prompt and 12 maximum new tokens.
One batched `generate()` call returns both the answer and the t=0 prompt
prefill hidden states. Batch size is configurable (default 4). Existing
per-sample records are validated and skipped on resume.

Normalized exact reference matching yields `0=correct`; unmatched answers
yield `1=incorrect`. This is **reference correctness**, not a claim that
every incorrect answer is a factual hallucination. To review unmatched
answers for semantic equivalence, explicitly run `judge` after inference;
it uses the existing Qwen2.5-3B-Instruct judge prompt and updates labels
without regenerating answers or traces. Judge errors retain the conservative
reference-mismatch label and are recorded for inspection.

`validate` checks sample totals, split isolation, CSV/trace alignment,
0/1 labels, finite `[28,1536]` states, exact `[27,1536]` differences,
and extraction completeness. It performs no model inference or download.

Requirements: the existing project environment with `datasets`, `numpy`,
`pandas`, `torch`, and `transformers`. Run commands from the repository root.
