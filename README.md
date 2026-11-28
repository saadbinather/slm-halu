# SLM-Halu

**Studying answer correctness in small language models through hidden-state geometry, graph representations, and path signatures.**

SLM-Halu is a research codebase for investigating whether a model's internal representations can predict incorrect answers in closed-book factual question answering. The experiments use Qwen2.5-1.5B-Instruct and compare hidden-state probes, layer-transition features, graph models, sequence models, and path signatures on Natural Questions, TriviaQA, and HotpotQA.

The central question is whether useful predictive information is available at prompt prefill (`t=0`), before the first answer token is generated, and how that information changes across network depth and generation checkpoints.

## Research scope

- **Representation analysis:** hidden states, adjacent-layer differences, PCA projections, and geometric features.
- **Predictive models:** logistic regression, MLPs, GraphSAGE/GCN, neural sheaf and graph wavelet models, a state-space model, CNNs, Transformer encoders, and path signatures.
- **Controlled comparisons:** shuffled edges, layerwise probes, temporal and depth ablations, permutation controls, multiple seeds, and paired uncertainty estimates.
- **Dataset transfer:** separate TriviaQA and HotpotQA workflows for evaluating generalization and target-dataset baselines.

This repository contains experimental research scripts. A reference mismatch is an **answer-correctness label**, and does not by itself establish that an answer is a factual hallucination. The repository does not currently include a published benchmark bundle or a verified environment lockfile; numerical claims should be tied to saved predictions, split manifests, and run configurations.

## Repository layout

```text
slm-halu/
├── README.md
├── requirements.txt          # Direct research dependencies
├── docs/
│   ├── experiment-guide.md   # Pipeline map and artifact conventions
│   └── experiments/          # Detailed notes for later experiments
├── scripts/                  # Numbered experiment entry points
│   └── README.md             # Complete script index
├── tools/                    # Lightweight repository checks
└── .github/workflows/        # Source and documentation checks
```

Downloaded datasets, activations, fitted preprocessing, checkpoints, and results are local artifacts excluded from Git. Scripts retain their original names and shared directory because later modules dynamically import earlier experiments. Run commands from the repository root.

## Installation

Use Python 3.10 or newer. Create and activate a virtual environment:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The dependency file lists direct dependencies without claiming an exact historical environment. For GPU runs, install a PyTorch build compatible with your hardware before installing the remaining requirements. Language-model inference downloads model weights and benefits from a GPU; memory requirements depend on precision and batch size. Dataset preparation may download the source datasets.

## Getting started

Inspect the repository without downloading data or loading models:

```bash
python tools/check_repository.py
```

Start a limited TriviaQA pilot:

```bash
python scripts/35_prepare_limited_qa.py prepare --dataset triviaqa --total 300
python scripts/35_prepare_limited_qa.py validate --dataset triviaqa
python scripts/35_generate_t0_qa.py infer --dataset triviaqa --batch-size 4
python scripts/35_generate_t0_qa.py validate --dataset triviaqa
```

Replace `triviaqa` with `hotpotqa` for the corresponding pilot. Preparation creates a fixed master roster; inference generates answers and saves prefill states and adjacent-layer transitions. Optional semantic adjudication is a separate `judge` command using Qwen2.5-3B-Instruct. See the [limited QA protocol](docs/experiments/limited-cross-dataset-qa.md) before expanding or relabeling a run.

The Natural Questions workflow begins with a local JSON/JSONL export containing `question` and `answers` fields under `nq_data/`:

```bash
python scripts/01_prepare_nq.py
python scripts/02_generate_answers.py --split train --limit 100
```

These commands begin data preparation and generation only. Labeling, extraction, PCA, graph construction, and training are separate stages with prerequisite artifacts. The [experiment guide](docs/experiment-guide.md) explains the ordering; the [script index](scripts/README.md) lists every entry point. Scripts with argument parsers expose their options through `--help`; a few historical analysis scripts execute directly.

## Evaluation and reproducibility

Keep train, validation, and test artifacts separate. Record the dataset roster, labeling variant, model revision, environment, seeds, and preprocessing provenance for every reported comparison. Several later experiments use seeds 42–46 and training-only PCA/scalers; check each module's configuration rather than assuming one protocol applies to every historical experiment.

The [essential baseline protocol](docs/experiments/module38.md) documents saved-feature MLP, CNN, and Transformer comparisons, including validation-selected thresholds and paired AUROC intervals. These commands require completed upstream artifacts; the small pilot above is not sufficient for experiments that enforce the full 1,858/398/399 split sizes.

## Documentation

- [Experiment guide](docs/experiment-guide.md)
- [Complete script index](scripts/README.md)
- [Sequence baselines](docs/experiments/module33.md)
- [Path-signature permutation controls](docs/experiments/module34.md)
- [TriviaQA generalization](docs/experiments/module35-triviaqa.md)
- [HotpotQA generalization](docs/experiments/module36.md)
- [Essential baselines](docs/experiments/module38.md)

## Project status

Research code under active development. Source checks validate Python syntax, local documentation links, and script references without running expensive experiments. Full experimental reproduction requires the datasets, model weights, and intermediate artifacts described above. No publication, performance ranking, or software license is implied by this repository; model and dataset usage remains subject to their respective terms.
