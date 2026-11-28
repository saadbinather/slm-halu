# Experiment guide

## Pipeline map

| Stage | Modules | Purpose |
| --- | --- | --- |
| Natural Questions preparation | 01–03 | Prepare splits, generate short answers, and label correctness |
| Hidden-state representations | 04–06 | Extract activations, fit PCA, and build layer/time graphs |
| Initial models and controls | 07–14 | Baselines, EpiGraph, shuffled edges, early detection, and prefill probes |
| Analysis and reporting | 15–20 | Heatmaps, paired uncertainty, result checks, and figures |
| Layer transitions | 21–26 | Extract adjacent-layer differences, fit PCA, build graphs, and compare probes |
| Alternative architectures | 27–30 | Neural sheaf, graph wavelet, state-space, and path-signature experiments |
| Signature controls | 31–34 | Signature validation, depth/time comparisons, sequence baselines, permutations |
| Additional QA datasets | 33–37 | TriviaQA/HotpotQA preparation, limited inference, transfer, and target MLPs |
| Essential target baselines | 38 | Saved-feature MLP, CNN, and Transformer evaluation |

Module numbers reflect experiment history. Numbers 25 and 33–36 have multiple entry points; use the [complete index](../scripts/README.md) to choose the correct script. These stages branch, so executing every script in filename order is not a supported one-command pipeline.

## Artifact locations

| Local directory | Contents |
| --- | --- |
| `nq_data/` | Natural Questions source exports and prepared splits |
| `triviaqa_data/`, `hotpotqa_data/` | Dataset-specific splits, manifests, limited QA records and generations |
| `generations/` | Natural Questions generated answers and labels |
| `raw_traces/` | Saved language-model activations |
| `processed_features/` | Extracted and projected feature representations |
| `graphs/`, `processed_graphs/` | Graph representations |
| `models/` | Fitted preprocessing objects and model checkpoints |
| `results/` | Metrics, predictions, aggregates, and reports |
| `paper/`, `paper_details/` | Local figure and manuscript-support artifacts |

These directories are ignored by Git. Their paths are part of the historical experiment interface and remain unchanged. A fresh clone contains source and documentation; missing artifact errors generally indicate that an upstream stage has not been completed.

## Suggested workflows

For a new dataset pilot, follow [limited cross-dataset QA](experiments/limited-cross-dataset-qa.md). Validate preparation before inference and validate records after generation. Semantic judging is explicit and changes the label variant; retain that distinction in reports.

For full target-dataset comparisons, review [TriviaQA generalization](experiments/module35-triviaqa.md), [HotpotQA generalization](experiments/module36.md), and [essential baselines](experiments/module38.md). Those workflows have stronger artifact and sample-count requirements than the pilot.

For Natural Questions, prepare source rows with Module 01, generate and label answers with Modules 02–03, then inspect the extraction/PCA/graph options in Modules 04–06 before selecting a model. Some training scripts assume fixed preprocessed artifacts and sample counts. Save commands and configurations alongside outputs rather than relying on defaults alone.

## Reporting checklist

- Identify the dataset, split roster, generator, and correctness-label definition.
- Fit preprocessing on training data and retain its provenance.
- Select thresholds and hyperparameters using validation data.
- Report test metrics with seeds and uncertainty where supported.
- Distinguish measurements read from saved artifacts from results reproduced in a new environment.
- Record Python/package versions and hardware for each new run.
