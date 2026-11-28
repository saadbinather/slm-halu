# Experiment scripts

Run these entry points from the repository root. Numbering preserves the research history and shared-file imports; repeated module numbers denote separate experiments.

See the [experiment guide](../docs/experiment-guide.md) for prerequisites and the [main README](../README.md) for setup.

| Module | Script | Purpose |
| --- | --- | --- |
| 01 | [01_prepare_nq.py](01_prepare_nq.py) | Prepare NQ |
| 02 | [02_generate_answers.py](02_generate_answers.py) | Generate answers |
| 03 | [03_label_answers.py](03_label_answers.py) | Label answers |
| 04 | [04_extract_hidden_states.py](04_extract_hidden_states.py) | Extract hidden states |
| 05 | [05_fit_pca.py](05_fit_pca.py) | Fit PCA |
| 06 | [06_build_graphs.py](06_build_graphs.py) | Build graphs |
| 07 | [07_train_baselines.py](07_train_baselines.py) | Train baselines |
| 08 | [08_train_epigraph.py](08_train_epigraph.py) | Train epigraph |
| 09 | [09_shuffled_edges.py](09_shuffled_edges.py) | Shuffled edges |
| 10 | [10_early_detection.py](10_early_detection.py) | Early detection |
| 11 | [11_t0_all_layer_mlp.py](11_t0_all_layer_mlp.py) | T0 all layer MLP |
| 12 | [12_t0_all_baselines.py](12_t0_all_baselines.py) | T0 all baselines |
| 13 | [13_t0_layerwise_probes.py](13_t0_layerwise_probes.py) | T0 layerwise probes |
| 14 | [14_t0_multiseed.py](14_t0_multiseed.py) | T0 multiseed |
| 15 | [15_layer_time_heatmap.py](15_layer_time_heatmap.py) | Layer time heatmap |
| 16 | [16_paired_uncertainty.py](16_paired_uncertainty.py) | Paired uncertainty |
| 17 | [17_collect_paper_details.py](17_collect_paper_details.py) | Collect paper details |
| 18 | [18_check_val_counts.py](18_check_val_counts.py) | Check val counts |
| 19 | [19_verify_results.py](19_verify_results.py) | Verify results |
| 20 | [20_make_paper_figures.py](20_make_paper_figures.py) | Make paper figures |
| 21 | [21_extract_transitions.py](21_extract_transitions.py) | Extract transitions |
| 22 | [22_fit_transition_pca.py](22_fit_transition_pca.py) | Fit transition PCA |
| 23 | [23_build_transition_graphs.py](23_build_transition_graphs.py) | Build transition graphs |
| 24 | [24_train_transition_graph.py](24_train_transition_graph.py) | Train transition graph |
| 25 | [25_train_transition_gcn.py](25_train_transition_gcn.py) | Train transition GCN |
| 25 | [25_transition_probing.py](25_transition_probing.py) | Transition probing |
| 26 | [26_compare_state_transition_mlp.py](26_compare_state_transition_mlp.py) | Compare state transition MLP |
| 27 | [27_train_neural_sheaf.py](27_train_neural_sheaf.py) | Train neural sheaf |
| 28 | [28_train_graph_wavelet.py](28_train_graph_wavelet.py) | Train graph wavelet |
| 29 | [29_train_stg_mamba.py](29_train_stg_mamba.py) | Train stg mamba |
| 30 | [30_train_path_signature.py](30_train_path_signature.py) | Train path signature |
| 31 | [31_validate_path_signatures.py](31_validate_path_signatures.py) | Validate path signatures |
| 32 | [32_depth_time_signatures.py](32_depth_time_signatures.py) | Depth time signatures |
| 33 | [33_prepare_triviaqa.py](33_prepare_triviaqa.py) | Prepare TriviaQA |
| 33 | [33_train_sequence_baselines.py](33_train_sequence_baselines.py) | Train sequence baselines |
| 33 | [33_triviaqa_pipeline.py](33_triviaqa_pipeline.py) | Triviaqa pipeline |
| 34 | [34_path_signature_permutations.py](34_path_signature_permutations.py) | Path signature permutations |
| 34 | [34_prepare_hotpotqa.py](34_prepare_hotpotqa.py) | Prepare HotpotQA |
| 35 | [35_generate_t0_qa.py](35_generate_t0_qa.py) | Generate t0 qa |
| 35 | [35_prepare_limited_qa.py](35_prepare_limited_qa.py) | Prepare limited qa |
| 35 | [35_triviaqa_generalization.py](35_triviaqa_generalization.py) | Triviaqa generalization |
| 36 | [36_hotpotqa_generalization.py](36_hotpotqa_generalization.py) | Hotpotqa generalization |
| 36 | [36_triviaqa_mlp.py](36_triviaqa_mlp.py) | Triviaqa MLP |
| 37 | [37_hotpotqa_mlp.py](37_hotpotqa_mlp.py) | Hotpotqa MLP |
| 38 | [38_complete_baselines.py](38_complete_baselines.py) | Complete baselines |
