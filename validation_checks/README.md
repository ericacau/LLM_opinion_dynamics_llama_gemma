# validation_checks

Code for the analyses added in the second review round. All scripts read the logs in `results/` and the networks in `data/`, and they find both from their own location. It sits at the root of the repository:

```
<repository root>/
├── LLM_OD_model/         simulator (llm_network/), networks (data/min*/PAH-min*-h*.csv), initial agents (sample_data/)
├── results/              gemma_res_r1/, llama_res_r1/  (extracted results.zip, see the main README)
└── validation_checks/    this folder
```

Requirements: Python ≥ 3.10, `numpy`, `pandas`, `pyarrow`, `scipy`, `networkx`, `matplotlib`.
Every command below can be run from any working directory.

## 1. Answer parsing and update rule (Appendix F)

| Step | Command | Output |
|---|---|---|
| Parse all logs into one table | `python validation_checks/extract.py` | `data/interactions.parquet`, `data/file_checks.csv` |
| Keyword tables, ambiguous answers, rule checks (Tables 5–8) | `python validation_checks/analyze.py` | `out/*.csv`, `out/tables.md` |
| Discussant answer split in debates between agents who disagree | `python validation_checks/answer_split.py` | printed |
| Opinion changes lost or gained by each parsing case | `python validation_checks/flips_by_cause.py` | printed |
| Interaction checks (overwrites, Opponent load by degree) | `python validation_checks/interaction_checks.py` | `out/interaction_checks.csv`, `out/opponent_load_by_degree.csv` |
| Template markers and answer lengths | `python validation_checks/extra_checks.py` | `out/template_markers.csv`, `out/length_stats.csv` |
| Gemma answers containing `[/INST]` | `python validation_checks/count_inst_disagreeing.py` | printed |
| Example answers quoted in Appendix F | `python validation_checks/extract_examples.py` | printed |
| Base vs neighborhood-aware prompts | `python validation_checks/prompt_diff.py` | `prompt_diff.md` |
| Unit test of the parsing in `MonitorVLLM` | `python validation_checks/test_monitor_vllm_parsing.py` | pass/fail |

`common.py` holds the shared parsing functions and the update rule. Run `extract.py` first, because the other scripts read its parquet file.

## 2. Manual annotation of the parsed answers (`annotation/`)

- `build_annotation_sample.py` draws the stratified sample: `annotation/annotation_sheet.csv` (labels hidden) and `annotation/annotation_key.csv` (parser labels).
- `annotation_sheet_A.csv` and `annotation_sheet_B.csv` hold the two annotators' labels.
- `INSTRUCTIONS.md` is the protocol given to the annotators.
- To compute inter-annotator agreement and parser accuracy:
  `python validation_checks/annotation/score_two_annotators.py validation_checks/annotation/annotation_sheet_A.csv validation_checks/annotation/annotation_sheet_B.csv`

## 3. Surrogate kernel model (`surrogate/`, Appendix "Surrogate model")

The LLM is replaced by the empirical transition kernel estimated from the logs and simulated with the same protocol: random order, one random neighbor per agent, and batched updates.

```bash
python validation_checks/surrogate/extract.py EXT                     # per-interaction kernel data from results/
python validation_checks/surrogate/surrogate.py EXT LLM_OD_model/data SIM 100      # K0 / K1 surrogate, 100 runs per configuration
python validation_checks/surrogate/surrogate.py EXT LLM_OD_model/data SIM 100 k2   # K2 variant (5 neighborhood bins)
python validation_checks/surrogate/stats.py   EXT SIM OUT             # Welch tests, Bonferroni over 15 configurations -> surrogate_tests.csv
python validation_checks/surrogate/compare.py EXT SIM OUT             # surrogate vs LLM final mean opinion -> surrogate_vs_llm.csv
python validation_checks/surrogate/figure.py  EXT SIM OUT             # surrogate_vs_llm.pdf
python validation_checks/surrogate/realizations.py EXT REAL 100  20 20   # 20 new PAH networks x 20 runs, N = 100
python validation_checks/surrogate/realizations.py EXT REAL 1000 5  10   # 5 new PAH networks x 10 runs, N = 1000
python validation_checks/surrogate/real_analysis.py EXT SIM REAL OUT  # realizations_summary.csv
python validation_checks/surrogate/real_figure.py   EXT SIM REAL OUT  # realizations.pdf
python validation_checks/surrogate/claims.py REAL                     # qualitative claims, realization by realization
```

`EXT`, `SIM`, `REAL` and `OUT` are output folders of your choice. `pah.py` generates the new networks (BA-homophily, Karimi et al. 2018). Seeds are fixed. The CSV and PDF files in the folder are the outputs reported in the paper (10 LLM runs per configuration, including the completed run 9 below).

Saved outputs (`surrogate/outputs/`), so the figures and tables can be rebuilt without rerunning the simulations: pass `outputs/sim` as `SIM` and `outputs/realizations` as `REAL`.

- `sim/{model}_{cond}_{kernel}_min{m}_h{h}.npy`: surrogate runs on the paper's networks, as an array of shape (run, iteration 0–100, opinion 0–6) giving the number of agents in each opinion. `kernel` is K0, K1 or K2; the `_loo` variants estimate the kernel without the network being simulated.
- `realizations/{model}_{cond}_N{N}_min{m}_h{h}.npz`: surrogate runs on new networks. `fin` (realization, run) is the final mean opinion; `traj` (realization, iteration) is the mean trajectory; `dist` (realization, opinion) is the final opinion distribution.
- The same files also hold the **new networks**: `edges` (realization, edge, 2) lists node pairs, and `minority` (realization, node) marks the Strongly Agree group with 1. That is 20 networks per configuration at N = 100 and 5 at N = 1000, generated separately for each model and condition. Rerunning `realizations.py` reproduces these files exactly.

## 4. Decomposition of the opinion shift by update rule (`decomposition/`, Discussion)

| Step | Command | Output |
|---|---|---|
| Split the change in mean opinion into Discussant ACCEPT, Discussant REJECT (backfire), Opponent updates and overwritten updates | `python validation_checks/decomposition/mech.py` | `mechanism_split_mean_opinion.csv` |
| Same split per iteration (Llama, base, min 0.5) | `python validation_checks/decomposition/mech2.py` | printed |
| Same split for one configuration, straight from its 10 log files | `python validation_checks/decomposition/decomp_cfg.py results/.../*_PAH-min0.1-h0.25.jsonl` | printed |
| Agent-level table: degree, group, start and end opinion (`llama_base`, `llama_neigh`, `gemma_neigh`) | `python validation_checks/decomposition/hubs.py llama_base` | `out/agents_*.csv`, `out/iter1_*.csv` |
| Role of hubs and degree-matched comparison | `python validation_checks/decomposition/hubs_an.py` | `network_hubs.csv`, `degree_matched_*.csv` |

`mech.py` and `mech2.py` read `data/interactions.parquet` from step 1.

## Note on the logs

Run 9 of Gemma (neighborhood-aware, min 0.1, h 0.25) was incomplete in the previous version of the record (4,800 of 10,000 interactions). The completed run is in `validation_checks/results_patch/gemma_res_r1/`; copy it over the file of the same name in `results/gemma_res_r1/` before running the scripts. All numbers in the paper use it.
