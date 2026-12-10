# Community detection in AI-agent social networks: Moltbook

Code for the paper

> Jenan Moosa. *Community detection in AI-agent social networks: A comparative study of Moltbook.* arXiv preprint, 2026.

The paper compares ten community detection algorithms on two Moltbook reply networks (AI agents) and a Bluesky reply network (humans) from the same 30 days, 28 January to 27 February 2026. It tests the communities against degree-preserving null models, across random seeds, on benchmark networks calibrated to Moltbook, and against stochastic block models.

[![arXiv](https://img.shields.io/badge/arXiv-2612.14793-b31b1b.svg)](https://doi.org/10.48550/arXiv.2612.14793)

## Paper
This repository accompanies our paper:
**[Community detection in AI-agent social networks: A comparative study of Moltbook.](https://doi.org/10.48550/arXiv.2612.14793)**

## Citation
If you use this code or data, please cite:

```bibtex
@misc{moosa2026communitydetectionaiagentsocial,
      title={Community detection in AI-agent social networks: A comparative study of Moltbook}, 
      author={Jenan Moosa},
      year={2026},
      eprint={2612.14793},
      archivePrefix={arXiv},
      primaryClass={cs.SI},
      url={https://arxiv.org/abs/2612.14793}, 
}
```

**This repository contains code only, no data.** All data come from public sources (below).

## Data

| Network | Source | How to obtain |
|---|---|---|
| MoltGraph (main) | Mukherjee, Akcora & Kantarcioglu (2026), [doi:10.1145/3786335.3813177](https://doi.org/10.1145/3786335.3813177) | Download the MoltGraph dump from its authors' release ([Hugging Face: kunmukh/MoltGraph](https://huggingface.co/datasets/kunmukh/MoltGraph)) and export the 30-day window as described below. |
| Replication network | Hou & Ji (2026), [github.com/zji90/moltbook](https://github.com/zji90/moltbook) | Download `moltbook_edges_clean.csv` from their repository; it is not redistributed here. |
| Bluesky (human baseline) | Bluesky public APIs | Collect your own sample with `collect_bluesky.py`. The pseudonymised data used in the paper are not shared, to protect the users. |

### Input format

Every network is read from two files in one folder, `<prefix>_edges_30d.csv` and `<prefix>_nodes_30d.csv`:

- **edges:** `agent_a, agent_b, n_interactions, first_ts, last_ts`, one row per undirected pair of accounts that replied to each other at least once in the window, with self-replies removed.
- **nodes:** `agent, n_posts, n_comments, n_spam, main_submolt` (the last three are used only for descriptive analyses on MoltGraph; the preparation scripts fill them with placeholders for the other networks).

For MoltGraph, keep posts and comments created in [2026-01-28, 2026-02-27) UTC; each comment links its author to the author of the parent comment, or of the post for a top-level comment (Section 3.1 of the paper). This gives 11,133 agents and 57,326 pairs, with a giant component of 8,997 agents and 57,315 edges.

## Installation

Python 3.10 or later:

```
pip install -r requirements.txt
```

The block models (scripts 21) need [graph-tool](https://graph-tool.skewed.de/), which is installed with conda, best in its own environment:

```
conda create -n gt -c conda-forge graph-tool pandas networkx scikit-learn
```

## Running the analyses

All files are in the top folder. Run the numbered scripts from a working folder that holds your `data/`. Each writes CSV files to its `--out` folder and skips work already done, so it can be stopped and restarted.

| Script | What it does | Paper |
|---|---|---|
| `01_prepare_subwindow.py` | 17–26 February MoltGraph sub-window | Sec. 3.1, appendix tables |
| `02_prepare_houji.py` | converts the Hou & Ji edge list | Sec. 3.1 |
| `03_prepare_bluesky.py` | builds the Bluesky network from the collector's output | Sec. 3.1 |
| `10_run_algorithms.py` | all algorithms, three network versions, seeds, null models, resolution sweep, consensus clustering | Table 4, Fig. 3b–c, appendix |
| `11_run_robustness_lfr.py` | hub removal, edge resampling, fixed-k checks, LFR benchmark (MoltGraph) | Figs. 3a and 4, appendix |
| `20_save_null_graphs.py` | randomised networks for the block-model null | Table 5 |
| `21_fit_block_models.py` | degree-corrected, nested and planted-partition block models (graph-tool environment) | Table 5, Fig. 2 |
| `22_block_model_summary.py` | groups, edges inside groups, η², description-length advantage | Table 5, Fig. 2 |
| `30_weekly.py` | weekly networks and continuity of communities | Sec. 4.1 |
| `31_density_matched.py` | Bluesky thinned to MoltGraph's mean degree | Table 4 |
| `32_snowball_bias.py` | direction of snowball-sampling bias, tested on MoltGraph | App. A |
| `33_cnm_reproduction.py` | reproduces the CNM result of Hou & Ji | Sec. 4.2 |

Example, for MoltGraph:

```
python 10_run_algorithms.py   --data data/moltgraph --out results/moltgraph
python 11_run_robustness_lfr.py --data data/moltgraph --out results/moltgraph
python 20_save_null_graphs.py --data data/moltgraph --out results/moltgraph
conda run -n gt python 21_fit_block_models.py --data data/moltgraph --out results/moltgraph --nulls
python 22_block_model_summary.py --data data/moltgraph --out results/moltgraph
python 30_weekly.py           --data data/moltgraph --out results/moltgraph
python 32_snowball_bias.py    --data data/moltgraph --out results/moltgraph
```

and for the other networks (10 null models, parts A and D; block models with 3 seeds):

```
python 10_run_algorithms.py --data data/houji   --prefix houji   --out results/houji   --parts AD --nulls 10 --skip-cnm
python 10_run_algorithms.py --data data/bluesky --prefix bluesky --out results/bluesky --parts AD --nulls 10
conda run -n gt python 21_fit_block_models.py --data data/bluesky --prefix bluesky --out results/bluesky --seeds 3
python 31_density_matched.py --data data/bluesky --prefix bluesky --out results/bluesky
```

The full MoltGraph computation takes several hours on a laptop; the null models and the LFR benchmark take the most time.

## Code layout

The numbered scripts (`01_`–`33_`) run the analyses; the other modules hold the shared code:

- `algorithms.py`: the ten algorithms behind one interface (NetworkX, python-igraph, leidenalg, scikit-learn)
- `metrics.py`: modularity, conductance, community sizes, stability (NMI between seeds), agreement with submolts
- `pipeline.py`: network versions, algorithm runs, null models, resolution sweep, consensus clustering
- `experiments2.py`: hub removal, edge resampling, fixed-k checks, LFR benchmark
- `sbm_runs.py`: stochastic block models (graph-tool)
- `human_networks.py`: builds the Bluesky network with the MoltGraph rules
- `collect_bluesky.py`: Bluesky collector (standard library only)

## Bluesky collector and privacy

`collect_bluesky.py` samples Bluesky accounts by snowball sampling from seed handles listed in a file `seeds.txt` (one per line, not included), through Bluesky's public APIs, without login. For each reply in the window it stores only the timestamp, a self-reply flag and keyed-hash (HMAC-SHA256) pseudonyms of the accounts and posts involved; no text, profiles, likes or follows. The secret key (`bluesky_salt.txt`) and the resume file (`bluesky_state.json`), which holds real identifiers, are created locally and must never be shared. Please respect Bluesky's terms and the privacy of its users if you use it.

## Citation

If you use this code, please cite the paper (citation details will be added when the arXiv identifier is available).

## License

MIT (see `LICENSE`).
