# Done Too Soon

**Anytime-valid completion verification for agentic AI-native 6G networks**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/done-too-soon/blob/main/notebooks/reproduce_colab.ipynb)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Results: CC BY-SA 4.0](https://img.shields.io/badge/results-CC%20BY--SA%204.0-lightgrey.svg)](DATA_LICENSE.md)
<!-- After the first GitHub release, paste the Zenodo DOI badge on the next line. -->

Code, deterministic data split, episode-level results and figures for the paper

> **Done Too Soon: Anytime-Valid Completion Verification for Agentic AI-Native 6G Networks**<br>
> Murteza Hanoon Tuama. Manuscript submitted for publication, 2026.

Every table and figure in the paper is regenerated from four public datasets by one command, and the
re-computed numbers are checked against the published ones.

## The problem in one paragraph

An LLM agent that manages a 6G network closes its own loop: it reads an operator intent, changes the
configuration, watches the KPIs and finally reports that the intent is fulfilled. If it re-checks the KPI
stream after every sample and says "done" as soon as the running compliance reaches the target, it is running
a sequential test without any correction, and it declares most failing intents fulfilled. The paper measures
this on real network data, proves a lower bound on the number of independent samples that any honest "done"
needs, and proposes a completion verifier (a test by betting on blocks of calibrated length) that stays valid
however often the agent looks.

## Main results

Held-out units only, α = 0.05, 72,092 intent episodes of which 34,030 fail. A false declaration is a failing
intent that the rule declares fulfilled.

| Completion rule | A: operator PM, 1 h | B: n78 lab, 1 s | C: 6G mobility, ~0.1 s | D: n41 under interference, 1 s |
|---|---:|---:|---:|---:|
| Peek (re-check after every sample) | 88.4 % | 81.3 % | 85.2 % | 90.7 % |
| Single short look | 28.3 % | 28.8 % | 30.7 % | 39.9 % |
| Peek + fixed-n Wilson interval | 6.4 % | 13.1 % | 49.4 % | 29.4 % |
| Wald's SPRT | 0.7 % | 7.4 % | 32.4 % | 13.3 % |
| Page's CUSUM | 2.8 % | 19.6 % | 76.2 % | 51.2 % |
| Betting test, no blocking | 1.9 % | 7.7 % | 37.9 % | 13.5 % |
| **Proposed verifier** | **0.18 %** | **1.34 %** | **0.0 %** | **0.0 %** |
| Proposed verifier: power | 37.3 % | 44.5 % | 0.2 % (abstains) | 22.3 % |
| Proposed verifier: median time to declare | 102 h | 144 s | – | 231 s |

Full numbers: Table 4 of the paper and `results/summary_pooled.csv`. An open LLM (Qwen2.5-1.5B-Instruct)
placed in the "goal completed?" node made the opposite error: it waited on almost every episode and closed only
5.8 % of the fulfilled intents (Table 5, `llm_results/`).

## Reproduce the results

### Option 1: in the browser, nothing to install

Click **Open in Colab** above, then **Runtime → Run all**. The notebook downloads the data, re-runs everything
(about 3 minutes of computation after the download) and ends with `REPRODUCED` when every re-computed table is
identical to the published one.

### Option 2: on your own computer

Python 3 and an internet connection for the first run.

```bash
git clone https://github.com/YOUR-USERNAME/done-too-soon.git
cd done-too-soon
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` downloads the four datasets at the exact versions used, re-runs the whole evaluation and redraws
all figures into `rerun/`, then compares the new tables with the published ones in `results/`.

### Option 3: one step at a time

```bash
python download_data.py                            # the four datasets, pinned versions, into data/
python run_experiments.py data rerun/results       # about 3 minutes on one CPU core
python figures.py data rerun/results rerun/figures # Figure1_... to Figure8_..., named as in paper_figs/
```

Any output folder works and is created if needed; a new name keeps the published files untouched.

### The LLM-in-the-loop experiment (Section 7.8, Table 5)

It needs a GPU and takes about 20 minutes on a free Colab T4; the last section of the Colab notebook runs it.
Locally:

```bash
pip install -r requirements-llm.txt
python llm_agent_experiment.py data results rerun/llm_results --model Qwen/Qwen2.5-1.5B-Instruct --per_tier 200 --batch 16
```

The 800 sampled episodes (100 failing and 100 fulfilled per tier, fixed seed) and the KPI readings shown to the
model are packaged in `results/llm_inputs_p200_s0.json.gz`, so this step does not need the raw datasets
(`--per_tier 50` uses the lighter sample in `llm_inputs_p50_s0.json.gz`).
Decoding is greedy, but GPU arithmetic can differ slightly between hardware and library versions, so a few
borderline answers may change.

## Data

| Tier | Dataset | Time step | Version used | Licence |
|---|---|---|---|---|
| A | [COOPER](https://huggingface.co/datasets/CelfAI/COOPER): synthetic operator PM counters, 84 cells | 1 h | revision `f4c05eb` | Apache-2.0 (dataset card) |
| B | [BubbleRAN Open Telco Datasets](https://github.com/bubbleran/open-telco-datasets): RAN KPI and configuration, n78 | 1 s | commit `fa4e333` | CC BY-SA 4.0 |
| C | [6G-MOBKPI](https://doi.org/10.5281/zenodo.14635635): 6G-SANDBOX Málaga, mobility | ~100 ms | Zenodo record 14635635, v1 | CC BY 4.0 |
| D | [BubbleRAN Open Telco Datasets](https://github.com/bubbleran/open-telco-datasets): persistent interference, n41 | 1 s | commit `fa4e333` | CC BY-SA 4.0 |

The raw datasets are **not** copied into this repository: they belong to their authors and keep their licences.
`download_data.py` fetches them at the pinned versions. See [`data/README.md`](data/README.md) for the layout,
for manual download and for how to cite each dataset.

## Repository layout

```
verify.py                 completion rules (peek, peek + Wilson CI, single look, SPRT, CUSUM,
                          betting verifier) and the integrated autocorrelation time
run_experiments.py        loaders, intents, deterministic split, calibration, evaluation
figures.py                all figures of the paper
llm_agent_experiment.py   an open LLM as the "goal completed?" node (Section 7.8)
download_data.py          downloads the four datasets at pinned versions
reproduce.py              one command: download, re-run, redraw, compare
notebooks/                reproduce_colab.ipynb
results/                  published outputs of the main run (table below)
llm_results/              published outputs of the LLM experiment
paper_figs/               Figures 1 to 8 of the paper, PNG (300 dpi) and PDF
data/                     raw datasets are downloaded here (not versioned)
```

| File | Content | Paper |
|---|---|---|
| `results/summary_pooled.csv` | false declarations, power and median time to declare, by tier and rule | Table 4 |
| `results/summary_by_kpi.csv` | the same, for each KPI | Section 7 |
| `results/calibration.csv` | every block length and bet setting tried on the calibration units | Section 6 |
| `results/meta.json` | per tier: units, block lengths b0, selected settings, floors, episode counts | Sections 4 to 6 |
| `results/episodes.csv.gz` | one row per held-out episode (72,092), with every rule's declaration time | Section 7 |
| `results/cooper_kpis.csv.gz` | the hourly KPIs of the 84 COOPER cells, as computed from the raw counters | Section 6, Figure 2 |
| `results/figure_facts.json` | numbers quoted in the text about Figures 2 and 4 | Sections 7.1, 7.3 |
| `results/llm_inputs_p*_s0.json.gz` | the sampled episodes and the readings given to the LLM | Section 7.8 |
| `llm_results/llm_summary.csv` | the LLM agent next to the peeking rule and the verifier | Table 5 |
| `llm_results/llm_episodes.csv` | the 800 LLM episodes, with the time at which the LLM said DONE (empty if never) | Table 5 |
| `paper_figs/` | Figures 1 to 8, PNG (300 dpi) and PDF | Figures |

## How the run is kept deterministic

- The main evaluation uses no random numbers.
- Units (cells or runs) are sorted and assigned alternately to calibration and evaluation within each file type.
  Tier D has only two recordings, so each is cut in time: first halves calibrate, second halves are evaluated.
- Calibration units only choose the block length and the bet setting; every reported number comes from
  evaluation units.
- The LLM sample is drawn with a fixed seed and decoded greedily.
- `reproduce.py` makes Windows report relative paths with `/`, so the split is the same on every system.

## Citation

If you use this code or its results, please cite the paper:

```bibtex
@unpublished{tuama2026donetoosoon,
  author = {Tuama, Murteza Hanoon},
  title  = {Done Too Soon: Anytime-Valid Completion Verification for Agentic AI-Native 6G Networks},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```

GitHub's **Cite this repository** button, built from `CITATION.cff`, gives the citation of the code itself. The
Zenodo DOI of the archived code will be added here after the first release. Please also cite the datasets you
use (see `data/README.md`).

## Licence

- Code: [MIT](LICENSE).
- Results, figures and LLM outputs (`results/`, `llm_results/`, `paper_figs/`): [CC BY-SA 4.0](DATA_LICENSE.md),
  because part of them derives from the BubbleRAN datasets, which are CC BY-SA 4.0.
- The raw datasets keep their own licences (see the table above).

## Acknowledgements

Thanks to the authors of COOPER, of the BubbleRAN Open Telco Datasets and of 6G-MOBKPI (6G-SANDBOX project,
HORIZON-SNS-JU-2022, grant agreement 101096328) for releasing their data.

## Contact

Murteza Hanoon Tuama, Department of Computer Techniques Engineering, Imam Al-Kadhim (A.S.) University College, Maysan, Iraq.
murtezahanoon@iku.edu.iq · ORCID [0009-0006-2357-5159](https://orcid.org/0009-0006-2357-5159)
