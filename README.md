# How closed-loop logs shape the controllers we design

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VinceWangVW/closed-loop-surrogates-tutorial/blob/main/tutorial.ipynb)
[![Paper code and data](https://img.shields.io/badge/paper-closed--loop--surrogates-7d1a1d.svg)](https://github.com/VinceWangVW/closed-loop-surrogates)
[![Data: Zenodo](https://img.shields.io/badge/data-Zenodo-1682d4.svg)](https://doi.org/10.5281/zenodo.24892326)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)

A short, runnable companion to *On the Reliability of Neural Surrogates for Control: From Closed-Loop Data*. On the paper's first benchmark, a Fourier neural operator is trained on the closed-loop logs of an incumbent controller, a feedback gain is designed through it with [NeuroMANCER](https://github.com/pnnl/neuromancer)'s differentiable predictive control (DPC), and every gain is checked on the true plant. Each section runs a small live experiment and then shows the matching result at paper scale.

<p align="center"><img src="assets/slides/00-question.png" width="100%" alt="Closed-loop logs, neural surrogate, designed gain and true plant, with the three questions"></p>

## What the notebook shows

| Question | Live P1 experiment | Paper scale |
| --- | --- | --- |
| **Q1 · Mechanism.** What makes the designed controller fail? | The log-trained surrogate predicts held-out logs to 0.28%, yet its DPC diverges. Its action response at the controller's queries has almost no component along the plant's (c = 0.004). Replacing only the response makes DPC near-optimal; replacing only the anchor lowers held-out error and still diverges. | Replacing the response makes 54 of 64 designs near-optimal, replacing the rest 1 of 64. |
| **Q2 · Prediction.** Can the logs warn us before deployment? | Standard off-policy evaluation predicts a 41% improvement. On the surrogate debiased from the logs, the same gain's predicted cost ratio is 9.18 × 10¹⁵, and the gate keeps the incumbent. | The gate admits 1 of 179 harmful LR and 2 of 215 harmful DPC designs, against 32–107 and 31–134 for ten common checks. |
| **Q3 · Mitigation.** Can we redesign without new data? | DPC redesigned on the debiased surrogate is near-optimal. | The deployment rule is harmful in 1 of 240 data clusters and attains 84% of the attainable improvement. |
| **Theory.** Why is the price wrong? | An exact decomposition attributes the natural design's error to the response term. | 351 of 356 harmful designs are response-dominated. |

<p align="center"><img src="assets/slides/06a-walkthrough-costs.png" width="100%" alt="True plant cost of the incumbent, natural DPC, solver-trained DPC, the two interventions and the redesign"></p>

## Run

**Colab.** Click the badge above and choose **Runtime → Run all**. The first cell installs the pinned environment in about 3 minutes. On Colab's default CPU runtime, the whole notebook takes about 80 minutes.

**Locally** (Python 3.13 on Linux or Apple silicon macOS):

```sh
git clone https://github.com/VinceWangVW/closed-loop-surrogates-tutorial.git
cd closed-loop-surrogates-tutorial
python3.13 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab tutorial.ipynb
```

On Ubuntu ARM64, install a C++ compiler first (`sudo apt-get install g++`; `export CC=gcc CXX=g++`) for the pinned `diffcp` dependency.

| Mode | Time |
| --- | --- |
| Default: live walkthrough, stored excitation scan, two CPU cores | 12 min 17 s |
| Default on Colab's CPU runtime | about 80 min |
| `RECOMPUTE = True` in Section 4, two CPU cores | 68 min 55 s |

Numbers computed on other hardware can differ slightly from the stored outputs; every controller outcome and gate decision is the same.

The paper-scale figures read small extracts of the published results in [`data/paper_results`](data/paper_results/README.md); nothing is retrained. Figures are also exported to [`assets/slides`](assets/slides) as 16:9 PNG and SVG.

## Differences from the paper

The plant, logs, training schedule, controller design, pricing and outcome lines follow the paper. To run on a CPU in minutes, the FNO is a compact variant of the paper's (same width, Fourier blocks and modes, with one-channel nonlinearities and a scalar readout), selected on solver data alone before any log was fitted. The live scan reproduces the paper's outcome pattern across excitation tiers, with a steeper rise in response agreement. See [deviations.md](deviations.md) and the [recipe selection record](data/qualification/README.md).

## Citation

The paper: Wenshuo Wang, *On the Reliability of Neural Surrogates for Control: From Closed-Loop Data*, 2026. Code and data: [closed-loop-surrogates](https://github.com/VinceWangVW/closed-loop-surrogates) · [Zenodo](https://doi.org/10.5281/zenodo.24892326). The DPC rollout follows the structure of NeuroMANCER's [TI-DeepONet heat-equation example](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/examples/control/Part_7_TIDON_DPC_HEAT.py) by D. Roy Sarkar, J. Drgoňa and S. Goswami.
