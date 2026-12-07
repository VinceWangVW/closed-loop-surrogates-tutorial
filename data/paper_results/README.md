# Paper result subsets

These tables reproduce the paper-scale panels from the v12 manuscript and the archived results at commit `e73c9aa441fc6a9165079eb690c83c7fc634eb32`. The tutorial reads the tables to draw the figures. [Paper results at the pinned commit](https://github.com/VinceWangVW/closed-loop-surrogates/tree/e73c9aa441fc6a9165079eb690c83c7fc634eb32/results)

| File | Archived cohort and plotted quantities |
| --- | --- |
| `fresh_seed_curves.csv` | Figure 2(a,b), 576 natural DPC fits across P1–P4, three operator families, four excitation tiers and 12 seeds per combination. Curves show finite-readout medians and interquartile ranges. Two original response-agreement cells are blank. Each one-step error is divided by the routine-tier median for its own platform and family before pooling. |
| `p1_fno_outcomes.csv` | The 48 P1 FNO outcomes compared with the tutorial. Join to the P1 FNO subset of `fresh_seed_curves.csv` on `unit_id`. The archived categories use the paper's matched-method truth reference. |
| `intervention_outcomes.csv` | Figure 2(c,d), 64 paired DPC designs across 41 clusters from the primary cohort. Every selected natural design missed the near-optimal cutoff. The CSV preserves its outcome and held-out one-step error under all three interventions. |
| `matched_gates.csv` | Figure 3(c), the debiased gate and ten checks by method, matched in deployment count within platform and family. Neural FQE covers P2–P4. The gate headline denominators count harmful designs across P1–P4. Expected harmful counts account for ties. The two nominal-excitation rows record the paper's separate comparison. |
| `deployment_rules.csv` | Figure 4(c), nine rules on 240 excited fresh-seed clusters and 720 candidate models. The checked redesign rule deploys redesigned LR. Its ordinate is attained improvement divided by attainable improvement under the paper's reference. Its abscissa counts clusters with a harmful deployment. |
| `theory_harmful_prices.csv` | Figure 8, 369 complete repricings of harmful DPC designs. Shares divide the response term and combined anchor term by the signed error. The formula for dominance compares the negative contributions of response, anchor and interaction for each `D < 0` design. The denominator retains the one redesigned harmful case whose prediction error was positive. |
| `manuscript_headlines.csv` | Six exact intervention and theory headline checks from the paper's numerical crosswalk. |

CSV cells retain the original strings. [`manifest.json`](manifest.json) records the source paths and SHA256 digests of the source blobs, upstream plotting scripts, extracted CSVs and v12 manuscript source. [`extract.py`](extract.py) reads the pinned Git objects and recreates the files with Python's standard library. Run from the tutorial repository root, with a checkout that contains the pinned commit and the v12 source archive.

```bash
python data/paper_results/extract.py path/to/closed-loop-surrogates \
    --manuscript path/to/paper_v12_arxiv_final_source.zip \
    --output build/paper-extract
```

Compare the regenerated CSVs and manifest byte for byte. The optional `--manuscript` argument adds the source archive and `main.tex` checksums to the manifest. The figure code in `src/cls_tutorial/paper_figures.py` applies the transforms documented in the manifest.

The original results are by Wenshuo Wang, *On the Reliability of Neural Surrogates for Control: From Closed-Loop Data*. The tutorial selects rows and columns and redraws the figures. The source data, these extracts and their adapted figures are available under [CC BY 4.0](LICENSE-DATA).
