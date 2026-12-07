---
jupyter:
  jupytext:
    formats: ipynb,md:myst
    text_representation:
      extension: .md
      format_name: myst
      format_version: 0.13
      jupytext_version: 1.19.1
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

```{code-cell} ipython3
import os

if os.environ.get("COLAB_RELEASE_TAG"):
    from pathlib import Path
    import runpy
    import subprocess

    url = "https://github.com/VinceWangVW/closed-loop-surrogates-tutorial.git"
    tag = "v1.0.0"
    checkout = Path("/content/closed-loop-surrogates-tutorial")
    if not checkout.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", tag, url, str(checkout)], check=True)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()

    if git("config", "--get", "remote.origin.url") != url or git("rev-parse", "HEAD") != git(
        "rev-parse", f"refs/tags/{tag}^{{commit}}"
    ):
        raise RuntimeError(f"{checkout} must be a checkout of {tag} from {url}")
    runpy.run_path(str(checkout / "tools" / "setup_colab.py"))["setup"](checkout)
```

# How closed-loop logs shape the controllers we design

## 0. The question

A neural surrogate is trained on data, a controller is designed by optimizing through it, and the controller then runs on the true plant. When the data are closed-loop logs recorded under an incumbent controller, the surrogate can predict held-out logs well and still lead the design to a controller that fails. This notebook reproduces the main results of the [paper](paper-reference.md) on its first benchmark, P1, through three questions:

- **Q1 · Mechanism.** What in the surrogate makes the designed controller fail?
- **Q2 · Prediction.** Can the logs alone tell us, before deployment, whether to deploy it?
- **Q3 · Mitigation.** Can we redesign the controller without collecting new data?

Sections 4–7 first run a small live experiment and then show the matching result at paper scale, read from the published result tables. The live parts, including two FNO fits and every controller design, take about 12 minutes on two CPU cores. The excitation scan in Section 4 reads stored results by default and can be recomputed with one switch. [Research repository](https://github.com/VinceWangVW/closed-loop-surrogates) · [Setup](README.md)

```{code-cell} ipython3
from pathlib import Path
import os, sys
from time import perf_counter
started = perf_counter()
for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[setting] = "2"
sys.path.insert(0, str(Path.cwd() / "src"))
```

```{code-cell} ipython3
from IPython.display import display
from cls_tutorial import experiment as ex, walkthrough as walk, scan
from cls_tutorial import online_figures as live, paper_figures as paper
from cls_tutorial.slides import show, style
from cls_tutorial.settings import RECIPE
backend = ex.configure_cpu()
style()
show(live.overview(), "00-question")
```

## 1. The plant and the reference

P1 is an unstable reaction–diffusion equation on $[0,1]$ with zero boundary values and three Gaussian actuators centered at 0.23, 0.51 and 0.78 (width 0.05):

$$u_t=u_{xx}+48u+\textstyle\sum_{j=1}^{3} g_j(x)\,a_j .$$

In 64 sine modes with zero-order hold at $\Delta t=0.01$, one step is linear, $q^+=Aq+Ba$, so the true response to every action is known. This is what lets us check each surrogate against the truth. The incumbent is a conservative linear feedback $a=K_{\mathrm{old}}q$ that places the first three closed-loop poles at 0.90, 0.95 and 0.50. Controllers are scored by the quadratic cost with $Q=I$ and $R=2\times10^{-5}I$ from smooth random initial states (Gaussian, covariance diagonal proportional to $((\pi k)^2+9)^{-2}$, unit trace).

```{code-cell} ipython3
sc = ex.scenario()
display(walk.references(sc).round(6))
```

Optimizing DPC on the true plant and solving the Riccati equation give the same cost, 3.725369, against 8.529332 for the incumbent. The truth-optimized DPC, the best of three runs on the same 256 test states, is the reference $J_{\mathrm{ref}}$.

## 2. Closed-loop logs

Each log records 100 trajectories of 100 steps under the incumbent with Gaussian dithering, $a=K_{\mathrm{old}}q+\delta$, where $\delta$ has per-actuator standard deviation $22.118\sigma$. The four levels are the paper's four LOG tiers: a routine log ($\sigma=0$, LOG0) and three dithering levels ($\sigma=0.0025$, 0.0158 and 0.04; LOG2–LOG4). Each successor state carries a small disturbance (standard deviation $2.805\times10^{-5}$). The figure compares the logged action deviations with the deviations a good controller asks the surrogate about: those of the reference DPC at the 64 largest design states.

```{code-cell} ipython3
logs = walk.all_logs(sc)
training_logs = {sigma: pair[0] for sigma, pair in logs.items()}
show(live.action_coverage(sc.plant, training_logs, sc.design_bank, sc.reference_gain), "02-action-coverage")
```

Dithering widens the logged band, but even the strongest log stays far from the controller's queries: the largest logged deviation is 4.52, the smallest query deviation 151. A surrogate trained on these logs will be asked about actions it has never seen.

## 3. Same model, different data

We train the same Fourier neural operator (FNO) twice: on the weak log ($\sigma=0.0025$) and on independent solver queries, whose states follow the design distribution and whose actions are independent Gaussians, as in the paper. Each training set has 10,000 transitions and a separate 2,000-transition holdout, and both fits use the same 500-epoch recipe, initialization and optimizer. The FNO is a compact variant of the paper's, chosen to fit a CPU budget ([differences from the paper](deviations.md)).

On each surrogate, NeuroMANCER designs a linear feedback gain by differentiable predictive control (DPC). A policy node and the frozen surrogate node form a 50-step closed-loop `System`, and Adam minimizes the quadratic cost (terminal weight $5Q$) through the rollout from 256 design states for 1,000 updates. The gain designed on the log-trained surrogate is the **natural DPC**. Every gain is priced on the true plant from 256 separate test states. As in the paper, a gain is **harmful** if its cost exceeds $1.01J_{\mathrm{old}}$ or a 400-step guard detects divergence, **near-optimal** if $J\le1.064J_{\mathrm{ref}}$, and a **tie** if its cost is within 1% of the incumbent's.

```{code-cell} ipython3
print(f"Backend: {backend}. Recipe: {RECIPE.name}, {RECIPE.epochs} epochs.")
pair = walk.design_pair(sc, logs)
display(walk.crossover(sc, pair).round(6))
show(live.closed_loop_fields(sc.plant, sc.evaluation_bank[0],
     walk.completed_gain(pair.natural), walk.completed_gain(pair.solver_design)), "03-closed-loop-fields")
```

The error columns give the one-step error on each held-out set, relative to the successor's RMS. Both surrogates predict their own held-out data to within 0.5%, and the solver-trained one is even less accurate on the logs (0.42% against 0.28%). Yet the natural DPC diverges from all 256 test states, while the solver-trained DPC costs 3.725375 against the reference 3.725369.

## 4. Q1 · What fails?

**Live P1.** Write the true step as $F(q,a)$ and the learned step as $\hat F(q,a)$, and split the learned step around the incumbent:

- the **anchor** $\hat F(q,K_{\mathrm{old}}q)$, the prediction along the incumbent's own actions, which the logs cover;
- the **action response** $\hat F(q,K_{\mathrm{old}}q+\delta)-\hat F(q,K_{\mathrm{old}}q)$, how the prediction moves when the action deviates, which on the plant is $B\delta$.

We probe the response with the deviations a better controller would make, $\delta=(K_{\mathrm{LR}}-K_{\mathrm{old}})q$ at the 64 largest-norm design states, where $K_{\mathrm{LR}}$ is the Riccati gain of a linear model fitted to each surrogate's own predictions under paired perturbations at the training states. The **response agreement** $c$ is the median of $\langle \hat F(q,K_{\mathrm{old}}q+\delta)-\hat F(q,K_{\mathrm{old}}q),\,B\delta\rangle/\|B\delta\|^2$: $c=1$ means the learned response matches the plant's along the probed direction, and $c=0$ means it has no component along it.

Two interventions locate the failure. **Response only** keeps the learned anchor and replaces the response by the true $B\delta$. **Anchor only** replaces the anchor by the true $F(q,K_{\mathrm{old}}q)$ and keeps the learned response. DPC is designed again on each.

```{code-cell} ipython3
interventions = walk.interventions(sc, pair)
display(walk.crossover(sc, pair, interventions).round(6))
```

Replacing only the response makes DPC near-optimal (3.725375). Replacing only the anchor lowers the held-out log error from 0.28% to 0.16%, yet $c$ stays at 0.004 and DPC still diverges from all 256 states. The failure lies in the action response, which held-out error does not measure.

**Excitation scan.** We repeat the experiment with four seeds at each level and compare with the paper's twelve P1 FNO designs per tier (the FNO slice of the paper's Figure 2a). H/S/N/T counts harmful (including divergence), safe but suboptimal, near-optimal and tie designs. The walkthrough case, seed 2027 at $\sigma=0.0025$, was fixed in advance. Set `RECOMPUTE = True` to rerun the 16 cases (about 55 minutes on two CPU cores).

```{code-cell} ipython3
RECOMPUTE = False
scan_rows = scan.run(sc, reuse=pair.log) if RECOMPUTE else scan.load()
p1_archive = paper.p1_fno_scan()
display(scan.display_table(scan_rows, p1_archive))
show(live.scan_response(scan_rows, p1_archive), "04a-scan-response")
show(live.scan_outcomes(scan_rows, p1_archive), "04b-scan-outcomes")
```

As in the paper, excitation changes the response and the outcome. At LOG0 and LOG2, $c$ stays near zero (tier median 0.003 at LOG2) and every natural DPC diverges. At LOG3 and LOG4, the median rises to 0.73 and 0.98; natural DPC first becomes safe at LOG3 and is near-optimal in every LOG4 case, the same pattern as the paper's twelve designs per tier. The one-step error barely moves, with medians from 0.27% to 0.38%. The tutorial's transition is steeper (median $c$ 0.73 against 0.31 at LOG3). Its compact FNO uses one-channel nonlinearities, which can change how fast gradient training learns the response, and the seeds and probe directions also differ.

**Paper scale.** Across the four PDEs, with the three architectures pooled per PDE, $c$ generally rises with excitation, while one-step error stays within about 10% of its routine-log value. In 64 paired designs whose natural DPC missed near-optimality, replacing only the response makes 54 near-optimal; replacing only the anchor, which cuts held-out error about eightfold, makes 1.

```{code-cell} ipython3
show(paper.response_curve(), "04c-paper-response")
show(paper.one_step_curve(), "04d-paper-one-step")
show(paper.interventions(), "04e-paper-interventions")
```

## 5. Q2 · Can the logs warn us before deployment?

**Live P1.** On a real system the true response is unknown, but dithering helps: it is independent of the state, so the logs identify the response along the dithered directions. Fit the incumbent $\hat K$ by regressing actions on the first eight state modes, and let $d=a-\hat Kq$ be the residual action. Regressing $q^+-\hat F(q,\hat Kq)$ on $d$ gives the estimated response $\hat G$ (ridge $10^{-12}\operatorname{tr}(D^\top D)/3$, where $D$ stacks the residual actions). The **debiased model** keeps the surrogate's anchor $\hat F(q,\hat Kq)$ and responds with $\hat Gd$.

Two predicted cost ratios use the 50-step running cost from the design states, relative to $\hat K$. On the natural surrogate the ratio is standard model-based off-policy evaluation (OPE). On the debiased model it is $\rho$, and the **gate** deploys a gain only if $\rho$ is finite and below 1. The true harm line and the guard still use the plant. The agreement $\kappa$ is $c$ computed against $\hat Gd$ instead of $B\delta$, so it needs only the logs; the paper uses $\kappa\ge0.31$ to predict near-optimal DPC. The gate abstains, keeping the incumbent, if the residual actions do not vary or the bootstrap relative standard error of the denominator of $\kappa$ is undefined or exceeds 0.3.

```{code-cell} ipython3
readout = walk.gate_readouts(sc, pair, training_logs[0.0])
display(walk.gate_table(readout).round(6))
show(live.ope_comparison(readout.natural_ratio, readout.verdict.rho), "05a-ope-comparison")
```

On the natural surrogate, OPE predicts that the natural DPC runs 41% cheaper than the fitted incumbent (ratio 0.591). On the debiased model, the same gain's $\rho$ is $9.18\times10^{15}$, and the gate keeps the incumbent, as it should for a gain that diverges. $\kappa=0.0038$ (relative standard error 0.013) is far below 0.31, so it does not predict a near-optimal DPC. On the routine log the residual actions do not vary, and the gate abstains. Across the scan, the gate admits all eight safe gains at LOG3 and LOG4 and none of the eight harmful gains at LOG0 and LOG2. $\kappa\ge0.31$ predicts near-optimality for all eight high-tier gains, including the two safe but suboptimal ones at LOG3.

**Paper scale.** With deployment counts matched across excitation tiers within each PDE and architecture, the gate admits 1 of 179 harmful LR designs and 2 of 215 harmful DPC designs. Ten common checks, from held-out error and ensemble disagreement to off-policy and fitted-Q evaluation, admit 32–107 and 31–134.

```{code-cell} ipython3
show(paper.matched_gate(), "05b-paper-gate")
```

## 6. Q3 · Can we redesign the gain?

**Live P1.** We design a new DPC gain on the debiased model with the same NeuroMANCER schedule and price it on the same test states.

```{code-cell} ipython3
repaired, redesigned = walk.redesign(sc, pair, readout)
comparison = {"Natural DPC": pair.natural, "Solver-trained DPC": pair.solver_design,
              **{label: fit for label, _, fit in interventions}, "Log-debiased redesign": redesigned}
show(live.walkthrough_costs(sc, comparison), "06a-walkthrough-costs")
```

The redesigned gain costs 3.725452, against 3.725369 for the reference, and passes the guard on all 256 states. The weak log could not teach the FNO the right response, but it was enough to estimate the response and redesign the controller, without retraining.

**Paper scale.** The paper's rule redesigns LR on the debiased model and deploys it if $\rho<1$. On excited logs it deploys a new controller for 89% of the surrogates (643 of 720), is harmful in 1 of 240 data clusters (one-sided upper bound 1.96%), and attains 84% of the attainable improvement, against 53% for the gate applied to natural LR.

```{code-cell} ipython3
show(paper.deployment_rules(), "06b-paper-deployment")
```

## 7. Why the surrogate misprices the controller

**Live P1.** Proposition 1 of the paper splits the error in the surrogate's predicted cost gap (candidate minus incumbent, with the true incumbent continuation) exactly into three terms: response, anchor (state and valuation) and their interaction. It uses the true plant, so it explains outcomes rather than screening them. A negative total means the surrogate is optimistic about the candidate.

```{code-cell} ipython3
prices = walk.explain(sc, pair, repaired, redesigned)
display(walk.decomposition_table(prices))
show(live.decomposition_terms(*prices), "07a-decomposition")
```

For the natural DPC, the response term ($-1.10\times10^{18}$) carries essentially the whole optimistic error. After redesign the error is small ($-0.0281$) and comes mainly from the anchor term ($-0.0371$), and the gain is near-optimal. For both gains the decomposition closes to within $10^{-15}$ after scaling.

**Paper scale.** The response term dominates 351 of the 356 harmful natural DPC designs in the fresh-seed cohort, as predicted in advance. Where the debiased response is right, only the anchor terms remain, and 12 of the 13 harmful redesigned DPC designs, all P2 with DeepONet, are anchor-dominated. Nothing computed from the logs alone can guarantee more than a rate: two smooth systems with identical logs can make the same controller safe on one and harmful on the other, so any guarantee from logs alone concerns a rate of harm.

```{code-cell} ipython3
show(paper.theory_dominance(), "07b-paper-dominance")
```

## 8. Outlook

The same workflow carries over to sparse sensing and complex geometry: change the data constraint, measure the response the controller queries, and check the redesigned controller on an independent system.

```{code-cell} ipython3
print(f"Notebook through Section 8: {perf_counter() - started:.1f} s ({backend}).")
```

This P1 example traces one data decision through the response a surrogate learns to the controller it recommends. [Paper and sources](paper-reference.md)
