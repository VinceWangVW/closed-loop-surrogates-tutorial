# Solver-only qualification protocol

All candidates use 500 epochs, float64, 16 one-sided modes, batch size 256, RMS-scaled next-state-increment MSE, and Adam at 0.001, halved at the 50%, 75% and 90% epoch boundaries. The paper topology uses width 64, four full-width spectral-plus-pointwise layers, three interior GELUs and one projection GELU, one eight-point right pad, and a 128-channel projection.

The [candidate ladder](ladder.json) ranks topology-preserving candidates ahead of compact candidates. It prioritizes the original projection and then width within the topology-preserving family. It prioritizes the number of inter-block GELUs and then width within the compact family. Compact candidates retain four learned spectral blocks and the eight-point right pad. Each group projects to one channel before its GELU and includes learned spatial lifts from the action and leading state modes and an input skip. The implementation composes affine Fourier operations within each group.

## Timing screen

The two-core CPU screen estimates the default runtime as 1,000 times the average epoch time from a three-epoch prefix, plus 1,000 times the per-update rollout costs for two natural maps, two response-only maps and one anchor-only map, plus 55 s for the truth reference, diagnostics, figures and notebook overhead. Each DPC timing probe uses 256 design starts, 50 rollout steps and 32 updates. A candidate is eligible if all required probes complete and the forecast is at most 840 s. If the training component plus the 55 s allowance already exceeds 840 s, the rollout probes are unnecessary.

For eligible candidates in order, run 500-epoch solver-only fits at base seeds 2027, 2028 and 2029. Generate 10,000 training and 2,000 held-out queries using design-Gaussian states scaled by Uniform(0,1.5), independent Gaussian action coordinates and the successor disturbance used for the feedback logs. Use disjoint data streams and pair model and optimizer initialization with the feedback fit at the same base seed. Evaluate the full 1,000-update NeuroMANCER design on the disjoint seed-35101 truth bank against a same-method truth-DPC reference.

Each trial must complete with zero guard triggers, cost at most 1.064 times the reference and response agreement (c) in [0.8, 1.2]. The runtime check substitutes the slowest measured solver fit and readout and the slowest measured natural DPC design for the corresponding synthetic estimates. The projected total, including the 55 s allowance, must be at most 855 s. The first passing candidate is selected by the screen.

## Borderline timing confirmation

The synthetic timing estimate for `compact-64-1111` was 904.043 s against the 900 s budget. The higher-ranked full-topology candidates projected above 1,200 s or had a five-design forecast above 5,000 s. Check `compact-64-1111` with the same three solver-only fits, seeds, controller designs and acceptance criteria. After those fits pass, time two response-only designs and one anchor-only design on the same solver surrogates, running the full 1,000 updates for each.

The full-work forecast is twice the slowest completed fit/readout time, twice the slowest natural DPC design time, the three measured transplant design times, the measured truth reference time, and 25 s for diagnostics, figure exports and overhead. Select this higher-ranked candidate if all work units complete and the forecast is at most 900 s. Otherwise use the screening result. [Recorded confirmation](borderline64.json)

## Comparison settings

The walkthrough uses excitation 0.0025 and base seed 2027. The separate evaluation bank uses seed 35001 and 256 starts. The offline scan uses seeds 2027–2030 at each of four excitation tiers and the full 1,000-update DPC schedule. The same-method truth reference takes the best guard-passing cost from at least three jitter seeds (42001–42009) with a relative cost range at most 0.02. For the quadratic truth-design objective, QR compression preserves the full design bank's second moment. An incumbent tie is within 1% of the incumbent cost.

The LR query design uses the incumbent estimated from the corresponding training data. The known incumbent is used for the truth response diagnostic. The recipe and seeds are fixed using solver-only evidence; feedback fit and controller outcomes play no role in selection. The configured notebook kernel has a 900 s CPU target for the live walkthrough and stored scan. The optional scan reruns the cases under the same recipe.
