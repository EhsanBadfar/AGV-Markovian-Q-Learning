# Mixed H₂/H∞ Control of Networked Systems Under Markovian Actuator Scheduling via Synchronous Q-Learning

**Ehsan Badfar and Babak Tavassoli**

These MATLAB functions implement the simulation study in Section 5. A leader and two followers form a group of automated guided vehicles (AGVs). At each sampling instant, the Markov scheduler selects one follower to receive a new command. The other follower holds its previous command.

## Run the experiments

Place the five `.m` files in the same folder and set it as the MATLAB current folder. Run the following commands in order. The simulations generate their own training data.

```matlab
R = AGV_SectionC_v4(true, 100, 42);
D = AGV_SectionD_v4(R);
A = AGV_Attenuation_v3(D);
T = AGV_TemporalCorrelation();
B = AGV_ComparisonAudit();
```

The first command trains the controllers and runs 100 paired Monte Carlo trials. Passing `R` to the second function and `D` to the third ensures that both tests use the gains from this run. Calling either test without an input uses archived gains instead.

## Match the outputs to the paper

| Study | Output to inspect |
| --- | --- |
| Convergence and initialization (Section 5.3) | `gain_errors.csv` and `initialization.csv` in `AGV_SectionC_v4_results/` |
| Data collection and boundedness (Figure 4) | `plot_C3_iterations.csv` and `plot_C3_samples.csv` in the same folder |
| Formation response and control cost (Sections 5.4.1–5.4.2) | `states.csv`, `actuation.csv`, `moments.csv` and `costs.csv` in `AGV_SectionD_v4_results/` |
| Disturbance attenuation (Table 2) | `A.peak`, `A.ratio` and the LaTeX table in `A.tableTeX` |
| Temporal correlation (Section 5.5.1) | `comparison.csv` in `AGV_TemporalCorrelation_results/`. Both methods retrain at each transition probability. |
| Learning objectives (Table 3) | Rows for `LQ`, `ZeroSum` and `Mixed` at `j = 105` in `audit_s42_b60_L120/history.csv`. The paper labels `Mixed` as “Proposed”. |

## Reproducibility

The baseline uses a sampling period of 0.1 s, a self-transition probability of 0.8 for each mode, γ = 13, β = 60, 120 retained transitions per mode and a 24-step rollout limit. The stopping tolerance is 10⁻⁴ for five consecutive updates.

The archived baseline from GNU Octave 9.4.0 stopped at update 105. The spectral radius for the learned controller without disturbances was 0.9475. MATLAB and GNU Octave can produce different random sequences for the same seed. In particular, the empirical fourth moments depend on the sampled trajectories.

For the comparison in Section 5.5.1, use `AGV_TemporalCorrelation`, not the fixed-gain sensitivity plot produced by `AGV_SectionD_v4`.
