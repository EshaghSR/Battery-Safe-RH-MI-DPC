<h1 align="center">Battery-RH-MI-DPC</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2609.28698"><img src="https://img.shields.io/badge/arXiv-2609.28698-B31B1B.svg?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://cdc2026.ieeecss.org/"><img src="https://img.shields.io/badge/IEEE-CDC%202026-00629B.svg?logo=ieee&logoColor=white" alt="IEEE CDC 2026"></a>
  <a href="https://colab.research.google.com/github/SOLARIS-JHU/Battery-RH-MI-DPC/blob/main/CDC-RH.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="CDC-RH.ipynb"><img src="https://img.shields.io/badge/Jupyter-Notebook-F37626.svg?logo=jupyter&logoColor=white" alt="Jupyter notebook"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3-3776AB.svg?logo=python&logoColor=white" alt="Python 3"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-EE4C2C.svg?logo=pytorch&logoColor=white" alt="PyTorch"></a>
</p>

<p align="center"><b>Safe Receding Horizon Mixed-Integer Differentiable Predictive Control for Degradation-Aware Battery Dispatch</b></p>

<p align="center">Eshagh Safarzadeh Ravajiri, Jan Drgona, and Benjamin F. Hobbs</p>

Notebook for the paper presented at the *IEEE Conference on Decision and Control (CDC)*, 2026.

---

## The Battery Dispatch Problem

A residential battery with rooftop solar, time-of-use prices, and net metering decides every hour whether to charge, discharge, or idle, and at what power. Degradation, measured by rainflow cycle counting on the state-of-charge (SOC) trajectory, makes the exact problem a mixed-integer nonlinear program. The standard tractable approach replaces rainflow with a piecewise-linear (PWL) cost and re-solves a MILP at every step in closed loop (MPC-PWL), which is accurate but slow.

## The S-RH-MI-DPC Framework

S-RH-MI-DPC learns a receding-horizon mixed-integer policy offline by differentiating the closed-loop cost, then deploys it with one forward pass and a small QP per step. The notebook implements:

- **Receding-horizon policy.** A neural network takes the forecast window, the measured SOC, and a sin/cos time-of-day encoding, and outputs a mode and a power level every hour.
- **Mixed-integer modes.** Gumbel–Softmax with the straight-through estimator during training and hard argmax at inference; the mode gates the power head, so mode exclusivity holds by construction.
- **Differentiable rainflow layer.** Rainflow cycle counting in the forward pass and a hybrid backward pass combining sparse gradients at cycle extrema with a dense proxy gradient.
- **QP safety filter.** Projects the network's action onto the SOC-feasible set of the chosen mode, guaranteeing feasibility at every step for any network weights.
- **Regret analysis.** Dynamic regret against MPC-PWL is bounded by a training term, a mode-mismatch term, and a forecast-error term: |R_T| ≤ L_J(√T·ε + ‖δ^mode‖₂) + b·Σ_k e_k.
- **MPC-PWL benchmark.** The Xu et al. MILP (J = 16 segments, Gurobi) solved in closed loop.

## Results in the paper

Evaluation over a 7-day net-metering week (168 hourly steps) on a 10 kWh, 4.8 kW battery. J* is the closed-loop MPC-PWL cost.

**Table I. Weekly cost and timing**

| Method | Econ. | Deg. | Total | vs J* | Time / step |
| --- | --- | --- | --- | --- | --- |
| MPC-PWL | $32.10 | $6.55 | $38.65 | 0.0% | 2.70 s |
| S-RH-MI-DPC | $35.24 | $6.10 | $41.33 | +6.9% | 0.11 s |

**Table II. Experiment A: regret vs training epochs**

| Epochs | R_T ($) | R_T/T ($/step) | ε_emp |
| --- | --- | --- | --- |
| 100 | +4.186 | +0.0249 | 0.816 |
| 300 | +3.936 | +0.0234 | 0.791 |
| 500 | +3.703 | +0.0220 | 0.775 |
| 750 | +3.040 | +0.0181 | 0.718 |
| 1000 | +2.874 | +0.0171 | 0.710 |
| 1500 | +2.682 | +0.0160 | 0.693 |

**Table III. Experiment B: regret vs forecast noise (5 seeds)**

| Noise σ | ē | R_T/T ($/step) |
| --- | --- | --- |
| 0.00 | 0.000 | +0.0160 ± 0.0000 |
| 0.05 | 0.030 | +0.0160 ± 0.0001 |
| 0.10 | 0.059 | +0.0161 ± 0.0002 |
| 0.15 | 0.089 | +0.0162 ± 0.0002 |
| 0.20 | 0.119 | +0.0163 ± 0.0003 |
| 0.25 | 0.148 | +0.0164 ± 0.0003 |
| 0.30 | 0.178 | +0.0166 ± 0.0004 |

## Results of this notebook

The paper's evaluation week used data provided under a non-disclosure agreement and is not included in this repository. The notebook instead evaluates on a **synthetic 7-day week** from the same generator used for training (`WEEK_SEED = 46`), so its numbers differ from the paper's. It reports two policies: one trained in the notebook (Section 7) and the pretrained policy from the paper (`pretrained/`). Timings were measured on a CPU cluster node and depend on the hardware.

**Weekly cost and timing**

| Method | Econ. | Deg. | Total | vs J* | Time / step | Filter active | Feasible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MPC-PWL | $32.21 | $6.43 | $38.64 | — | 1.476 s | — | yes |
| S-RH-MI-DPC (trained) | $35.53 | $6.35 | $41.89 | +8.4% | 0.002 s | 15.5% | yes |
| S-RH-MI-DPC (pretrained) | $35.70 | $5.96 | $41.66 | +7.8% | 0.002 s | 13.1% | yes |

**Regret terms (T = 168)**

| Policy | R_T ($) | R_T/T ($/step) | ε_emp | √T·ε_emp | ‖δ^mode‖₂ |
| --- | --- | --- | --- | --- | --- |
| Trained | +3.242 | +0.0193 | 0.742 | 9.611 | 4.491 |
| Pretrained | +3.016 | +0.0180 | 0.710 | 9.207 | 4.424 |

**Experiment A: regret vs training epochs**

| Epochs | Trained R_T/T | Trained ε_emp | Pretrained R_T/T | Pretrained ε_emp |
| --- | --- | --- | --- | --- |
| 100 | +0.0267 | 0.838 | +0.0251 | 0.822 |
| 300 | +0.0239 | 0.839 | +0.0246 | 0.804 |
| 500 | +0.0207 | 0.806 | +0.0234 | 0.795 |
| 750 | +0.0207 | 0.761 | +0.0194 | 0.742 |
| 1000 | +0.0194 | 0.744 | +0.0188 | 0.722 |
| 1500 | +0.0193 | 0.742 | +0.0180 | 0.710 |

**Experiment B: regret vs forecast noise (5 seeds)**

| Noise σ | Trained R_T/T | Pretrained R_T/T |
| --- | --- | --- |
| 0.00 | +0.0193 ± 0.0000 | +0.0180 ± 0.0000 |
| 0.05 | +0.0193 ± 0.0002 | +0.0180 ± 0.0002 |
| 0.10 | +0.0194 ± 0.0003 | +0.0180 ± 0.0003 |
| 0.15 | +0.0195 ± 0.0004 | +0.0181 ± 0.0005 |
| 0.20 | +0.0195 ± 0.0005 | +0.0181 ± 0.0006 |
| 0.25 | +0.0196 ± 0.0007 | +0.0182 ± 0.0008 |
| 0.30 | +0.0197 ± 0.0008 | +0.0184 ± 0.0009 |

The same trends as in the paper hold on the synthetic week: regret falls as training reduces ε_emp, and forecast noise up to σ = 0.30 raises regret by only about 2%.

## Dependencies and solvers

```python
%pip install "numpy==1.26.4" "scipy<1.15" cvxpy osqp rainflow gurobipy torch matplotlib
```

| Component | Dependency / requirement |
| --- | --- |
| Policy and training | PyTorch, NumPy |
| Rainflow degradation | `rainflow` |
| MPC-PWL benchmark | CVXPY with Gurobi |
| QP safety filter | CVXPY with OSQP |
| Figures | Matplotlib |

MPC-PWL requires Gurobi with a full license; the free pip license is size-limited. Training runs on CPU.

## Notebook guide

| Section | Contents |
| --- | --- |
| 1 | Setup and imports |
| 2 | Battery parameters, PWL segment costs, synthetic profile generator |
| 3 | MPC-PWL benchmark (closed loop) |
| 4 | Differentiable rainflow layer |
| 5 | QP safety filter |
| 6 | Policy and training loop |
| 7 | Train a new policy (optional) |
| 8 | Test week and MPC-PWL benchmark run |
| 9 | Results: weekly cost, regret terms, Experiments A and B |
| 10 | Figures |

Defaults follow the paper: a 10 kWh battery, 4.8 kW charge/discharge limits, 0.92 efficiencies, SOC bounds of 10–90%, hourly steps over a 24-hour horizon, and training on 10,000 samples for 1,500 epochs with batch size 48. Section 9 evaluates the policy in `pretrained/` next to any policy trained in Section 7.

## Related work

The mixed-integer DPC policy and the differentiable rainflow layer build on [Battery-MI-DPC](https://github.com/SOLARIS-JHU/Battery-MI-DPC) (*IEEE Transactions on Smart Grid*, 2026).

## Citation

```bibtex
@inproceedings{ravajiri2026safe,
  author    = {Ravajiri, Eshagh Safarzadeh and Drgona, Jan and Hobbs, Benjamin F.},
  title     = {Safe Receding Horizon Mixed-Integer Differentiable Predictive
               Control for Degradation-Aware Battery Dispatch},
  booktitle = {IEEE Conference on Decision and Control (CDC)},
  year      = {2026},
  note      = {arXiv:2609.28698}
}
