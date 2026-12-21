# ConformalStatsModels

Fit a statistical model, inspect coefficients, run hypothesis and influence diagnostics, and calibrate distribution-free prediction intervals or sets using held-out data. The same statistical models are available through the standalone `conformalstatsmodels` package and the `pyconformal.statsmodels` namespace. **NumPy is the only required dependency** — no SciPy, pandas, or statsmodels required at runtime.

## Install

```bash
pip install conformalstatsmodels
# Optional Numba acceleration
pip install "conformalstatsmodels[fast]"
```

## Quickstart: OLS with robust SEs, diagnostics, and conformal prediction

```python
import numpy as np
import conformalstatsmodels.api as sm

rng = np.random.default_rng(7)
X = sm.add_constant(rng.normal(size=(600, 4)))
y = 3 + 2 * X[:, 1] + rng.standard_t(3, size=len(X))

fit = sm.OLS(y[:300], X[:300]).fit(cov_type="HC3")
print(fit.summary())
print(fit.f_test([0, 1, 0, 0]))
print(fit.get_influence().cooks_distance[0][:5])

cal = fit.calibrate(X[300:500], y[300:500])
lo, hi = cal.predict_interval(X[500:], alpha=0.10).T
print(np.mean((lo <= y[500:]) & (y[500:] <= hi)))
```

Within `pyconformal`, change the import to `import pyconformal.statsmodels.api as sm`.

## Model coverage

| Task | Entry point | Key capabilities |
|---|---|---|
| Linear regression & diagnostics | `OLS`, `WLS`, `GLS` | `nonrobust`, `HC0`–`HC3`, `cluster` (CR1), `HAC` (Newey–West), `f_test`, `wald_test`, `get_influence`, split-conformal intervals |
| Generalized linear models | `GLM`, `Logit`, `Probit`, `Poisson` | Gaussian, Binomial, Poisson, Gamma, fixed-dispersion NB2; `offset` & `exposure`; binary `predict_set` and support-respecting count/positive intervals |
| Overdispersed & zero-inflated counts | `NegativeBinomial`, `ZeroInflatedPoisson` | Analytical Newton–Raphson MLE (estimates NB2 dispersion `alpha` or ZIP inflation logit), `offset` & `exposure`, integer conformal intervals |
| Multinomial & ordinal choice | `MNLogit`, `OrderedModel` | Exact block-Hessian Newton–Raphson (`MNLogit`) and cumulative-link logit/probit (`OrderedModel`) with split-conformal LAC and contiguous ordinal prediction sets |
| Survival & censored regression | `CoxPH` (`PHReg`), `Tobit` | $O(n \log n + np^2)$ Breslow/Efron partial likelihood + IPCW conformal survival lower bounds; globally concave Olsen-reparameterized Tobit with boundary-respecting conformal intervals |
| Robust & quantile regression | `RLM`, `QuantReg` | Huber M-estimator (Cholesky/QR IRLS) and Portnoy–Koenker Frisch–Newton interior-point quantile solver with dual optimality certification |
| Hierarchical & longitudinal | `MixedLM`, `GEE` | Woodbury-profiled REML/ML random-intercept & random-slope models with BLUPs and cluster-level conformal calibration; Liang–Zeger GEE (`Independence`, `Exchangeable`, `Autoregressive`) |
| Panel & causal econometrics | `PanelOLS`, `EventStudyDiD` | One-way & two-way fixed effects (balanced/unbalanced) with entity-clustered CR1 SEs; staggered Sun–Abraham IW & TWFE event study with pre-trend F-test |
| Time-series econometrics | `VAR`, `GARCH`, `adfuller`, `kpss` | Multivariate `VAR(p)` with lag IC selection, IRF, FEVD, Granger causality, and marginal/ellipsoidal conformal forecast bands; `GARCH(p, q)` with volatility-scaled conformal return intervals; ADF & KPSS tests |
| High-dimensional & regularized | `ConformalOLS`, `ConformalRidge`, `ConformalLasso`, `ConformalElasticNet` | Finite-sample distribution-free coefficient inference and conformal prediction intervals (`p > n` supported) |
| Forecasting | `sm.tsa` | `ConformalAutoARIMA`, `ConformalAutoETS`, `ConformalAutoTheta`, `ConformalAutoForecast`, `CSP`, `CSPPlus`, `CSPUltra` |

### Mixed-effects & cluster-level conformal calibration

```python
import numpy as np
import conformalstatsmodels.api as sm

rng = np.random.default_rng(42)
groups = np.repeat(np.arange(45), 6)
X = sm.add_constant(rng.normal(size=(270, 2)))
y = X @ [1.0, 2.0, -0.5] + rng.normal(scale=1.2, size=45)[groups] + rng.normal(scale=0.6, size=270)

fit = sm.MixedLM(y[groups < 30], X[groups < 30], groups=groups[groups < 30]).fit(reml=True)
cal = fit.calibrate(X[(groups >= 30) & (groups < 40)], y[(groups >= 30) & (groups < 40)],
                    groups=groups[(groups >= 30) & (groups < 40)], level="cluster")
intervals = cal.predict_interval(X[groups >= 40], alpha=0.10)
```

### Panel fixed effects & staggered DiD

```python
import numpy as np
import conformalstatsmodels.api as sm

rng = np.random.default_rng(77)
n_u, t_max = 60, 8
entity = np.repeat(np.arange(n_u), t_max)
time = np.tile(np.arange(t_max), n_u)
first_treat = np.repeat(np.array([3.0] * 20 + [5.0] * 20 + [np.inf] * 20), t_max)
eff = np.where((first_treat == 3.0) & (time >= 3), 2.0,
      np.where((first_treat == 5.0) & (time >= 5), 5.0, 0.0))
y = rng.normal(size=n_u)[entity] + 0.2 * time + eff + rng.normal(scale=0.5, size=n_u * t_max)

es = sm.EventStudyDiD(y, entity, time, first_treat, estimator="sun_abraham").fit()
print(es.summary())
print(es.pretrend_test())
```

### Named-column formulas

```python
import conformalstatsmodels.formula.api as smf

data = {"y": [2, 4, 6, 7, 11, 10], "x": [0, 1, 2, 3, 4, 5],
        "region": ["A", "B", "A", "B", "A", "B"]}
m = smf.ols("y ~ x + C(region)", data=data).fit()
print(m.predict({"x": [4, 5], "region": ["A", "B"]}))
```

Supports `ols`, `wls`, `gls`, `glm`, `logit`, `probit`, `poisson`, `negativebinomial`, `mnlogit`, `rlm`, and `quantreg` over additive terms, two-way numeric interactions (`*`, `:`), categorical indicators (`C(col)`), intercept control (`0 +`, `- 1`), `offset`, and `exposure`.

### Regularized regression

```python
import numpy as np
from conformalstatsmodels import ConformalElasticNet

rng = np.random.default_rng(10)
X = rng.normal(size=(160, 200))
y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=160)
result = ConformalElasticNet(random_state=42).fit(X, y, features=[0, 1])
point, lo, hi = result.predict_interval(rng.normal(size=(20, 200)))
print(result.ci[:2])
```

`ConformalOLS`, `ConformalRidge`, `ConformalLasso`, and `ConformalElasticNet` use `fit(X, y)` with an intercept by default, while `sm.OLS(y, X)` and other statsmodels-style classes take `(endog, exog)` with an explicit intercept.

## Statistical scope

- Fit the model and choose tuning parameters and scores before calibration. Use disjoint training, calibration, and evaluation observations (or disjoint clusters for `MixedLM(level="cluster")`).
- With exchangeable calibration and future scores given training, split conformal intervals and prediction sets achieve finite-sample marginal coverage at least `1 - alpha`. At rank `ceil((n_cal + 1) * (1 - alpha)) > n_cal` the threshold is infinite.
- `score="pearson"` scales residuals by the fitted standard deviation function. Count (`Poisson`, `NegativeBinomial`, `ZeroInflatedPoisson`), `Gamma`, and `Tobit` intervals respect response support. `CoxPH.calibrate()` uses IPCW-weighted split conformal scores under conditional independent censoring.
- Classical coefficient intervals (`conf_int`, `f_test`, `wald_test`) rely on standard linear/asymptotic assumptions (`HC0`–`HC3`, `cluster`, `HAC`, Liang–Zeger sandwich, Bollerslev–Wooldridge QML), which are separate from held-out conformal prediction guarantees.

## Validation

```bash
python -m pip install ".[test,reference,fast]"
python -m pytest -q
python benchmarks/compare.py --reps 300
```

See [ROADMAP.md](ROADMAP.md) for the statsmodels 0.15.0 compatibility table and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for bundled source notices.
