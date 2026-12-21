# Statsmodels migration guide

This release (`v0.2.0`) covers linear, GLM, discrete, ordinal, survival, censored, robust, quantile, hierarchical, panel, event-study, and time-series econometrics workflows. The reference for numerical parity tests is [statsmodels 0.15.0](https://www.statsmodels.org/stable/api.html). This is a compatibility map, not a release commitment.

## Working surfaces

| Entry point | Implemented scope | Known differences |
|---|---|---|
| `OLS`, `WLS`, `GLS` | Full-rank dense fits, standard errors, classical, `HC0`–`HC3`, `cluster` (CR1), and `HAC` (Newey–West Bartlett) covariance, `pvalues`, `conf_int`, `fvalue`/`f_pvalue`, `f_test`, `wald_test`, `get_influence` (leverage, internal/external Studentized residuals, Cook's distance), R², adjusted R², AIC, BIC, likelihood, fitted values and residuals | Rejects non-finite input and deficient rank. Positive weights or positive definite covariance required. Classical `get_prediction` covers OLS. |
| `RLM` | Huber M-estimator with updated MAD scale | Fast Cholesky/QR IRLS point fit and split-conformal prediction. No parametric robust coefficient table yet. |
| `QuantReg` | Linear quantile regression | Portnoy–Koenker Frisch–Newton interior-point solver with dual vertex optimality certification and IRLS fallback. Point fit and split-conformal prediction. |
| `GLM` | Gaussian identity, Bernoulli logit/probit, Poisson log, Gamma inverse/log and fixed-dispersion NB2 log, with `offset` and `exposure` support | Supports `HC0`–`HC3`, `cluster`, and `HAC` covariance. No frequency weights or multi-trial binomial response. |
| `Logit`, `Probit`, `Poisson` | Scalar-response likelihood fits with `offset` (and `exposure` for Poisson) | Safeguarded Fisher scoring. Expected and observed information can differ for Probit. |
| `NegativeBinomial` | NB2 count regression estimating both slopes and dispersion `alpha` via analytical Newton–Raphson MLE, with `offset` and `exposure` | Matches `statsmodels.NegativeBinomial(method="newton")` parameters, log-likelihood, and standard errors; supports Pearson-scaled integer conformal intervals. |
| `ZeroInflatedPoisson` | Zero-inflated Poisson MLE with optional `exog_infl`, `offset`, and `exposure` | Analytical Newton–Raphson with `which="mean"|"prob-zero"|"mean-nonzero"` and support-respecting conformal integer intervals. |
| `MNLogit`, `OrderedModel` | Multinomial logistic regression (`(p, K-1)` layout) and cumulative-link ordinal logit/probit regression | Matches `statsmodels.MNLogit` and `OrderedModel`; `.calibrate()` provides LAC and contiguous ordinal prediction sets. |
| `CoxPH` (`PHReg`), `Tobit` | Cox proportional hazards (`efron` & `breslow` ties), Breslow baseline hazard, C-index, IPCW conformal survival lower bounds; left/right/two-sided Tobit via Olsen globally concave MLE | `CoxPH` matches `statsmodels.PHReg` to `1e-8`; `Tobit` adds exact censored expectations and boundary-clipped conformal intervals. |
| `MixedLM`, `GEE` | Woodbury-profiled REML/ML random-intercept & random-slope mixed models with BLUPs and cluster-level conformal calibration; Liang–Zeger GEE (`Independence`, `Exchangeable`, `Autoregressive`) | Matches `statsmodels.MixedLM` and `GEE` across Gaussian/GLM families with exact closed-form $O(n_g)$ working-correlation inverses. |
| `PanelOLS`, `EventStudyDiD` | One-way and two-way fixed effects (balanced or unbalanced) with entity-clustered CR1 SEs and split-conformal prediction; staggered DiD event study (`sun_abraham` interaction-weighted and `twfe`) with joint pre-trend F-test | Native NumPy within projection and Sun–Abraham cohort weighting. |
| `VAR`, `GARCH`, `adfuller`, `kpss` | `VAR(p)` with AIC/BIC/HQIC/FPE lag selection, `irf`, `fevd`, `test_causality`, marginal & ellipsoidal conformal bands; `GARCH(p, q)` QML volatility + conformal return intervals; ADF & KPSS tests | Matches `statsmodels.tsa.VAR`, `adfuller`, and `kpss` statistics to `1e-11`. |
| `formula.api` | `ols`, `wls`, `gls`, `rlm`, `quantreg`, `glm`, `logit`, `probit`, `poisson`, `negativebinomial`, `mnlogit` | Supports `+`, numeric `*` and `:` for pairs, `C(column)`, `0 +`, trailing `- 1`, `offset`, and `exposure`. |
| Regularized estimators | `ConformalOLS`, `ConformalRidge`, `ConformalLasso`, `ConformalElasticNet` | Separate X-first API. No claim of equivalence to `fit_regularized`. |
| `tsa` | `VAR`, `GARCH`, `adfuller`, `kpss`, plus conformal forecasting classes (`ConformalAutoARIMA`, `ConformalAutoETS`, `ConformalAutoTheta`, `ConformalAutoMFLES`, `ConformalAutoTBATS`, `ConformalAutoForecast`, `CSP`, `CSPPlus`, `CSPUltra`) | Forecast alternatives with native `fit(y)` and `forecast(h)`. No state-space SARIMAX likelihood parity. |

## Remaining replacement work

| Area | Missing work | Evidence needed |
|---|---|---|
| Classical inference | Missing-value policies, influence plots, summary frames and tabular export | Same design matrices, leverage, degrees of freedom and reference fixtures |
| Discrete and GLM | Hurdle, truncated and conditional logit models, frequency weights | Likelihood, derivatives, separation, count support and simulated coverage |
| Correlated data | GLSAR, QIF, crossed random effects, two-way clustering | Hold out clusters and validate dependence assumptions before claiming coverage |
| Time series | ARDL, VECM, state space / Kalman filter, cointegration tests | Rolling origins, horizon-specific scores, irregular dates and exogenous forecasts |
| Other statistical domains | Multivariate tests (MANOVA), PCA/factor models, nonparametrics, GAM | Domain-specific reference calculations with explicit assumptions |
| Supporting APIs | Broader formulas, plotting, datasets, power, multiple testing, I/O | Migration examples from upstream workflows with matching return types and errors |
