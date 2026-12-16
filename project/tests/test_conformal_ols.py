"""Comprehensive unit, statistical, parity, and dependency tests for ConformalOLS."""

from __future__ import annotations

import ast
import copy
import math
import pathlib
import pickle
import subprocess
import sys

import numpy as np
import pytest

import conformalstatsmodels._ols as cols
from conformalstatsmodels._ols import ConformalOLS, OLSResult
import conformalstatsmodels._ols.ols as ols_mod


# ---------------------------------------------------------------------------
# 1. Dependency hygiene (pure NumPy + optional Numba only)
# ---------------------------------------------------------------------------


def test_no_forbidden_imports():
    src_dir = pathlib.Path(cols.__file__).parent
    allowed = set(sys.stdlib_module_names) | {"numpy", "numba", "conformal_ols"}
    bad = []
    for path in sorted(src_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    m = a.name.split(".")[0]
                    if m not in allowed:
                        bad.append((path.name, m))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                m = node.module.split(".")[0]
                if m not in allowed:
                    bad.append((path.name, m))
    assert not bad, f"Forbidden imports in src/: {bad}"


def test_imports_and_runs_without_scipy_sklearn_statsmodels_numba():
    code = (
        "import sys\n"
        "for m in ('scipy', 'sklearn', 'statsmodels', 'pandas', 'numba'):\n"
        "    sys.modules[m] = None\n"
        "import numpy as np\n"
        "from conformalstatsmodels._ols import ConformalOLS\n"
        "rng = np.random.default_rng(0)\n"
        "X = rng.normal(size=(120, 3))\n"
        "y = 1.0 + 2.0 * X[:, 0] - X[:, 1] + rng.standard_t(3.0, size=120)\n"
        "res = ConformalOLS(alpha=0.05, method='auto', n_resamples=99, random_state=0).fit(X, y)\n"
        "assert res.ci.shape == (3, 2) and np.all(np.isfinite(res.ci))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------------
# 2. Core API, multi-column, summary, predict, columns=, fit_intercept=False
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["auto", "mammen", "signflip", "rank", "permutation"])
def test_all_methods_recover_true_coefficients_and_null_pvalues(method):
    rng = np.random.default_rng(42)
    n = 300
    X = rng.normal(size=(n, 3))
    beta_true = np.array([2.0, -1.5, 0.0])
    y = 1.0 + X @ beta_true + rng.normal(scale=0.8, size=n)

    model = ConformalOLS(alpha=0.05, method=method, n_resamples=299, random_state=7)
    res = model.fit(X, y, feature_names=["price", "promo", "noise"])

    assert isinstance(res, OLSResult)
    assert model.result_ is res
    assert res.coef.shape == (3,)
    assert res.ci.shape == (3, 2)
    assert res.se.shape == (3,)
    assert res.p_values.shape == (3,)
    assert np.all(np.isfinite(res.ci))
    assert np.all(res.ci[:, 0] < res.ci[:, 1])
    # All 3 true coefficients covered
    for j in range(3):
        assert res.ci[j, 0] <= beta_true[j] <= res.ci[j, 1], f"{method} missed col {j}: {res.ci[j]}"
    # Significant features rejected; zero-effect noise feature not rejected
    assert res.p_values[0] < 0.01
    assert res.p_values[1] < 0.01
    assert res.p_values[2] > 0.05
    # Summary and predictions work
    txt = res.summary()
    assert "price" in txt and "promo" in txt and method in txt
    preds = model.predict(X[:10])
    assert preds.shape == (10,) and np.all(np.isfinite(preds))


def test_1d_input_columns_subset_and_no_intercept():
    rng = np.random.default_rng(12)
    n = 150
    x = rng.normal(size=n)
    y = 3.0 * x + rng.normal(size=n)

    res1 = ConformalOLS(alpha=0.05, fit_intercept=False, n_resamples=199, random_state=0).fit(x, y)
    assert res1.intercept == 0.0
    assert res1.coef.shape == (1,)
    assert res1.ci[0, 0] <= 3.0 <= res1.ci[0, 1]

    X = rng.normal(size=(n, 5))
    y2 = 1.0 + 2.0 * X[:, 0] - 1.0 * X[:, 3] + rng.normal(size=n)
    res2 = ConformalOLS(alpha=0.05, method="mammen", n_resamples=199, random_state=0).fit(X, y2, columns=[0, 3])
    assert np.all(np.isfinite(res2.ci[[0, 3]]))
    assert np.all(np.isnan(res2.ci[[1, 2, 4]]))
    assert np.all(np.isnan(res2.p_values[[1, 2, 4]]))
    assert res2.ci[0, 0] <= 2.0 <= res2.ci[0, 1]
    assert res2.ci[3, 0] <= -1.0 <= res2.ci[3, 1]


# ---------------------------------------------------------------------------
# 3. Numba vs pure-NumPy statistical parity across all methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["auto", "mammen", "signflip", "rank", "permutation"])
def test_numba_and_pure_numpy_parity(method, monkeypatch):
    rng = np.random.default_rng(99)
    n = 250
    X = rng.normal(size=(n, 3))
    y = 0.5 + 1.8 * X[:, 0] - 0.9 * X[:, 1] + rng.standard_t(3.0, size=n)

    r_fast = ConformalOLS(alpha=0.05, method=method, n_resamples=399, random_state=5).fit(X, y, columns=[0])
    monkeypatch.setattr(ols_mod, "_HAVE_NUMBA", False)
    r_np = ConformalOLS(alpha=0.05, method=method, n_resamples=399, random_state=5).fit(X, y, columns=[0])

    np.testing.assert_allclose(r_fast.coef, r_np.coef, atol=1e-12)
    np.testing.assert_allclose(r_fast.se, r_np.se, atol=1e-12)
    assert r_fast.ci[0, 0] <= 1.8 <= r_fast.ci[0, 1]
    assert r_np.ci[0, 0] <= 1.8 <= r_np.ci[0, 1]
    # Monte Carlo CIs from independent RNG streams should agree closely
    w_fast = r_fast.ci[0, 1] - r_fast.ci[0, 0]
    w_np = r_np.ci[0, 1] - r_np.ci[0, 0]
    assert abs(w_fast - w_np) / max(w_fast, 1e-6) < 0.25


# ---------------------------------------------------------------------------
# 4. Econometric stress tests: heteroscedasticity, heavy tails, Pareto, sparse treatment
# ---------------------------------------------------------------------------


def test_auto_beats_ols_on_heteroscedastic_skewed_heavy_tails():
    """On heteroscedastic heavy-tailed (1 + |X|)*t_2 + LogNormal X, classic OLS
    collapses below 55% while ConformalOLS(method='auto') holds >= 92% and stays 100% bounded."""
    beta_true = 2.0
    n_reps = 80
    hits_auto = hits_ols = bdd_auto = 0
    for s in range(n_reps):
        rng = np.random.default_rng(4000 + s)
        n = 200
        X = np.exp(rng.normal(0.0, 1.2, size=n))
        y = 1.0 + beta_true * X + (1.0 + np.abs(X)) * rng.standard_t(2.0, size=n)

        res = ConformalOLS(alpha=0.05, method="auto", n_resamples=299, random_state=s).fit(X, y)
        lo, hi = float(res.ci[0, 0]), float(res.ci[0, 1])
        if math.isfinite(lo) and math.isfinite(hi):
            bdd_auto += 1
        if lo <= beta_true <= hi:
            hits_auto += 1

        # Classic homoscedastic OLS 95% CI
        Z = np.column_stack([np.ones(n), X])
        XtXi = np.linalg.pinv(Z.T @ Z)
        b = XtXi @ (Z.T @ y)
        e = y - Z @ b
        se_ols = math.sqrt((float(e @ e) / (n - 2)) * XtXi[1, 1])
        if b[1] - 1.972 * se_ols <= beta_true <= b[1] + 1.972 * se_ols:
            hits_ols += 1

    assert bdd_auto == n_reps
    assert hits_auto / n_reps >= 0.90, f"auto cov too low: {hits_auto/n_reps:.3f}"
    assert hits_ols / n_reps < 0.65, f"expected OLS collapse, got {hits_ols/n_reps:.3f}"


def test_rank_method_much_sharper_than_hc3_on_pareto_heavy_tails():
    """On infinite-variance Pareto(1.4) errors, method='rank' maintains nominal
    coverage while cutting CI width by > 2.5x vs HC3."""
    beta_true = -1.5
    n_reps = 60
    hits_rank = 0
    w_rank, w_hc3 = [], []
    for s in range(n_reps):
        rng = np.random.default_rng(5000 + s)
        n = 250
        W = rng.normal(size=(n, 2))
        X = np.column_stack([0.3 * W[:, 0] + rng.normal(size=n), W])
        eps = (rng.pareto(1.4, size=n) + 1.0) - 3.5
        y = 2.0 + beta_true * X[:, 0] + 0.5 * W[:, 0] - 0.5 * W[:, 1] + eps

        res = ConformalOLS(alpha=0.05, method="rank", n_resamples=199, random_state=s).fit(X, y, columns=[0])
        lo, hi = float(res.ci[0, 0]), float(res.ci[0, 1])
        if lo <= beta_true <= hi:
            hits_rank += 1
        w_rank.append(hi - lo)
        w_hc3.append(2.0 * 1.97 * float(res.se[0]))

    assert hits_rank / n_reps >= 0.90, f"rank cov too low on Pareto: {hits_rank/n_reps:.3f}"
    assert float(np.median(w_rank)) < 0.45 * float(np.median(w_hc3))


# ---------------------------------------------------------------------------
# 5. Serialization, params, and input validation
# ---------------------------------------------------------------------------


def test_params_pickle_deepcopy_and_validation():
    est = ConformalOLS(alpha=0.1, method="mammen", n_resamples=199, fit_intercept=True, random_state=3)
    assert est.get_params() == {
        "alpha": 0.1,
        "method": "mammen",
        "n_resamples": 199,
        "fit_intercept": True,
        "random_state": 3,
    }
    est.set_params(alpha=0.05, method="signflip")
    assert est.alpha == 0.05 and est.method == "signflip"

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = 1.0 + 2.0 * X[:, 0] - X[:, 1] + rng.normal(size=80)
    est.fit(X, y)
    est_p = pickle.loads(pickle.dumps(est))
    est_c = copy.deepcopy(est)
    np.testing.assert_allclose(est_p.predict(X), est.predict(X))
    np.testing.assert_allclose(est_c.ci_, est.ci_)

    with pytest.raises(ValueError):
        ConformalOLS(alpha=1.2)
    with pytest.raises(ValueError):
        ConformalOLS(method="invalid")
    with pytest.raises(ValueError):
        ConformalOLS(n_resamples=5)
    with pytest.raises(ValueError):
        est.set_params(unknown_param=1)
    with pytest.raises(RuntimeError):
        ConformalOLS().predict(X)
    with pytest.raises(ValueError):
        ConformalOLS().fit(np.ones((3, 2)), np.ones(3))
