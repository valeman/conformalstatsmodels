"""Comprehensive unit, algebraic-identity, and pure-NumPy parity tests for ConformalElasticNet."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from conformalstatsmodels._elasticnet import (
    NUMBA_AVAILABLE,
    ConformalElasticNet,
    ConformalLasso,
    ConformalRidge,
    ElasticNetResult,
)
from conformalstatsmodels._elasticnet import _kernels as K
from conformalstatsmodels._elasticnet._prediction import ridge_full_cp_intervals, ridge_jackknife_plus_intervals
from conformalstatsmodels._elasticnet._solvers import fit_ridge_loo, ridge_all_nodewise_residuals


def _make_data(n: int = 120, p: int = 30, rho: float = 0.5, seed: int = 0, heavy: bool = False):
    rng = np.random.default_rng(seed)
    idx = np.arange(p)
    L = np.linalg.cholesky(rho ** np.abs(idx[:, None] - idx[None, :]))
    X = rng.standard_normal((n, p)) @ L.T
    beta = np.zeros(p)
    beta[:4] = [1.8, -1.4, 1.1, -0.9]
    if heavy:
        signs = np.where(rng.integers(0, 2, size=n) == 0, -1.0, 1.0)
        eps = signs * rng.pareto(1.5, size=n)
    else:
        eps = rng.standard_normal(n)
    y = 0.5 + X @ beta + eps
    return X, y, beta


def test_zero_forbidden_imports_in_src():
    """Verify src/ imports ONLY stdlib, numpy, and optional numba (zero scipy/sklearn/statsmodels/pandas)."""
    forbidden = {"scipy", "sklearn", "scikit_learn", "statsmodels", "pandas"}
    src_dir = Path(__file__).resolve().parents[1] / "src" / "conformalstatsmodels" / "_elasticnet"
    py_files = list(src_dir.glob("*.py"))
    assert len(py_files) >= 5
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"Forbidden import {root} in {path.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"Forbidden import {root} in {path.name}"


def test_schur_complement_ridge_nodewise_exactness():
    """Verify simultaneous Schur-complement all-p Ridge residuals match individual nodewise Ridge to <1e-10."""
    rng = np.random.default_rng(11)
    for n_tr, p in [(80, 25), (50, 90)]:  # Both p < n and p > n!
        X_tr = rng.standard_normal((n_tr, p))
        X_va = rng.standard_normal((20, p))
        y_tr = rng.standard_normal(n_tr)
        lam = 0.25
        _, _, _, _, s, Vt, xm, xs, _ = fit_ridge_loo(X_tr, y_tr, lam=lam)
        feats = np.array([0, 3, p - 1], dtype=np.int64)
        Z_fast = ridge_all_nodewise_residuals(X_tr, X_va, s, Vt, xm, xs, lam, feats)

        # Direct naive computation on standardized X_tr with penalty n_tr * lam
        Xs_tr = (X_tr - xm) / xs
        Xs_va = (X_va - xm) / xs
        alpha = n_tr * lam
        for idx_pos, j in enumerate(feats):
            mask = np.ones(p, dtype=bool)
            mask[j] = False
            Xm = Xs_tr[:, mask]
            G = Xm.T @ Xm + alpha * np.eye(p - 1)
            gamma = np.linalg.solve(G, Xm.T @ Xs_tr[:, j])
            z_naive = (Xs_va[:, j] - Xs_va[:, mask] @ gamma) * xs[j]
            np.testing.assert_allclose(Z_fast[:, idx_pos], z_naive, rtol=1e-9, atol=1e-9)


def test_burnaev_vovk_primal_dual_parity():
    """Verify Burnaev-Vovk Full CP primal (p <= n) and Woodbury dual (p > n) sweep-line accuracy."""
    rng = np.random.default_rng(22)
    X_tr, y_tr, beta = _make_data(n=70, p=20, seed=22)
    X_te = rng.standard_normal((15, 20))
    _, _, lam, _, _, _, xm, xs, _ = fit_ridge_loo(X_tr, y_tr)
    lo, hi = ridge_full_cp_intervals(X_tr, y_tr, X_te, lam, xm, xs, alpha=0.05)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(hi > lo)

    # Also test high-dimensional p > n exact brute-force (n+1)-point Ridge parity!
    X_tr2, y_tr2, _ = _make_data(n=50, p=80, seed=23)
    X_te2 = rng.standard_normal((10, 80))
    _, _, lam2, _, _, _, xm2, xs2, _ = fit_ridge_loo(X_tr2, y_tr2)
    lo2, hi2 = ridge_full_cp_intervals(X_tr2, y_tr2, X_te2, lam2, xm2, xs2, alpha=0.05)
    assert np.all(np.isfinite(lo2)) and np.all(np.isfinite(hi2))
    assert np.all(hi2 > lo2)

    # Verify exact brute-force Burnaev-Vovk p-value jumps cleanly across alpha=0.05 at lo2[0] and hi2[0]!
    def _brute_pval(y_cand: float) -> float:
        Xs = (np.vstack([X_tr2, X_te2[:1]]) - xm2) / xs2
        y_aug = np.append(y_tr2, y_cand)
        n1 = len(y_aug)
        Xc = Xs - Xs.mean(axis=0)
        yc = y_aug - y_aug.mean()
        pen = 50 * lam2
        c = np.linalg.solve(Xc @ Xc.T + pen * np.eye(n1), yc)
        r = np.abs(pen * c)
        return float((1 + np.sum(r[:-1] >= r[-1] - 1e-12)) / n1)

    assert _brute_pval(lo2[0] - 1e-3) < 0.05 <= _brute_pval(lo2[0] + 1e-3)
    assert _brute_pval(hi2[0] + 1e-3) < 0.05 <= _brute_pval(hi2[0] - 1e-3)

    # Also verify Jackknife+ is finite and valid on p > n
    lo_jp, hi_jp = ridge_jackknife_plus_intervals(X_tr2, y_tr2, X_te2, lam2, xm2, xs2, alpha=0.05)
    assert np.all(np.isfinite(lo_jp)) and np.all(hi_jp > lo_jp)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not installed")
def test_numba_vs_numpy_kernel_parity():
    """Verify every Numba kernel matches its pure-NumPy fallback to high numerical accuracy."""
    rng = np.random.default_rng(33)
    n, p = 60, 25
    Xt = np.ascontiguousarray(rng.standard_normal((p, n)))
    y = np.ascontiguousarray(rng.standard_normal(n))
    col_sq = np.sum(Xt * Xt, axis=1)

    # 1. Standard CD
    b_nb, r_nb = np.zeros(p), y.copy()
    b_np, r_np = np.zeros(p), y.copy()
    K._cd_enet_colmajor_nb(Xt, col_sq, b_nb, r_nb, 0.08, 0.04, 200, 1e-7)
    K._cd_enet_colmajor_np(Xt, col_sq, b_np, r_np, 0.08, 0.04, 200, 1e-7)
    np.testing.assert_allclose(b_nb, b_np, atol=1e-5, rtol=1e-5)

    # 2. Adaptive CD
    pen = np.linspace(0.02, 0.2, p)
    ba_nb, ra_nb = np.zeros(p), y.copy()
    ba_np, ra_np = np.zeros(p), y.copy()
    K._cd_enet_adaptive_colmajor_nb(Xt, col_sq, ba_nb, ra_nb, pen, 0.02, 200, 1e-7)
    K._cd_enet_adaptive_colmajor_np(Xt, col_sq, ba_np, ra_np, pen, 0.02, 200, 1e-7)
    np.testing.assert_allclose(ba_nb, ba_np, atol=1e-5, rtol=1e-5)

    # 3. Weighted CD
    w = rng.uniform(0.3, 1.0, size=n)
    bw_nb = K._cd_enet_weighted_colmajor_nb(Xt, y, w, np.zeros(p), 0.08, 0.04, 200, 1e-7)
    bw_np = K._cd_enet_weighted_colmajor_np(Xt, y, w, np.zeros(p), 0.08, 0.04, 200, 1e-7)
    np.testing.assert_allclose(bw_nb, bw_np, atol=1e-5, rtol=1e-5)

    # 4. Wild precompute + inversion
    z = rng.standard_normal(n)
    x = z + 0.3 * rng.standard_normal(n)
    d = rng.uniform(1.0, 1.5, size=n)
    W = np.where(rng.integers(0, 2, size=(199, n)) == 0, -1.0, 1.0)
    out_nb = K._wild_precompute_nb(z, x, y, d, W)
    out_np = K._wild_precompute_blas(z, x, y, d, W)
    for a, b in zip(out_nb[:-1], out_np[:-1]):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    assert abs(out_nb[-1] - out_np[-1]) < 1e-10

    # 5. Rank perm p-value
    perms = np.array([rng.permutation(n) for _ in range(99)], dtype=np.int64)
    p_nb = K._rank_perm_pval_nb(z, y, perms)
    p_np = K._rank_perm_pval_np(z, y, perms)
    assert abs(p_nb - p_np) < 1e-12

    # 6. Full CP sweep-line
    a_i = rng.standard_normal(n)
    b_i = rng.uniform(-0.2, 0.2, size=n)
    lo_nb, hi_nb = K._full_cp_ridge_sweep_nb(a_i, b_i, -0.5, 0.85, n - 3, 0.5)
    lo_np, hi_np = K.full_cp_ridge_sweep(a_i, b_i, -0.5, 0.85, n - 3, 0.5)
    assert abs(lo_nb - lo_np) < 1e-12 and abs(hi_nb - hi_np) < 1e-12


@pytest.mark.parametrize("method", ["auto", "wild", "fast", "rank", "signflip"])
def test_elasticnet_all_methods_p_gt_n(method: str):
    """Test all 5 coefficient-CI methods in high-dimensional p > n setting."""
    X, y, beta = _make_data(n=100, p=130, rho=0.5, seed=44)
    est = ConformalElasticNet(l1_ratio=0.5, alpha=0.05, method=method, n_boot=299, random_state=44)
    res = est.fit(X, y, features=[0, 1, 10])
    assert isinstance(res, ElasticNetResult)
    assert res.ci.shape == (3, 2)
    assert np.all(np.isfinite(res.ci))
    assert np.all(res.ci[:, 1] > res.ci[:, 0])
    # Strong signals x0=1.8, x1=-1.4 should be significant; null x10=0 should have CI near 0
    assert res.p_values[0] < 0.05
    assert res.p_values[1] < 0.05
    assert res.ci[0, 0] <= beta[0] + 0.8 and res.ci[0, 1] >= beta[0] - 0.8
    # Prediction intervals via CV+ work with zero extra fitting!
    X_te = np.random.default_rng(99).standard_normal((15, 130))
    yp, lo, hi = res.predict_interval(X_te)
    assert yp.shape == (15,) and lo.shape == (15,) and hi.shape == (15,)
    assert np.all(hi > lo)
    summary = res.summary(feature_names=["treat", "conf", "x2"])
    assert "ConformalElasticNet" in summary
    assert "treat" in summary


def test_conformal_ridge_all_p_and_full_cp_coverage():
    """Verify ConformalRidge all-p inference and Burnaev-Vovk Full CP empirical coverage."""
    X_all, y_all, beta = _make_data(n=220, p=30, rho=0.4, seed=55)
    X_tr, y_tr = X_all[:120], y_all[:120]
    X_te, y_te = X_all[120:], y_all[120:]

    res = ConformalRidge(alpha=0.05, method="auto", n_boot=299, random_state=55).fit(X_tr, y_tr)
    assert res.ci.shape == (30, 2)
    assert np.all(np.isfinite(res.ci))
    assert res.p_values[0] < 0.01
    # Check Burnaev-Vovk Full CP empirical coverage on 100 test points
    _, lo, hi = res.predict_interval(X_te, method="full")
    cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
    assert cov >= 0.88, f"Burnaev-Vovk Full CP coverage too low: {cov:.3f}"
    # Check Jackknife+ too
    _, lo_j, hi_j = res.predict_interval(X_te, method="jackknife_plus")
    cov_j = float(np.mean((y_te >= lo_j) & (y_te <= hi_j)))
    assert cov_j >= 0.88, f"Ridge Jackknife+ coverage too low: {cov_j:.3f}"


def test_conformal_lasso_heavy_tail_rank_beats_width():
    """Verify ConformalLasso with method='rank' stays tight & bounded under Pareto(1.5) heavy tails."""
    X, y, beta = _make_data(n=140, p=100, rho=0.5, seed=77, heavy=True)
    res_rank = ConformalLasso(alpha=0.05, method="rank", n_boot=399, random_state=77).fit(X, y, features=[0])
    res_wild = ConformalLasso(alpha=0.05, method="wild", n_boot=399, random_state=77).fit(X, y, features=[0])
    w_rank = float(res_rank.ci[0, 1] - res_rank.ci[0, 0])
    w_wild = float(res_wild.ci[0, 1] - res_wild.ci[0, 0])
    assert np.isfinite(w_rank) and w_rank > 0
    assert res_rank.ci[0, 0] <= beta[0] <= res_rank.ci[0, 1]
    assert w_rank < w_wild * 0.9


def test_active_features_shortcut_and_input_validation():
    X, y, _ = _make_data(n=90, p=40, seed=88)
    res = ConformalLasso(n_boot=199, random_state=88).fit(X, y, features="active")
    assert res.feature_indices.size >= 1
    assert res.active_mask.shape == (40,)

    with pytest.raises(ValueError):
        ConformalElasticNet(l1_ratio=1.5)
    with pytest.raises(ValueError):
        ConformalElasticNet(alpha=1.2)
    with pytest.raises(ValueError):
        ConformalElasticNet(method="bogus")
    with pytest.raises(ValueError):
        ConformalElasticNet().fit(X, y[:-1])
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        ConformalElasticNet().fit(X_nan, y)
    with pytest.raises(ValueError):
        res.predict_interval(X[:5], method="full")  # Full CP is Ridge-only


def test_integer_and_unavailable_conformal_ranks():
    from conformalstatsmodels._elasticnet._prediction import _plus_bounds, _excluded
    for n, alpha, expected in [(10, .05, 0), (18, .05, 0), (19, .05, 1),
                               (99, .29, 29), (49, .58, 29), (49, .14, 7)]:
        assert _excluded(n, alpha) == expected
        scores = np.arange(1., n+1)[:,None]
        lo, hi = _plus_bounds(-scores, scores, alpha)
        bound = n+1-expected if expected else np.inf
        assert lo[0] == -bound and hi[0] == bound


def test_small_sample_prediction_bounds():
    rng = np.random.default_rng(2026)
    for n in (10,19):
        X = rng.normal(size=(n,2))
        y = rng.normal(size=n)
        for cls,method in [(ConformalLasso, "cv_plus"), (ConformalRidge, "jackknife_plus"),
                           (ConformalRidge,"full")]:
            result = cls(alpha=.05,n_boot=99,random_state=3).fit(X,y,features=[0])
            _,lo,hi = result.predict_interval(np.zeros((1,2)),method=method)
            if n == 10:
                assert np.isneginf(lo[0]) and np.isposinf(hi[0])
            else:
                assert np.isfinite([lo,hi]).all() and hi[0]>=lo[0]
