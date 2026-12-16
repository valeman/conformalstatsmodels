"""Paired simulation of coverage, width and runtime. Run with the reference extra."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import time
import platform

import numpy as np
import statsmodels.api as ref
import conformalstatsmodels.api as sm


def metrics(y, lo, hi):
    assert np.isfinite([lo, hi]).all() and np.all(lo <= hi)
    out = (lo-y).clip(min=0.)+(y-hi).clip(min=0.)
    return [(out == 0).mean(), (hi-lo).mean(), (hi-lo+20*out).mean()]


def simulate(reps):
    # The trained, calibrated, and evaluation rows are disjoint. Rows are iid
    # within each setting. Estimate uncertainty over the independent replications.
    for case in ("Gaussian", "5% outliers", "exp variance"):
        runs = []
        for i in range(reps):
            rng = np.random.default_rng(55000+i)
            x = sm.add_constant(rng.normal(size=(711, 5)))
            e = rng.normal(size=len(x))
            if case == "5% outliers":
                e *= np.where(rng.random(len(x)) < .05, 15., 1.)
            if case == "exp variance":
                e *= np.exp(.75*x[:, 1])
            y = x @ [1., 2., -.8, .4, -.1, .5] + e
            xt, yt = x[455:], y[455:]
            obs = []
            for stop in (256, 455):
                fit = ref.OLS(y[:stop], x[:stop]).fit()
                lo, hi = fit.get_prediction(xt).conf_int(obs=True, alpha=.10).T
                obs.append(metrics(yt, lo, hi))
            res = sm.OLS(y[:256], x[:256]).fit()
            pred = res.calibrate(x[256:455],y[256:455]).predict_interval(xt, alpha=.10)
            obs.append(metrics(yt, *pred.T))
            runs.append(obs)
        table = np.asarray(runs)
        print(case, "method,coverage,coverage_SE,width,interval_score")
        for a, label in enumerate(("reference256", "reference455", "split256+199")):
            hits, width, score = table[:, a].mean(axis=0)
            print(f"{label},{hits:.5f},{table[:,a,0].std(ddof=1)/np.sqrt(reps):.5f},{width:.5f},{score:.5f}")
        diff = table[:, 2, 2] - table[:, 1, 2]
        print(f"paired score delta vs 455, estimate={diff.mean():.4f} SE={diff.std(ddof=1)/np.sqrt(reps):.4f}")


def timing():
    r = np.random.default_rng(531)
    x = sm.add_constant(r.normal(size=(1500, 8)))
    eta = .3*x[:,1] - .2*x[:,2] + .05
    print("fit and retrieve params + 500 predictions. Warm median [Q1, Q3] ms for 51 paired calls")
    for cls, y in [
        ("OLS", eta + r.normal(size=len(x))),
        ("WLS", eta + r.normal(size=len(x))),
        ("GLS", eta + r.normal(size=len(x))),
        ("GLM", eta + r.normal(size=len(x))),
        ("Logit", r.binomial(1, 1/(1+np.exp(-eta)))),
        ("Probit", r.binomial(1, 1/(1+np.exp(-eta)))),
        ("Poisson", r.poisson(np.exp(eta))),
        ("RLM", eta + r.standard_t(3, size=len(x))),
        ("QuantReg", eta + r.standard_t(3, size=len(x))),
    ]:
        kwargs = {"WLS":dict(weights=np.exp(eta[:1000])), "GLS":dict(sigma=np.exp(eta[:1000]))}.get(cls,{})
        def run(api):
            model = getattr(api, cls)(y[:1000], x[:1000], **kwargs)
            fit = model.fit(disp=False) if cls in ("Logit", "Probit", "Poisson") else model.fit()
            return np.asarray(fit.params), np.asarray(fit.predict(x[1000:]))
        a, b = run(sm), run(ref)
        if cls == "QuantReg":
            def loss(params):
                return np.mean(abs(y[:1000] - x[:1000]@params))
            if loss(a[0]) > loss(b[0]) + 1e-7:
                raise ValueError("Worse median regression objective")
            print("Median absolute objectives", loss(a[0]), loss(b[0]))
        else:
            for c,d in zip(a,b):
                np.testing.assert_allclose(c, d, atol=1e-7, rtol=1e-7)
        ms = np.zeros((51, 2))
        for i in range(len(ms)):
            for j in ((0,1) if i%2 else (1,0)):
                start = time.perf_counter_ns()
                run((sm,ref)[j])
                ms[i,j] = (time.perf_counter_ns()-start)*1e-6
        print(cls, "ours, reference", np.percentile(ms,[50,25,75],axis=0).round(4).T.tolist(),
              "reference/ours",round(np.median(ms[:,1])/np.median(ms[:,0]),2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", default=300, type=int)
    args = ap.parse_args()
    print(platform.machine(), platform.python_version(), np.__version__, ref.__version__, args.reps)
    simulate(args.reps)
    timing()
