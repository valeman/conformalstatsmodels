"""Synchronize an explicit set of owner-maintained modules between sibling checkouts.

Run without flags to verify both copies. --write updates only the managed files.
A wheel or source installation never invokes this maintainer tool.
"""
import argparse
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
SRC = BASE / "project/src/conformalstatsmodels"
PC = ROOT / "repo/project/src/pyconformal"
REGRESSION = ("ConformalOLS", "ConformalRidge", "ConformalLasso", "ConformalElasticNet")
NATIVE = ("OLS", "WLS", "GLS", "GLM", "Logit", "Probit", "Poisson", "NegativeBinomial", "ZeroInflatedPoisson", "MNLogit")
SHARED = (
    "__init__", "_common", "_results", "families", "linear", "glm", "panel",
    "diagnostics", "iv", "vecm", "volatility", "model_selection",
    "mixed", "ts_econ", "discrete_extra",
    "api", "tsa", "formula/__init__", "formula/api", "robust",
)
FORECAST = ("auto", "ets", "univariate", "_quantile", "_tracker_kernel", "intermittent", "mstl", "csp")
parser = argparse.ArgumentParser()
parser.add_argument("--write", action="store_true")
args = parser.parse_args()
different = []


def sync(path, text):
    if path.is_file() and path.read_text() == text:
        return
    different.append(path.relative_to(ROOT))
    if args.write:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(text)


for directory, source, target, modules in [
    ("ConformalOLS", "conformal_ols", "_ols", ("__init__", "_kernels", "ols")),
    ("ConformalElasticNet", "conformal_elasticnet", "_elasticnet",
     ("__init__", "_kernels", "_solvers", "_core", "_prediction")),
]:
    for mod in modules:
        data = (ROOT / directory / "project/src" / source / (mod + ".py")).read_text()
        data = data.replace("from " + source + ".", "from .")
        sync(SRC / target / (mod + ".py"), data)
        sync(PC / "statsmodels" / target / (mod + ".py"), data)
    test = "test_" + source + ".py"
    body = (ROOT / directory / "project/tests" / test).read_text()
    body = body.replace("from " + source, "from conformalstatsmodels." + target)
    body = body.replace("import " + source, "import conformalstatsmodels." + target)
    body = body.replace('/ "src" / "' + source + '"', '/ "src" / "conformalstatsmodels" / "' + target + '"')
    sync(BASE / "project/tests" / test, body)

for mod in SHARED:
    data = (SRC / (mod + ".py")).read_text()
    if mod == "__init__":
        data = data.replace('__version__ = "0.2.0"\n', "")
    sync(PC / "statsmodels" / (mod + ".py"), data)

for path in [PC / (mod + ".py") for mod in FORECAST] + list((PC / "_csp_engines").glob("*.py")):
    data = path.read_text().replace("from pyconformal.", "from conformalstatsmodels._forecast.")
    sync(SRC / "_forecast" / path.relative_to(PC), data)
sync(SRC / "_forecast" / "__init__.py", '"""Forecasting engines from pyconformal."""\n')
for component in ("ConformalOLS", "ConformalElasticNet"):
    if (ROOT / component / "LICENSE").read_text().strip() != (ROOT / "repo/LICENSE").read_text().strip():
        raise RuntimeError(f"Check the source licence for {component}")
sync(BASE / "THIRD_PARTY_NOTICES.md",
     "# Bundled sources\n\nThe regression engines in _ols and _elasticnet are from ConformalOLS "
     "and ConformalElasticNet. The forecasting engines in _forecast are from pyconformal. "
     "Imports have been adjusted for the local package. The following notice applies to these sources.\n\n"
     + (ROOT / "repo/LICENSE").read_text()
     + "\n## Forecasting adapter licence\n\nThe optional adapter includes a bisection routine "
       "from skaters. The corresponding licence follows.\n\nMIT License. Copyright (c) Peter Cotton.\n"
     + (ROOT / "repo/THIRD_PARTY_NOTICES.md").read_text().split("MIT License. Copyright (c) Peter Cotton.")[1].split("## Further methods")[0])
for name in ("test_models.py", "test_reference.py"):
    path = BASE / "project/tests" / name
    if path.is_file():
        sync(PC.parents[1] / "tests" / ("test_statsmodels_" + name[5:]),
             path.read_text().replace("import conformalstatsmodels.api as sm", "import pyconformal.statsmodels.api as sm"))

if different and not args.write:
    raise SystemExit("Out of sync: " + ", ".join(map(str, different)))
print(len(different), "managed files updated" if args.write else "differences")
