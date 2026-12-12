"""Crea y ejecuta el notebook de la serie de MMM. Uso: ../causalimpact-ga4/.venv/Scripts/python build_notebook.py"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
(ROOT / "notebooks").mkdir(exist_ok=True)
(ROOT / "figures").mkdir(exist_ok=True)

cells = []
md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

md("""
# Marketing mix models with a known answer

Companion notebook to a blog series. The data is invented, so the true return of every channel is known.

| Section | Blog post |
|---|---|
| 1. The data and its checks | Part 1: what a marketing mix model is |
| 2. Bayesian or not | Part 2: two ways of measuring |
| 3. Calibrating with an experiment | Part 3: calibration |
| 4. The real libraries (not done yet) | Part 4, to come |

Sections 1 to 3 use a deliberately small linear model written with NumPy, **without adstock or saturation**. It shows the ideas. It is not Robyn, Meridian or PyMC-Marketing.
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
""")

md("""
## 1. The data and its checks

Three years of weekly data. TV and search budgets move together, as they often do. `placebo` is spend that sells nothing.
""")

code("""
WEEKS = 156
TRUE = {"tv": 3.0, "search": 2.0, "social": 4.0, "placebo": 0.0}   # sales per euro

week = pd.date_range("2024-01-01", periods=WEEKS, freq="W-MON")
tv = rng.uniform(50, 150, WEEKS)
df = pd.DataFrame({
    "week": week,
    "tv": tv,
    "search": tv * 0.8 + rng.normal(0, 4, WEEKS),   # follows TV closely
    "social": rng.uniform(20, 80, WEEKS),
    "placebo": rng.uniform(20, 80, WEEKS),
})
season = 80 * np.sin(2 * np.pi * np.arange(WEEKS) / 52)
df["season"] = season
df["sales"] = 1000 + season + sum(TRUE[c] * df[c] for c in TRUE) + rng.normal(0, 60, WEEKS)
df.head()
""")

code("""
channels = list(TRUE)
checks = {
    "one row per week": df.week.diff().dropna().eq(pd.Timedelta(weeks=1)).all(),
    "no missing values": not df.isna().any().any(),
    "no negative spend": (df[channels] >= 0).all().all(),
    "at least two years": len(df) >= 104,
}
assert all(checks.values()), checks
checks
""")

code("""
df[channels].corr().round(2)
""")

md("""
TV and search have a correlation close to 1. Keep that in mind.

## 2. Bayesian or not

The last 12 weeks are held out. First, ridge regression (the family Robyn uses) with several penalties; penalty 0 is plain regression. Then a bootstrap to see how much the plain answer moves.
""")

code("""
features = channels + ["season"]
train, test = df.iloc[:-12], df.iloc[-12:]

def design(d):
    return np.column_stack([np.ones(len(d)), d[features].to_numpy()])

def ridge(d, lam):
    X, y = design(d), d.sales.to_numpy()
    penalty = lam * np.eye(X.shape[1]); penalty[0, 0] = 0
    return np.linalg.solve(X.T @ X + penalty, X.T @ y)

def mape(beta):
    return float(np.mean(np.abs(design(test) @ beta - test.sales) / test.sales) * 100)

rows = []
for lam in [0, 1000, 10000, 100000]:
    b = ridge(train, lam)
    rows.append({"penalty": lam, **{c: b[i + 1] for i, c in enumerate(channels)}, "error on held-out weeks %": mape(b)})
pd.DataFrame(rows).round(2)
""")

code("""
boot = np.array([ridge(train.iloc[rng.integers(0, len(train), len(train))], 0) for _ in range(2000)])
ridge_point = ridge(train, 0)
ridge_ci = np.percentile(boot, [5, 95], axis=0)
pd.DataFrame({"true": [TRUE[c] for c in channels],
              "estimate": ridge_point[1:5], "low 90%": ridge_ci[0, 1:5], "high 90%": ridge_ci[1, 1:5]},
             index=channels).round(2)
""")

md("""
Now the Bayesian version of the same linear model. Before seeing the data we say that each channel probably returns about 2 euros per euro, give or take 2. That is the **prior**. The data then narrows it down.
""")

code("""
def bayes(d, experiments=()):
    \"\"\"Linear regression with normal priors and known noise. experiments: (channel, measured return, standard error).\"\"\"
    X, y = design(d), d.sales.to_numpy()
    sigma = np.std(y - X @ ridge(d, 0))
    mean0 = np.array([1000] + [2.0] * len(channels) + [1.0])
    sd0 = np.array([1000] + [2.0] * len(channels) + [1.0])
    precision = np.diag(1 / sd0**2) + X.T @ X / sigma**2
    shift = mean0 / sd0**2 + X.T @ y / sigma**2
    for channel, value, se in experiments:
        i = 1 + channels.index(channel)
        precision[i, i] += 1 / se**2        # the experiment is one more observation
        shift[i] += value / se**2
    cov = np.linalg.inv(precision)
    return cov @ shift, cov

def summary(mean, cov):
    sd = np.sqrt(np.diag(cov))
    return pd.DataFrame({"true": [TRUE[c] for c in channels], "estimate": mean[1:5],
                         "low 90%": (mean - 1.645 * sd)[1:5], "high 90%": (mean + 1.645 * sd)[1:5]},
                        index=channels).round(2)

mean, cov = bayes(train)
print("error on held-out weeks %:", round(mape(mean), 2))
summary(mean, cov)
""")

code("""
# TV and search together: much better known than each one alone
w = np.zeros(len(mean)); w[1] = 1; w[2] = 0.8      # one euro of TV plus the 0.8 of search that comes with it
est, sd = w @ mean, np.sqrt(w @ cov @ w)
print(f"TV + its search: {est:.2f}  (90% from {est - 1.645*sd:.2f} to {est + 1.645*sd:.2f}), truth {3 + 2*0.8:.2f}")
""")

md("""
## 3. Calibrating with an experiment

Suppose a geo experiment measured the return of TV. Once measured well (3.0, the truth) and once measured badly (5.0, say because a control series broke). Both report the same small error.
""")

code("""
scenarios = {
    "no experiment": bayes(train),
    "good experiment": bayes(train, [("tv", 3.0, 0.3)]),
    "bad experiment": bayes(train, [("tv", 5.0, 0.3)]),
}
table = []
for name, (m, c) in scenarios.items():
    table.append({"scenario": name, **{ch: m[i + 1] for i, ch in enumerate(channels)}, "error on held-out weeks %": mape(m)})
table = pd.DataFrame(table).set_index("scenario").round(2)
table
""")

code("""
for name, (m, c) in scenarios.items():
    print(name); display(summary(m, c))
""")

code("""
TEXT = {
    "en": dict(ch=["TV", "Search", "Social", "Placebo"], x="Sales per euro (90% interval)", truth="truth",
               r="Regression + bootstrap", b="Bayesian", t2="Same data, two ways of measuring",
               names=["No experiment", "Good experiment", "Bad experiment"], t3="What one experiment does to the answer"),
    "es": dict(ch=["TV", "Buscadores", "Redes", "Placebo"], x="Ventas por euro (intervalo del 90 %)", truth="verdad",
               r="Regresión + bootstrap", b="Bayesiano", t2="Los mismos datos, dos formas de medir",
               names=["Sin experimento", "Experimento bueno", "Experimento malo"], t3="Lo que hace un experimento con la respuesta"),
}

def forest(series, t, title, path):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = ["#2f6fd6", "#d6336c", "#e8890c"]
    n = len(series)
    for k, (label, point, lo, hi) in enumerate(series):
        y = np.arange(4) + (k - (n - 1) / 2) * 0.22
        ax.hlines(y, lo, hi, color=colors[k], lw=2.5)
        ax.plot(point, y, "o", color=colors[k], label=label)
    for i, c in enumerate(channels):
        ax.plot([TRUE[c]] * 2, [i - 0.4, i + 0.4], color="black", ls="--", lw=1.2, label=t["truth"] if i == 0 else None)
    ax.set_yticks(range(4)); ax.set_yticklabels(t["ch"]); ax.invert_yaxis()
    ax.set_xlabel(t["x"]); ax.set_title(title, loc="left"); ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight")
    if path.endswith("-en.png"): plt.show()
    plt.close(fig)

for lang, t in TEXT.items():
    sd = np.sqrt(np.diag(cov))
    forest([(t["r"], ridge_point[1:5], ridge_ci[0, 1:5], ridge_ci[1, 1:5]),
            (t["b"], mean[1:5], (mean - 1.645 * sd)[1:5], (mean + 1.645 * sd)[1:5])],
           t, t["t2"], f"../figures/two-ways-{lang}.png")
    s = []
    for name, (m, c) in zip(t["names"], scenarios.values()):
        e = np.sqrt(np.diag(c))
        s.append((name, m[1:5], (m - 1.645 * e)[1:5], (m + 1.645 * e)[1:5]))
    forest(s, t, t["t3"], f"../figures/calibration-{lang}.png")
""")

md("""
## 4. The real libraries (not done yet)

Next: the same kind of data, with adstock and saturation, in Meridian and PyMC-Marketing.

- [ ] Add adstock and saturation to the generator, keeping the true returns known
- [ ] Fit PyMC-Marketing
- [ ] Fit Meridian (a GPU is recommended: try Colab)
- [ ] Does the placebo channel come out near zero in both?
- [ ] Do the two libraries agree on the ranking of channels?
- [ ] Calibrate both with the good and the bad experiment
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=300, resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, ROOT / "notebooks" / "mmm_known_answer.ipynb")

# salida en texto para revisar las cifras
for c in nb.cells:
    for o in c.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain")
        if t:
            print(t, "\n")
