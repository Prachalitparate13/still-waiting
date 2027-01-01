# %% [markdown]
# # Still Waiting: pricing pledges that are charged only if a pet has no home yet
#
# A donor promises, say, RM10 for Milo. On day 30 after listing, the rescuer checks in.
# **Still waiting: the pledge is charged and pays for Milo's next month. Adopted, or no check-in: nobody pays.**
#
# The product needs one number: the chance that a pet is still waiting on day 30 or day 90.
# It tells donors what they are likely to pay, tells shelters how much cash to expect, and shows when
# a rescuer reports far more waiting pets than is plausible.
#
# This notebook trains that model, compares it with baselines, tests the three uses, and exports the
# weights that the web app loads. Payments, pledges and fraud here are **simulated** and labelled as such.
# Pet data: PetFinder.my.

# %%
import json, os, re, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore", category=FutureWarning)
DAYS = [7, 30, 90]
rng = np.random.default_rng(0)

# %% [markdown]
# ## Data
# On Kaggle this uses the full Adoption Prediction training file, keeping listings for a single pet.
# Elsewhere it uses `petfinder-mini`, TensorFlow's public subset of the same data, which has no rescuer ID.

# %%
def csvs(root):
    """Every CSV under root, without walking the folders that hold thousands of photos or metadata files."""
    for folder, subs, files in os.walk(root):
        subs[:] = [x for x in subs if not re.search("image|sentiment|metadata", x.lower())]
        yield from (Path(folder) / f for f in files if f.endswith(".csv"))

def load():
    for root in (Path("/kaggle/input"), Path("data")):
        found = sorted(csvs(root))
        for f in (x for x in found if x.name == "train.csv"):
            d = pd.read_csv(f)
            if {"AdoptionSpeed", "RescuerID"} <= set(d):
                breeds = pd.read_csv(next(x for x in found if "breedlabels" in x.name.lower().replace("_", ""))).set_index("BreedID").BreedName
                d = d[d.Quantity == 1].copy()
                d["Breed1"] = d.Breed1.map(breeds).fillna("Mixed Breed")
                yn = {1: "Yes", 2: "No", 3: "Not Sure"}
                for c, m in {"Type": {1: "Dog", 2: "Cat"}, "Gender": {1: "Male", 2: "Female"},
                             "MaturitySize": {1: "Small", 2: "Medium", 3: "Large", 4: "Large"},
                             "FurLength": {1: "Short", 2: "Medium", 3: "Long"},
                             "Vaccinated": yn, "Sterilized": yn,
                             "Health": {1: "Healthy", 2: "Minor Injury", 3: "Serious Injury"}}.items():
                    d[c] = d[c].map(m).fillna("Unknown")
                return d, "full competition data"
    f = next(Path(".").rglob("petfinder-mini.csv"), None) or next(Path("..").rglob("petfinder-mini.csv"))
    return pd.read_csv(f), "petfinder-mini (public subset)"

raw, source = load()
raw["Description"] = raw.Description.fillna("")
# Some descriptions were edited after the adoption. They give the answer away, so those rows are dropped.
LEAK = r"(?:been|already|finally|got|is now) adopted|yeay|found (?:a|his|her|their) (?:new |forever |good )*home|no longer available|passed away"
leaky = raw.Description.str.lower().str.contains(LEAK)
d = raw[~leaky].drop_duplicates().reset_index(drop=True)
Y = np.stack([d.AdoptionSpeed.values >= k for k in (2, 3, 4)], 1)   # still waiting after day 7, 30, 90
# Listings by one rescuer (or sharing one description) stay in the same fold.
group_by = "RescuerID" if "RescuerID" in d else "Description"
key = d[group_by].where(d[group_by].str.len() > 0, d.index.astype(str))
groups = pd.factorize(key)[0]
print(f"{source}: {len(raw):,} rows, {leaky.sum()} leaky rows dropped, {len(d):,} kept, grouped by {group_by}")
print("share still waiting:", dict(zip(DAYS, Y.mean(0).round(3))))

# %% [markdown]
# ## Features and model
# Three logistic regressions, one per interval: *given that the pet was still waiting at the start,
# is it still waiting at the end?* Multiplying them gives a waiting curve that can never rise.
# Inputs are the listing form only. Everything is a weighted sum, so the browser can run it in a few lines.
#
# Adding the words of the description is tested too, as "form + text". It looks better when one rescuer's
# listings are split across folds, and worse when whole rescuers are held out: it learns who wrote the
# listing. So the app does not use it.

# %%
CATS = ["Type", "Breed1", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Sterilized", "Health"]
KNOTS = {"Age": [0, 2, 4, 12, 36], "PhotoAmt": [0, 1, 3, 6], "Fee": [0, 50, 200], "Words": [0, 15, 50, 120]}
COMMON = set(d.Breed1.value_counts().loc[lambda s: s >= 40].index)

def features(r):
    """Must match features() in app/model.js. The fixtures exported below test that."""
    n = {"Age": r["Age"], "PhotoAmt": r["PhotoAmt"], "Fee": r["Fee"], "Words": len(r["Description"].split())}
    x = {f"{k}>{c}": max(0.0, np.log1p(v) - np.log1p(c)) for k, v in n.items() for c in KNOTS[k]}
    x["Fee=0"] = float(n["Fee"] == 0)
    for c in CATS:
        v = r[c] if c != "Breed1" or r[c] in COMMON else "Other"
        x[f"{c}={v}"] = 1.0
    return x

F = [features(r) for r in d.to_dict("records")]

def word_list(texts):
    """Common words, minus those nearly always capitalised: mostly people's names and places."""
    seen, caps = {}, {}
    for t in texts:
        for w in set(re.findall(r"[A-Za-z]{3,}", t)):
            l = w.lower(); seen[l] = seen.get(l, 0) + 1; caps[l] = caps.get(l, 0) + w[0].isupper()
    ok = [w for w, n in seen.items() if n >= 40 and caps[w] / n < .7 and "adopted" not in w]
    return sorted(sorted(ok, key=lambda w: (-seen[w], w))[:800])

def design(tr):
    dv = DictVectorizer().fit([F[i] for i in tr])
    tv = TfidfVectorizer(token_pattern="[a-z]{3,}", vocabulary=word_list(d.Description.iloc[tr]), sublinear_tf=True).fit(d.Description.iloc[tr])
    from scipy.sparse import hstack
    form = dv.transform(F)
    return dv, tv, form, hstack([form, tv.transform(d.Description)]).tocsr()

def chain(make, X, tr, te):
    """Fit one model per interval on the pets still at risk; return cumulative chances for te."""
    out, models, cum = [], [], 1.0
    for k in range(3):
        risk = tr if k == 0 else tr[Y[tr, k - 1]]
        m = make().fit(X[risk], Y[risk, k])
        cum = cum * m.predict_proba(X[te])[:, 1]; out.append(cum); models.append(m)
    return np.stack(out, 1), models

logreg = lambda: LogisticRegression(C=.3, max_iter=1000)
trees = lambda: HistGradientBoostingClassifier(learning_rate=.05, max_iter=150, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5, random_state=0)
band = d.Type + pd.cut(d.Age, [-1, 2, 6, 12, 36, 999]).astype(str)
names = ["Flat average", "Species x age table", "Boosted trees, form only", "Logistic, form only", "Logistic, form + text"]
P = {n: np.zeros(Y.shape) for n in names}
for tr, te in GroupKFold(5).split(Y, groups=groups):
    _, _, form, full = design(tr)
    P[names[0]][te] = Y[tr].mean(0)
    P[names[1]][te] = pd.DataFrame(Y[tr]).groupby(band.iloc[tr].values).mean().reindex(band.iloc[te]).fillna(pd.Series(Y[tr].mean(0))).values
    dense = form.toarray()
    P[names[2]][te] = chain(trees, dense, tr, te)[0]
    P[names[3]][te] = chain(logreg, form, tr, te)[0]
    P[names[4]][te] = chain(logreg, full, tr, te)[0]

# %% [markdown]
# ## Does it beat simple baselines?
# Every number is out of fold. Brier score is the mean squared error of the stated chance; lower is better.

# %%
rows = []
for n, p in P.items():
    for k, day in enumerate(DAYS):
        rows.append({"model": n, "day": day, "AUC": roc_auc_score(Y[:, k], p[:, k]) if n != names[0] else .5,
                     "Brier": brier_score_loss(Y[:, k], p[:, k]), "log loss": log_loss(Y[:, k], p[:, k])})
scores = pd.DataFrame(rows)
print(scores.pivot(index="model", columns="day", values=["AUC", "Brier"]).loc[names].round(4).to_string())
best = P[names[3]]   # the model the app uses

# 95% interval for the improvement over the species x age table, resampling whole groups.
ng = groups.max() + 1
for k, day in enumerate(DAYS):
    gain = (P[names[1]][:, k] - Y[:, k]) ** 2 - (best[:, k] - Y[:, k]) ** 2
    tot, cnt = np.bincount(groups, gain, ng), np.bincount(groups, minlength=ng)
    w = rng.multinomial(ng, np.ones(ng) / ng, 1000)
    lo, hi = np.percentile(w @ tot / (w @ cnt), [2.5, 97.5])
    print(f"day {day}: Brier improvement over table {gain.mean():.4f} (95% interval {lo:.4f} to {hi:.4f})")

# %% [markdown]
# ## Are the chances honest?
# Donors see these numbers, so "60%" has to mean about 60 in 100.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
ece = {}
for ax, k in zip(axes, (1, 2)):
    q = pd.qcut(best[:, k], 10, labels=False)
    c = pd.DataFrame({"p": best[:, k], "y": Y[:, k], "q": q}).groupby("q").mean()
    ece[DAYS[k]] = (c.p - c.y).abs().mean()
    ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1); ax.plot(c.p, c.y, color="#2a78d6", lw=2, marker="o", ms=8, mec="white")
    ax.set(title=f"Still waiting on day {DAYS[k]}", xlabel="Chance the model gave", xlim=(0, 1), ylim=(0, 1))
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Share that really were waiting"); plt.tight_layout(); plt.show()
print("average gap between stated and real, by tenths:", {k: round(v, 3) for k, v in ece.items()})

# %% [markdown]
# ## Where is it wrong?

# %%
seg = pd.concat([d.Type, pd.cut(d.Age, [-1, 3, 12, 999], labels=["0-3 months", "4-12 months", "over 1 year"]).astype(str),
                 d.Health, pd.Series(np.where(d.PhotoAmt == 0, "no photo", "has photo")),
                 pd.Series(np.where(d.Description.str.split().str.len() < 10, "under 10 words", "10+ words"))])
err = pd.DataFrame({"segment": seg.values, "said": np.tile(best[:, 1], 5), "real": np.tile(Y[:, 1], 5)})
err["sq"] = (err.said - err.real) ** 2
t = err.groupby("segment").agg(pets=("said", "size"), said=("said", "mean"), real=("real", "mean"), brier=("sq", "mean"))
t["gap"] = t.said - t.real
print(t.round(3).to_string())

# %% [markdown]
# ## One rescuer's pets wait alike
# Some rescuers' pets wait longer, or shorter, than the listings suggest. A range or a fraud check that
# treats pets as independent would be far too sure of itself. So the size of that swing (SHOCK, in
# log-odds) and the review limit are set on half of the real rescuers with 10 or more pets, and both uses
# are tested on the other half. Without rescuer IDs, pets are grouped at random and the swing is assumed.

# %%
real = "RescuerID" in d
if real:
    teams = [np.flatnonzero(groups == g) for g in np.flatnonzero(np.bincount(groups) >= 10)]
    teams = [teams[i] for i in rng.permutation(len(teams))]
else:
    teams = list(rng.permutation(len(d))[:len(d) // 20 * 20].reshape(-1, 20))
tune, test = teams[:len(teams) // 2], teams[len(teams) // 2:]
wait = Y[:, 1].astype(float)

def spread(a, p, shock):
    v = p * (1 - p)
    return np.sqrt((a * a * v).sum() + (shock * (a * v).sum()) ** 2)

def z_score(p, reported, shock):
    return (reported.sum() - p.sum()) / spread(np.ones_like(p), p, shock)

SHOCK, LIMIT = .5, 2.33
if real:
    p = [best[t, 1] for t in tune]; v = np.array([(q * (1 - q)).sum() for q in p])
    miss = np.array([wait[t].sum() - q.sum() for t, q in zip(tune, p)])
    SHOCK = float(np.sqrt(max(0, (miss ** 2 - v).sum() / (v ** 2).sum())))
    LIMIT = float(np.quantile([z_score(q, wait[t], SHOCK) for t, q in zip(tune, p)], .95))   # review about 1 in 20
print(f"{len(tune)} rescuers to tune, {len(test)} to test ({'real' if real else 'random groups'}); swing {SHOCK:.2f}, limit {LIMIT:.2f}")

# %% [markdown]
# ## Use 1: how much cash will a rescuer's pledges bring in?
# **Simulated** pledges on **real** outcomes of the test rescuers. All pledges on one pet pay or lapse
# together. The "wide" range is the one the app shows. It allows for the shared swing, and its width is set
# so that it would have held 80% of the time for the tuning rescuers.

# %%
WIDTH = 1.2816   # an 80% range if the formula were exactly right
if real:
    miss = []
    for t in tune:
        for _ in range(50):
            a = rng.lognormal(4, .8, len(t)).round(); p = best[t, 1]
            miss.append(abs((a * (p - wait[t])).sum()) / spread(a, p, SHOCK))
    WIDTH = float(np.quantile(miss, .8))
print(f"range width {WIDTH:.2f}")
res = {n: [] for n in (names[0], names[1], names[3])}
for t in test:
    for _ in range(50):
        a = rng.lognormal(4, .8, len(t)).round(); got = (a * wait[t]).sum()
        for n in res:
            p = P[n][t, 1]; miss = abs((a * p).sum() - got)
            res[n].append((miss / a.sum(), miss <= 1.2816 * spread(a, p, 0), miss <= WIDTH * spread(a, p, SHOCK)))
print(pd.DataFrame({n: np.mean(x, 0) for n, x in res.items()}, index=["typical error", "inside plain 80% range", "inside wide 80% range"]).T.round(3).to_string())

# %% [markdown]
# ## Use 2: does the "still waiting" count look plausible?
# A dishonest rescuer could report adopted pets as still waiting. Compare the reported count with what the
# model expects. Honest counts are the test rescuers' **real** outcomes; cheating is **simulated** by
# hiding a share of their real adoptions.

# %%
rows = []
for label, lo, hi in (("10-19 pets", 10, 20), ("20+ pets", 20, 10 ** 9), ("all", 10, 10 ** 9)):
    some = [t for t in test if lo <= len(t) < hi]
    row = {"rescuers": label, "count": len(some)}
    for hide in (0, .5, 1):
        row["honest, flagged" if hide == 0 else f"hiding {hide:.0%}, caught"] = np.mean(
            [z_score(best[t, 1], np.maximum(wait[t], rng.random(len(t)) < hide), SHOCK) > LIMIT for t in some for _ in range(20)])
    rows.append(row)
print(pd.DataFrame(rows).set_index("rescuers").round(3).to_string())

# %% [markdown]
# ## Money: cost and funds per 1,000 monthly users
# These are **assumptions**, not measurements. Three scenarios show how much depends on them.
# Payment fee: Stripe Malaysia's announced standard domestic card rate from 1 February 2027, 1.7% + RM0.50.
# Each donor is charged once for all pledges due on a day, so the fixed fee is paid once.

# %%
pay = best[:, 1].mean()
econ = []
for name, conv, pledges, amount in (("low", .003, 2, 10), ("middle", .01, 3, 10), ("high", .02, 3, 15)):
    promised = 1000 * conv * pledges * amount
    charged = promised * pay * .95                                   # 5% of cards fail
    charges = 1000 * conv * (1 - (1 - pay) ** pledges) * .95
    fees = charged * .017 + charges * .5
    econ.append({"scenario": name, "donors": 1000 * conv, "promised RM": promised, "charged RM": charged, "card fees RM": fees, "to pets RM": charged - fees})
econ = pd.DataFrame(econ).set_index("scenario"); print(econ.round(1).to_string())

# %% [markdown]
# ## Export for the web app
# The app gets weights only: no listings, IDs or photos. The fixtures are made-up pets.

# %%
everyone = np.arange(len(d)); dv, _, form, _ = design(everyone)
_, models = chain(logreg, form, everyone, everyone)
cols = list(dv.get_feature_names_out())
mean = np.asarray(form.mean(0)).ravel()
coef = np.stack([m.coef_[0] for m in models], 1)
model = {"shock": SHOCK, "width": WIDTH, "limit": LIMIT, "knots": KNOTS, "cats": CATS, "bias": [float(m.intercept_[0]) for m in models],
         "weights": {c: [round(float(v), 5) for v in coef[i]] for i, c in enumerate(cols)},
         "mean": {c: round(float(mean[i]), 5) for i, c in enumerate(cols)}}
base = {"Type": "Dog", "Age": 24, "Breed1": "Mixed Breed", "Gender": "Male", "MaturitySize": "Medium", "FurLength": "Short",
        "Vaccinated": "Yes", "Sterilized": "No", "Health": "Healthy", "Fee": 0, "PhotoAmt": 2,
        "Description": "Friendly stray dog looking for a loving home. Loves children, very loyal!"}
fixtures = [base, {**base, "Type": "Cat", "Breed1": "Siamese", "Age": 2, "PhotoAmt": 8, "FurLength": "Long"},
            {**base, "Description": "", "PhotoAmt": 0, "Age": 0, "Fee": 350}, {**base, "Breed1": "Very Rare Breed", "Health": "Serious Injury", "Age": 200},
            {**base, "Description": "Kucing comel!! caf\u00e9 \U0001F431 012-3456789 PLEASE help help HELP\n\nvaccinated & dewormed"}]
for f in fixtures:
    x = dv.transform([features(f)])
    f["expected"] = np.cumprod([m.predict_proba(x)[0, 1] for m in models]).tolist()
OUT = Path("app") if Path("app").is_dir() else Path(".")
(OUT / "model.json").write_text(json.dumps(model, separators=(",", ":"))); (OUT / "fixtures.json").write_text(json.dumps(fixtures, indent=1))
assert (np.diff([f["expected"] for f in fixtures], axis=1) <= 0).all()
print(f"model.json {(OUT / 'model.json').stat().st_size / 1024:.0f} KB")
