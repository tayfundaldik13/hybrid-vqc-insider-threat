import json, os
import numpy as np
from scipy.stats import wilcoxon, shapiro, rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = {"quantum": "Hybrid-VQC", "nb": "Naive Bayes", "svm": "SVM", "singh": "BiLSTM", "rf": "Random Forest",
          "xgboost": "XGBoost", "mlp": "MLP", "transformer": "Transformer", "reshybnet": "ResHybNet", "ssl": "SCARF"}
ORDER = list(MODELS)
DS = {"CERT r4.2": "cert_r4.2", "CERT r5.2": "cert_r5.2", "SPEDIA": "spedia"}
SIZES = ["50", "100", "250", "500"]
MET8 = [("Accuracy", "acc"), ("F1", "f1"), ("Recall", "recall"), ("Precision", "precision"), ("AUC", "auc"),
        ("Kappa", "kappa"), ("MCC", "mcc"), ("Specificity", "specificity")]
TEST = ["f1", "recall", "auc"]
RANKM = ["f1", "recall", "auc", "mcc"]

data = {}
for dsn, d in DS.items():
    data[dsn] = {}
    for k in ORDER:
        p = os.path.join(ROOT, "results", d, "quantum_results.json") if k == "quantum" \
            else os.path.join(ROOT, "results", d, f"{k}_results.json")
        data[dsn][k] = json.load(open(p))


def fv(ds, k, s, m):
    r = data[ds][k]
    return np.asarray([np.nan if x is None else x for seed in sorted(r, key=int) for x in r[seed][s][m]], dtype=float)


def sv(ds, k, s, m):
    r = data[ds][k]
    return np.asarray([np.mean(r[seed][s][m]) for seed in sorted(r, key=int)], dtype=float)


def cohens_d(a, b):
    ma, mb = round(a.mean() * 100, 2), round(b.mean() * 100, 2)
    sa, sb = round(a.std() * 100, 2), round(b.std() * 100, 2)
    pooled = np.sqrt((sa ** 2 + sb ** 2) / 2)
    return 0.0 if pooled == 0 else (ma - mb) / pooled


def bh(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p); q = np.empty(n); run = 1.0
    for rank, idx in reversed(list(enumerate(order, start=1))):
        run = min(run, p[idx] * n / rank); q[idx] = run
    return q


def pp(a, b):
    return 1.0 if np.allclose(a, b) else float(wilcoxon(a, b, alternative="two-sided").pvalue)


out = {"meta": {"vqc": "fixed decision threshold 0.5", "std": "population std (ddof=0)", "units": "percent"}}
out["metrics"] = {}
for ds in DS:
    out["metrics"][ds] = {}
    for s in SIZES:
        n = int(s); P = round(0.4 * n / 5); N = n // 5 - P
        cell = {}
        for k in ORDER:
            e = {}
            for name, m in MET8:
                v = fv(ds, k, s, m) * 100
                e[name] = [round(float(np.nanmean(v)), 2), round(float(np.nanstd(v)), 2)]
            rec, spec = fv(ds, k, s, "recall"), fv(ds, k, s, "specificity")
            tp = rec * P; fp = (1 - spec) * N
            e["confusion_per_fold"] = {c: [round(float(v.mean()), 2), round(float(v.std()), 2)]
                                       for c, v in {"TP": tp, "FN": P - tp, "FP": fp, "TN": N - fp}.items()}
            f1 = fv(ds, k, s, "f1") * 100
            e["F1_IQR"] = [round(float(np.percentile(f1, 25)), 2), round(float(np.percentile(f1, 75)), 2)]
            e["F1_zero_folds"] = int(np.sum(f1 == 0))
            cell[MODELS[k]] = e
        out["metrics"][ds][s] = cell

for level, vec in [("fold_level", fv), ("seed_level", sv)]:
    tests = []
    for ds in DS:
        for s in SIZES:
            for m in TEST:
                q = vec(ds, "quantum", s, m)
                for k in ORDER[1:]:
                    b = vec(ds, k, s, m)
                    tests.append([ds, s, m, MODELS[k], float((q.mean() - b.mean()) * 100), pp(q, b)])
    qv = bh([t[5] for t in tests])
    counts = {MODELS[k]: {m: [0, 0, 0] for m in TEST} for k in ORDER[1:]}
    rows = []
    for t, q in zip(tests, qv):
        idx = 1 if q >= 0.05 else (0 if t[4] > 0 else 2)
        counts[t[3]][t[2]][idx] += 1
        rows.append({"dataset": t[0], "size": t[1], "metric": t[2], "baseline": t[3], "mean_diff_pp": round(t[4], 2),
                     "p": float(f"{t[5]:.6g}"), "p_bh": float(f"{q:.6g}"), "outcome": ["better", "n.s.", "worse"][idx]})
    tot = {m: [sum(counts[b][m][i] for b in counts) for i in range(3)] for m in TEST}
    out[f"wilcoxon_{level}"] = {"n_tests": len(tests), "counts_better_ns_worse": counts, "totals": tot, "tests": rows}

rng = np.random.default_rng(0)
out["cohens_d"] = {ds: {s: {MODELS[k]: {m: round(cohens_d(fv(ds, "quantum", s, m), fv(ds, k, s, m)), 2) for m in TEST}
                            for k in ORDER[1:]} for s in SIZES} for ds in DS}
t19 = []
for ds in DS:
    for s in SIZES:
        row = {"dataset": ds, "size": s}
        for k in ["rf", "xgboost"]:
            q, b = fv(ds, "quantum", s, "f1"), fv(ds, k, s, "f1")
            diff_seed = (sv(ds, "quantum", s, "f1") - sv(ds, k, s, "f1")) * 100
            boots = [rng.choice(diff_seed, size=len(diff_seed), replace=True).mean() for _ in range(10000)]
            row[MODELS[k]] = {"d": round(cohens_d(q, b), 2), "mean_diff_pp": round(float((q.mean() - b.mean()) * 100), 2),
                              "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]}
        t19.append(row)
out["table_XIX"] = t19
out["table_XXII_cert_r42"] = {MODELS[k]: {m: [round(cohens_d(fv("CERT r4.2", "quantum", s, m), fv("CERT r4.2", k, s, m)), 2)
                                              for s in SIZES] for m in ["f1", "auc"]} for k in ORDER[1:]}
ranks = {MODELS[k]: {m: [] for m in RANKM} for k in ORDER}
top3 = {MODELS[k]: 0 for k in ORDER}
for ds in DS:
    for s in SIZES:
        for m in RANKM:
            means = np.array([fv(ds, k, s, m).mean() for k in ORDER])
            r = rankdata(-np.round(means * 100, 2), method="average")
            for k, rr in zip(ORDER, r):
                ranks[MODELS[k]][m].append(float(rr))
                if m == "f1" and rr <= 3: top3[MODELS[k]] += 1
out["table_XX"] = {mdl: {**{m: round(float(np.mean(v[m])), 2) for m in RANKM}, "top3_F1": top3[mdl]} for mdl, v in ranks.items()}
t21 = []
for s in SIZES:
    for k in ORDER:
        w, p = shapiro(fv("CERT r4.2", k, s, "f1"))
        t21.append({"size": s, "model": MODELS[k], "W": round(float(w), 4), "p": "< 0.0001" if p < 1e-4 else f"{p:.4f}",
                    "assessment": "Non-normal" if p < 0.05 else "Normal"})
out["table_XXI"] = t21
fn = os.path.join(ROOT, "results", "paper_numbers.json")
json.dump(out, open(fn, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", fn)
