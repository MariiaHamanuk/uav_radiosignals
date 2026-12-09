import os
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from data import HERE

OUT, PL = Path(os.environ.get("RESULTS", HERE / "results")), Path(os.environ.get("RESULTS", HERE / "plots")) / "stats"
KEY = ["snr", "task", "fset", "model", "split"]
SNR_ORDER = ["clean", "20", "10", "5", "0", "-5", "-10"]
B = 2000


def read():
    return pd.read_csv(OUT / "oof.csv.gz", dtype={"snr": str, "y": str, "pred": str, "sid": str})


def segments(d):
    pc = [c for c in d.columns if c.startswith("p_") and d[c].notna().all()]
    s = d.assign(ok=d.y == d.pred).groupby("sid").agg(y=("y", "first"), n=("y", "size"), ok=("ok", "sum"), **{c: (c, "mean") for c in pc})
    s["pred"] = np.array([c[2:] for c in pc])[s[pc].to_numpy().argmax(1)]
    s["segok"] = (s.y == s.pred).astype(float)
    return s


def metrics(d):
    s = segments(d)
    r = dict(bacc_window=balanced_accuracy_score(d.y, d.pred), bacc_segment=balanced_accuracy_score(s.y, s.pred),
             fold_mean=d.groupby("fold").apply(lambda f: balanced_accuracy_score(f.y, f.pred)).mean(),
             fold_std=d.groupby("fold").apply(lambda f: balanced_accuracy_score(f.y, f.pred)).std(), auc_window=np.nan, auc_segment=np.nan)
    if "p_1" in s and s.p_1.notna().all():
        r.update(auc_window=roc_auc_score(d.y == "1", d.p_1), auc_segment=roc_auc_score(s.y == "1", s.p_1))
    return pd.Series(r)


def summarize(oof):
    return oof.groupby(KEY).apply(metrics).reset_index()


def weights(s, seed=0):
    rng, W = np.random.default_rng(seed), np.zeros((B, len(s)))
    for c in s.y.unique():
        i = np.flatnonzero(s.y.to_numpy() == c)
        W[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=B)
    return W


def boot(s, W):
    y = s.y.to_numpy()
    f = lambda num, den: np.mean([(W[:, y == c] @ num[y == c]) / (W[:, y == c] @ den[y == c]) for c in np.unique(y)], 0)
    return f(s.ok.to_numpy(float), s.n.to_numpy(float)), f(s.segok.to_numpy(), np.ones(len(s)))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); a = np.empty_like(p)
    a[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return a


if __name__ == "__main__":
    PL.mkdir(parents=True, exist_ok=True)
    oof = read()
    g = {k: d for k, d in oof.groupby(KEY)}

    ci = []
    for k, d in g.items():
        s = segments(d); bw, bs = boot(s, weights(s))
        ci.append(dict(zip(KEY, k), bacc_window=balanced_accuracy_score(d.y, d.pred), w_lo=np.percentile(bw, 2.5), w_hi=np.percentile(bw, 97.5),
                       bacc_segment=s.segok.groupby(s.y).mean().mean(), s_lo=np.percentile(bs, 2.5), s_hi=np.percentile(bs, 97.5)))
    ci = pd.DataFrame(ci); ci.to_csv(OUT / "ci.csv", index=False)
    print(ci[ci.snr == "clean"].round(3).to_string(index=False))

    comps = [(f"{a} vs {b}", m, (a, m, "segment"), (b, m, "segment")) for m in ["rf", "logreg"] for a, b in [("spec+time", "spec"), ("bands", "spec+time"), ("all", "bands")]]
    comps += [("rf vs logreg", "all", ("all", "rf", "segment"), ("all", "logreg", "segment"))]
    comps += [("window vs segment split", m, ("all", m, "window"), ("all", m, "segment")) for m in ["rf", "logreg"]]
    rows = []
    for snr in SNR_ORDER:
        for task in oof.task.unique():
            for name, other, ka, kb in comps:
                if "split" in name and snr != "clean":
                    continue
                da, db = g[(snr, task) + ka], g[(snr, task) + kb]
                m = da.merge(db, on=["sid", "win", "y"], suffixes=("_a", "_b"))
                sa, sb = segments(da), segments(db); W = weights(sa)
                dw = boot(sa, W)[0] - boot(sb, W)[0]
                ca, cb = m.y == m.pred_a, m.y == m.pred_b; n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                rows.append(dict(snr=snr, task=task, compare=name, fixed=other, diff=balanced_accuracy_score(m.y, m.pred_a) - balanced_accuracy_score(m.y, m.pred_b),
                                 lo=np.percentile(dw, 2.5), hi=np.percentile(dw, 97.5), p_boot=min(1, 2 * min((dw <= 0).mean(), (dw >= 0).mean())),
                                 a_only=n01, b_only=n10, p_mcnemar=binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p_boot); t["signif"] = t.p_holm < 0.05
    t.to_csv(OUT / "tests.csv", index=False)
    print(t[t.snr.isin(["clean", "0"])].round(4).to_string(index=False))

    x = [int(s) if s != "clean" else 30 for s in SNR_ORDER]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9), sharey="row")
    for j, task in enumerate(oof.task.unique()):
        for i, (col, lo, hi) in enumerate([("bacc_window", "w_lo", "w_hi"), ("bacc_segment", "s_lo", "s_hi")]):
            for fs, model, ls in [("bands", "rf", "-"), ("spec+time", "rf", "-"), ("all", "rf", "-"), ("all", "logreg", "--")]:
                d = ci[(ci.task == task) & (ci.fset == fs) & (ci.model == model) & (ci.split == "segment")].set_index("snr").loc[SNR_ORDER]
                l = ax[i, j].plot(x, d[col], ls, marker="o", label=f"{fs} / {model}")[0]
                ax[i, j].fill_between(x, d[lo], d[hi], color=l.get_color(), alpha=0.15)
            ax[i, j].set_xticks(x, SNR_ORDER); ax[i, j].invert_xaxis(); ax[i, j].grid(alpha=0.3)
            ax[i, j].set_title(f"{task}: {col.split('_')[1]}-level, 95% cluster-bootstrap CI"); ax[i, j].set_xlabel("SNR, dB")
    ax[0, 0].set_ylabel("balanced accuracy"); ax[1, 0].set_ylabel("balanced accuracy"); ax[0, 0].legend()
    fig.tight_layout(); fig.savefig(PL / "snr_ci.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(16, 7), sharex=True)
    for a, snr in zip(ax, ["clean", "0"]):
        d = t[t.snr == snr].reset_index(drop=True)
        lab = d["task"] + ": " + d["compare"] + " (" + d["fixed"] + ")"
        a.errorbar(d["diff"], np.arange(len(d)), xerr=[d["diff"] - d.lo, d.hi - d["diff"]], fmt="o", c="k", ecolor="gray")
        a.scatter(d["diff"][d.signif], np.arange(len(d))[d.signif], c="tab:red", zorder=3, label="Holm p < 0.05")
        a.axvline(0, c="k", lw=0.5); a.set_yticks(np.arange(len(d)), lab, fontsize=8); a.set_title(f"Paired difference in window bacc, SNR {snr}"); a.legend()
    fig.tight_layout(); fig.savefig(PL / "differences.png", dpi=130); plt.close(fig)
