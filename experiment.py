import sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, ConfusionMatrixDisplay
from features import build, SNRS
from data import HERE
from stats import summarize

OUT, PL = HERE / "results", HERE / "plots" / "exp"
OUT.mkdir(exist_ok=True); PL.mkdir(parents=True, exist_ok=True)
K = 5
TASKS = {"detection": (lambda m: m.index, "drone"), "type": (lambda m: m.index, "type"),
         "mode": (lambda m: m.index[(m.drone == 1) & (m.type != "Phantom")], "bui")}
MODELS = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
          "rf": lambda: RandomForestClassifier(200, class_weight="balanced", min_samples_leaf=2, n_jobs=-1, random_state=0)}
FSETS = ["bands", "spec", "time", "spec+time", "all"]


def cv(X, y, g, model, grouped):
    sp = StratifiedGroupKFold(K, shuffle=True, random_state=0) if grouped else StratifiedKFold(K, shuffle=True, random_state=0)
    cls, P, fold = np.unique(y), np.zeros((len(y), len(np.unique(y)))), np.zeros(len(y), int)
    for i, (tr, te) in enumerate(sp.split(X, y, g)):
        m = MODELS[model]().fit(X[tr], y[tr]); assert list(m.classes_) == list(cls)
        P[te] = m.predict_proba(X[te]); fold[te] = i
    return cls, P, fold


oof = []
for snr in ([] if "reuse" in sys.argv else SNRS):
    meta, F, _ = build(snr)
    for task, (sel, col) in TASKS.items():
        idx = sel(meta); y = meta.loc[idx, col].astype(str).to_numpy(); g = meta.loc[idx, "sid"].to_numpy()
        for fs in FSETS:
            for model in MODELS:
                for grouped in ([True, False] if snr == "clean" else [True]):
                    cls, P, fold = cv(F[fs][idx], y, g, model, grouped); p = cls[P.argmax(1)]
                    oof.append(pd.DataFrame(dict(snr=str(snr), task=task, fset=fs, model=model, split="segment" if grouped else "window",
                                                 sid=g, win=meta.loc[idx, "win"].to_numpy(), fold=fold, y=y, pred=p, **{f"p_{c}": P[:, k] for k, c in enumerate(cls)})))
                    print(snr, task, fs, model, oof[-1].split[0], round(balanced_accuracy_score(y, p), 3), flush=True)
if oof:
    oof = pd.concat(oof, ignore_index=True); oof.to_csv(OUT / "oof.csv.gz", index=False)
else:
    oof = pd.read_csv(OUT / "oof.csv.gz", dtype={"snr": str, "y": str, "pred": str, "sid": str})

summ = summarize(oof); summ.to_csv(OUT / "summary.csv", index=False)
print(summ[summ.snr == "clean"].pivot_table(index=["task", "fset"], columns=["model", "split"], values=["bacc_window", "bacc_segment"]).round(3).to_string())
print(summ[(summ.task == "detection") & (summ.split == "segment")].pivot_table(index=["fset", "model"], columns="snr", values="auc_segment").round(3).to_string())

order = [s for s in map(str, SNRS) if s != "clean"]
fig, ax = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
for i, col in enumerate(["bacc_window", "bacc_segment"]):
    for a, task in zip(ax[i], TASKS):
        for fs in FSETS:
            d = summ[(summ.task == task) & (summ.fset == fs) & (summ.model == "rf") & (summ.split == "segment")].set_index("snr")[col]
            a.plot([int(s) for s in order], d[order].to_numpy(), "o-", label=fs); a.axhline(d["clean"], ls=":", c=a.lines[-1].get_color())
        a.set_title(f"{task}: RF, {col}"); a.set_xlabel("SNR, dB"); a.invert_xaxis(); a.grid(alpha=0.3)
ax[0, 0].set_ylabel("balanced accuracy"); ax[1, 0].set_ylabel("balanced accuracy"); ax[0, 0].legend()
fig.tight_layout(); fig.savefig(PL / "snr_curves.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(2, 3, figsize=(18, 11))
for j, task in enumerate(TASKS):
    for i, split in enumerate(["segment", "window"]):
        d = oof[(oof.snr == "clean") & (oof.task == task) & (oof.fset == "all") & (oof.model == "rf") & (oof.split == split)]
        ConfusionMatrixDisplay.from_predictions(d.y, d.pred, normalize="true", values_format=".2f", ax=ax[i, j], colorbar=False, xticks_rotation=45)
        ax[i, j].set_title(f"{task}, split by {split}, bacc={balanced_accuracy_score(d.y, d.pred):.3f}")
fig.tight_layout(); fig.savefig(PL / "confusion_clean.png", dpi=130); plt.close(fig)
